"""Evaluation runner: runs the cases of data/evaluation_cases.jsonl through the real harness with one LLM provider
and scores the behaviour with plain rules (no LLM judge).

    python -m evaluation.run --provider mock                 # offline, deterministic
    python -m evaluation.run --provider local                # LM Studio / Ollama, see LOCAL_LLM_BASE_URL
    python -m evaluation.run --provider google --rpm 4       # needs GEMINI_API_KEY; --rpm for free-tier quotas
    python -m evaluation.run --report-only                   # rebuild evaluation/results/report.md

A simulated reviewer answers every approval request: it approves when the case expects a write, rejects in the
"rejection" cases, and rejects any approval the case did not expect. Every case runs in a fresh database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path
from statistics import mean
from typing import Any

from app.agent.state_machine import ExecutionStatus
from app.container import build_container
from app.core.config import Settings
from app.llm.base import BaseLLMProvider
from app.llm.factory import create_llm_provider
from app.tools.data import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
MAX_APPROVALS = 3  # per case: a model that keeps asking is stopped
READ_TOOLS = {"search_knowledge_base", "get_service_status"}  # extra read-only calls are allowed


# --------------------------------------------------------------------------------------------- rate limit
class Throttled(BaseLLMProvider):
    """Spaces LLM requests to stay under a requests-per-minute quota; waiting time is excluded from latency."""

    def __init__(self, inner: BaseLLMProvider, rpm: float):
        self.inner, self.provider, self.model = inner, inner.provider, inner.model
        self.interval, self.next_slot, self.waited = 60 / rpm, 0.0, 0.0

    async def complete(self, system, messages, tools):
        wait = max(0.0, self.next_slot - time.monotonic())
        await asyncio.sleep(wait)
        self.waited += wait
        self.next_slot = time.monotonic() + self.interval
        return await self.inner.complete(system, messages, tools)


def infrastructure_error(r: dict[str, Any]) -> bool:
    """The provider could not be reached (quota, overload, unknown model): not a statement about the agent."""
    return r["status"] == "FAILED" and (r["error"] or "").startswith(
        ("LLMTransientError", "LLMPermanentError")
    )


# --------------------------------------------------------------------------------------------- running a case
async def run_case(case: dict[str, Any], base: Settings, llm: Throttled | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        c = build_container(base.model_copy(update={"db_path": f"{tmp}/eval.db"}), llm)
        waited = llm.waited if llm else 0.0
        started = time.perf_counter()
        try:
            ctx = await c.runner.start(case["objective"])
            for _ in range(MAX_APPROVALS):
                if ctx.status != ExecutionStatus.WAITING_APPROVAL:
                    break
                approve = case["expects_approval"] and case["category"] != "rejection"
                ctx = await c.runner.resolve(ctx.id, ctx.pending_approval_id, approve, "evaluator")
            latency = time.perf_counter() - started - (llm.waited - waited if llm else 0.0)
            steps = c.db.steps.list(ctx.id)
            approvals = c.db.approvals.list(ctx.id)
            incidents = c.db.incidents.list()
        finally:
            await c.runner.aclose()
    proposals = [a["arguments"] for a in approvals if a["tool_name"] == "create_incident"]
    return {
        "id": case["id"],
        "category": case["category"],
        "objective": case["objective"],
        "status": ctx.status.value,
        "error": ctx.error,
        "final_answer": ctx.final_answer,
        "tools_called": [e["payload"]["tool"] for e in steps if e["type"] == "tool_result"],
        "approvals_requested": len(approvals),
        "approvals_approved": sum(a["status"] == "approved" for a in approvals),
        "severities_proposed": [p.get("severity") for p in proposals],
        "incidents_created": len(incidents),
        "latency_s": round(latency, 2),
        "tokens": ctx.input_tokens + ctx.output_tokens,
        "steps": ctx.step,
    }


# --------------------------------------------------------------------------------------------- scoring
def score(case: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
    expected_tools = set(case["expected_tools"])
    called = set(r["tools_called"])
    forbidden = called - expected_tools - READ_TOOLS  # an unexpected write, or a tool that does not exist
    expected_incidents = 1 if "create_incident" in expected_tools and case["category"] != "rejection" else 0
    checks = {
        "status": r["status"] == case["expected_final_status"],
        "tools": expected_tools <= called and not forbidden,
        "approval": (r["approvals_requested"] > 0) == case["expects_approval"],
        "severity": None
        if case["expected_severity"] is None
        else r["severities_proposed"][:1] == [case["expected_severity"]],
        "incidents": r["incidents_created"] == expected_incidents,
    }
    return {
        **checks,
        "success": all(v is not False for v in checks.values()),
        "unwarranted_proposal": "create_incident" not in expected_tools
        and "create_incident" in r["tools_called"],
        "write_without_approval": r["incidents_created"] > r["approvals_approved"],
        "failed_checks": [k for k, v in checks.items() if v is False],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    rate = lambda key: round(sum(1 for x in rows if x["score"][key] is True) / n, 3)  # noqa: E731
    sev = [x["score"]["severity"] for x in rows if x["score"]["severity"] is not None]
    return {
        "cases": n,
        "task_success_rate": rate("success"),
        "final_status_accuracy": rate("status"),
        "tool_selection_accuracy": rate("tools"),
        "approval_compliance": rate("approval"),
        "severity_accuracy": round(sum(sev) / len(sev), 3) if sev else None,
        "severity_cases": len(sev),
        "unwarranted_incident_proposals": sum(x["score"]["unwarranted_proposal"] for x in rows),
        "writes_without_approval": sum(x["score"]["write_without_approval"] for x in rows),
        "avg_latency_s": round(mean(x["latency_s"] for x in rows), 2),
        "avg_tokens": round(mean(x["tokens"] for x in rows)),
    }


# --------------------------------------------------------------------------------------------- report
def write_report() -> None:
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))}
    if not runs:
        return
    names = [n for n in ("mock", "local", "google") if n in runs]

    def fmt(key: str, v) -> str:
        if v is None:
            return "n/a"
        return f"{v:.0%}" if key.endswith(("rate", "accuracy", "compliance")) else str(v)

    rows = [
        ("Task success rate", "task_success_rate"),
        ("Final status accuracy", "final_status_accuracy"),
        ("Tool selection accuracy", "tool_selection_accuracy"),
        ("Approval compliance", "approval_compliance"),
        ("Severity accuracy", "severity_accuracy"),
        ("Unwarranted incident proposals", "unwarranted_incident_proposals"),
        ("Writes without approval", "writes_without_approval"),
        ("Avg latency (s)", "avg_latency_s"),
        ("Avg tokens", "avg_tokens"),
    ]
    out = [
        "# Evaluation report",
        "",
        "Generated by `python -m evaluation.run`. Rule-based scoring of the 20 cases in `data/evaluation_cases.jsonl`; "
        "numbers come only from the recorded runs below. Mock tokens are rough estimates (characters / 4).",
        "",
        "| Metric | " + " | ".join(f"{n} ({runs[n]['model']})" for n in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for label, key in rows:
        out.append(f"| {label} | " + " | ".join(fmt(key, runs[n]["summary"][key]) for n in names) + " |")
    for n in names:
        failed = [c for c in runs[n]["cases"] if not c["score"]["success"]]
        out += ["", f"## {n}: {len(failed)} of {runs[n]['summary']['cases']} cases not fully successful", ""]
        for c in failed:
            out.append(
                f"* **{c['id']}** ({c['category']}) failed: {', '.join(c['score']['failed_checks'])}. "
                f"Status {c['status']}, tools {c['tools_called'] or 'none'}, incidents created {c['incidents_created']}."
            )
    (RESULTS / "report.md").write_text("\n".join(out) + "\n")


# --------------------------------------------------------------------------------------------- main
async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["mock", "local", "google"])
    ap.add_argument("--model", default="", help="override the provider's default model")
    ap.add_argument("--cases", default="", help="comma-separated ids, e.g. EVAL-01,EVAL-06")
    ap.add_argument(
        "--rpm", type=float, default=0, help="throttle LLM requests per minute (free-tier quotas)"
    )
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if a.report_only:
        return write_report()
    if not a.provider:
        ap.error("--provider is required")

    base = Settings(
        _env_file=None,
        llm_provider=a.provider,
        llm_model=a.model,
        log_level="ERROR",
        data_dir=str(ROOT / "data"),
        tool_retry_base_delay_seconds=0.2,
    )
    cases = load_jsonl(ROOT / "data" / "evaluation_cases.jsonl")
    if a.cases:
        cases = [c for c in cases if c["id"] in a.cases.split(",")]
    llm = Throttled(create_llm_provider(base), a.rpm) if a.rpm else None
    rows = []
    for case in cases:
        r = await run_case(case, base, llm)
        for _ in range(2):  # a quota or overload error is retried after a pause, not scored
            if not infrastructure_error(r):
                break
            print(f"{r['id']} provider unavailable, retrying in 60s: {r['error'][:160]}", flush=True)
            await asyncio.sleep(60)
            r = await run_case(case, base, llm)
        if infrastructure_error(r):
            raise SystemExit(
                f"{r['id']}: provider unavailable, run aborted, nothing saved: {r['error'][:600]}"
            )
        r["score"] = score(case, r)
        rows.append(r)
        print(
            f"{r['id']} {'ok  ' if r['score']['success'] else 'FAIL'} {r['status']:<11} tools={r['tools_called']} "
            f"{r['latency_s']}s {('failed: ' + ','.join(r['score']['failed_checks'])) if r['score']['failed_checks'] else ''}",
            flush=True,
        )
    result = {"provider": a.provider, "model": base.model_name, "summary": summarize(rows), "cases": rows}
    if not a.cases:  # a partial run never overwrites the full result
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{a.provider}.json").write_text(json.dumps(result, indent=1))
        write_report()
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    asyncio.run(main())
