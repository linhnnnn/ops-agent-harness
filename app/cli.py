"""CLI: run an objective with an interactive approval prompt, or start the API server."""

import asyncio
import json
import signal
from typing import Any

import typer

from app.agent.context import ExecutionContext
from app.agent.state_machine import ExecutionStatus
from app.container import build_container
from app.core.config import Settings

app = typer.Typer(help="OpsAgent - Agent Harness for an operations assistant", no_args_is_help=True)


def format_arguments(arguments: dict[str, Any]) -> str:
    """The proposed payload for the approver. Control characters are escaped and extra lines indented."""
    lines = []
    for key, value in arguments.items():
        text = "".join(c if c.isprintable() or c == "\n" else repr(c)[1:-1] for c in str(value))
        lines.append(f"{key}:\n  " + text.replace("\n", "\n  ") if "\n" in text else f"{key}: {text}")
    return "\n".join(lines)


@app.command()
def run(
    objective: str = typer.Argument(..., help="What the assistant should do"),
    trace: bool = typer.Option(False, "--trace", help="Print the execution history at the end"),
):
    """Run an objective end to end. Asks for your approval before create_incident."""
    c = build_container(Settings())

    async def go() -> ExecutionContext:
        try:
            ctx = await c.runner.start(objective)
            while ctx.status == ExecutionStatus.WAITING_APPROVAL:
                appr = c.db.approvals.get(ctx.pending_approval_id)
                typer.secho(f"\nApproval required: {appr['tool_name']}", fg=typer.colors.YELLOW, bold=True)
                typer.echo(format_arguments(appr["arguments"]))
                # asyncio's SIGINT handler cannot interrupt a blocking prompt: let Ctrl-C raise while we ask
                on_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
                try:
                    ok = typer.confirm("Approve?", default=False)
                    reason = typer.prompt("Reason", default="approved" if ok else "rejected")
                finally:
                    signal.signal(signal.SIGINT, on_sigint)
                ctx = await c.runner.resolve(ctx.id, appr["id"], ok, "cli-user", reason)
            return ctx
        finally:
            await c.runner.aclose()

    ctx = asyncio.run(go())
    color = typer.colors.GREEN if ctx.status == ExecutionStatus.COMPLETED else typer.colors.RED
    typer.secho(f"\nExecution {ctx.id}: {ctx.status.value}", fg=color, bold=True)
    typer.echo(
        f"steps={ctx.step} tool_calls={ctx.tool_call_count} tokens={ctx.input_tokens}/{ctx.output_tokens} "
        f"active={ctx.active_seconds:.1f}s approval_wait={ctx.approval_wait_seconds:.1f}s"
    )
    if ctx.final_answer:
        typer.echo("\n" + ctx.final_answer)
    if ctx.error:
        typer.secho(f"error: {ctx.error}", fg=typer.colors.RED)
    if trace:
        typer.secho("\nTrace:", bold=True)
        for s in c.db.steps.list(ctx.id):
            typer.echo(
                f"  {s['ts']:%H:%M:%S} step={s['step']:<2} {s['type']:<20} {json.dumps(s['payload'])[:140]}"
            )
    raise typer.Exit(0 if ctx.status == ExecutionStatus.COMPLETED else 1)


@app.command()
def recover(
    execution_id: str = typer.Argument(None, help="One execution; default: every interrupted execution"),
    force: bool = typer.Option(
        False, "--force", help="Do not wait for the staleness window (the process is known dead)"
    ),
):
    """Continue executions whose process died, from their last checkpoint."""
    c = build_container(Settings())
    stale = 0.0 if force else None

    async def go() -> list[str]:
        try:
            if execution_id:
                await c.runner.recover(execution_id, stale)
                return [execution_id]
            return await c.runner.recover_interrupted(stale)
        finally:
            await c.runner.aclose()

    ids = asyncio.run(go())
    if not ids:
        typer.echo("nothing to recover")
    for i in ids:
        ctx = c.db.executions.get(i)
        typer.echo(f"{i}: {ctx.status.value if ctx else 'not found'}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Start the REST API (Swagger UI at /docs)."""
    import uvicorn

    uvicorn.run("app.main:app", host=host, port=port)


if __name__ == "__main__":
    app()
