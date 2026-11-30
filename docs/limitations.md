# Limitations and future improvements

This is a time-boxed assessment project. The list below is what a reviewer should know before trusting it, followed by what
would come next.

## Limitations

| Area | Limitation | Consequence |
|------|------------|-------------|
| Mock LLM | `MockLLMProvider` is rule-based: it looks for a hyphenated service name and the words "incident", "escalate", "page" or "sev" in the objective. | It makes the project runnable and the tests deterministic, but says nothing about real model quality. Other objectives only get a KB search, a status check if a hyphenated service name is present, and a summary. |
| Real LLMs | The local path (LM Studio, `qwen/qwen3-8b`) was verified end to end and evaluated on 20 cases. Gemini (`gemini-3.5-flash`) was smoke tested (one approved and one rejected run); its 20-case evaluation was not completed because of the free-tier quota (5 requests per minute). Model names and quotas change on the provider side. | Check `LLM_MODEL` against the provider's current list. |
| Local LLM latency | A full run on a laptop took roughly 40 to 95 seconds with an 8B model. | The default `MAX_EXECUTION_SECONDS=180` and `LLM_TIMEOUT_SECONDS=60` fit this, but slower hardware may need larger values. `POST /runs` is synchronous and holds the HTTP request for the whole run (until it finishes or pauses for approval). |
| Database | SQLite has a single writer, and the repositories use synchronous SQLAlchemy sessions called from async code. | Short blocking calls on the event loop; fine for a demo, not for concurrent load. The checkpointer uses a second SQLite file to avoid lock contention. |
| Schema management | Tables are created with `create_all`; there are no migrations. | Changing a column needs a manual migration or a new database file. |
| Knowledge base search | Keyword scoring (title, tags, body tokens), no stemming, no embeddings. Whole articles are returned (up to 2000 characters, longer than any article in the dataset). | Paraphrased queries can miss relevant articles; longer real documents would need chunking. |
| Context size | Older tool results are cut to 300 characters once the history passes `MAX_CONTEXT_CHARS`; nothing is summarised, and the size is counted in characters, not tokens. | The model can lose detail from an early result. The token budget is checked before each step, so one large turn can overshoot it. |
| Repeated calls | Only identical read calls (same tool and arguments) are refused. | A model can still loop with slightly different queries until the step or tool-call limit stops it. |
| Service status | Read from static snapshots; the "current" status is the latest snapshot per service. | It does not reflect a real monitoring system. The fault services (`flaky-*`, `slow-*`, `broken-*`) are simulated by name. |
| Authentication | None. The four endpoints are open, and the approver is recorded as the fixed actor `api-user` (API) or `cli-user` (CLI). | Anyone who can reach the API can start runs and approve incidents. There is no per-user audit identity. |
| Approval expiry | Checked lazily, when someone tries to resolve the approval. | An expired approval stays `pending` and its run stays `WAITING_APPROVAL` until a decision arrives; there is no background sweeper or notification. An expired approval ends as `TIMEOUT`, like an exceeded deadline; they differ only by the trace event (`approval_expired` vs `execution_timeout`) and the `error` text, there is no separate reason field. |
| Idempotency | The mock incident insert is deduplicated by `call_key` (unique column, checked in the same transaction as the insert), so re-running an approved call after a crash returns the existing incident (`test_crash_after_the_write_does_not_create_a_second_incident`). `idempotency_records` is only a replay cache. | A real incident system would have to accept an idempotency key of its own; the harness cannot make an external write exactly-once by itself. If a tool returns an invalid output after its write succeeded, the call is reported as failed although the side effect happened. Incident ids are `INC-` plus a row count, which is not safe under concurrent writers. |
| Two stores for state | The checkpoint database drives pause, resume and recovery; `executions.context` is the queryable copy, which after a crash can be one node ahead of the checkpoint. | Recovery continues from the checkpoint and overwrites the copy. |
| Crash recovery | A run is considered dead after `MAX_EXECUTION_SECONDS + 30` seconds of silence; there is no heartbeat or lease. The interrupted node is run again, so LLM tokens and read calls of that node are spent twice and their time is not counted. | Recovery is delayed by a few minutes by default. Writes are safe only because the mock incident system deduplicates by call key. |
| Answer check | Two English rules: unknown incident ids, and a claimed creation without a write. | Other false statements in an answer are not detected; unusual phrasing can be missed or flagged wrongly. |
| Goal tracking | The goal is stated in the system prompt and the objective; there is no planner and no run-time check that the goal was reached. | The model can stop early or describe an action instead of taking it. |
| Cancellation and cost | There is no way to cancel a running execution, and no cost estimate. | A run stops only on an answer, a rejection or a limit. |
| Tool calls | Calls proposed in the same LLM turn run one after another. | Independent read calls are not parallelised. |
| Reasoning text | `<think>` blocks are removed from the answer and the trace, but the raw provider message is kept in the execution context (needed for lossless replay). | Reasoning text of local models may sit in the `executions.context` JSON. |
| Observability | JSON logs, the `steps` table and token counts only. No metrics endpoint, dashboards, OpenTelemetry, or cost estimation. | Monitoring needs log shipping and queries on `steps`. |
| Evaluation | `evaluation/run.py` scores the 20 cases with rules for the mock and a local `qwen/qwen3-8b` (one run each, temperature 0). The wording of final answers is not scored and there is no LLM judge. The system prompt was adjusted after seeing results on these 20 cases, so they are not an independent test of it. | 20 cases and one sample per case give indications, not statistics. Answer quality beyond tools, approval, severity and status is not measured. |
| Operations | No container image and no CI pipeline are included; the project runs from a virtual environment (`agent serve`). | Deployment has to be set up by whoever hosts it. |
| Out of scope by decision | Authentication, metrics/OpenTelemetry, PostgreSQL and an OpenAI-cloud provider. | See the improvements below. |

## Future improvements

1. **Authentication and RBAC.** Authenticate API users, record the real identity in `approvals.decided_by`, and allow only
   certain roles to approve (for example severity-based approvers).
2. **PostgreSQL with an async driver and Alembic.** Replace SQLite and synchronous sessions (`asyncpg` with SQLAlchemy async,
   LangGraph's Postgres checkpointer), add migrations, and generate incident ids from a sequence.
3. **Durable job queue.** Make `POST /runs` return immediately (`202`) and run executions in workers, so long local-LLM or
   Gemini runs do not hold an HTTP request, and so a restart re-queues unfinished work.
4. **Observability stack.** OpenTelemetry traces and metrics (latency, tokens, status counts) and an LLM tracing tool such as
   Langfuse, on top of the existing `steps` events.
5. **Vector RAG.** Replace keyword search with embeddings and a vector index, with re-ranking and source citations.
6. **Richer evaluation.** Grade the final answers with a judge model, add repeated runs per case and more cases, evaluate
   Gemini, and track regressions per `prompt_version`.
7. **Slack (or similar) approvals.** Send the approval request to a channel with approve and reject buttons that call the
   existing approvals endpoint; add a scheduled sweeper that expires old approvals and notifies the requester.
8. **Deployment.** Containerise the API, add CI (lint, tests, image build, smoke test) and a managed database.
9. **MCP.** Expose tools through the Model Context Protocol, so tools can live in separate servers while the harness keeps
   allowlist, validation and approval policy.
10. **Parallel read tools.** Run independent read-only calls of one turn concurrently while keeping write calls sequential.
