# Database design

OpsAgent stores everything in SQLite through SQLAlchemy 2.0 (`app/database/models.py`, `app/database/repositories.py`).
There are two files:

| File | Written by | Content |
|------|------------|---------|
| `<DB_PATH>` (default `opsagent.db`) | SQLAlchemy repositories | `executions`, `steps`, `approvals`, `incidents`, `idempotency_records` |
| `<DB_PATH stem>.checkpoints.db` (default `opsagent.checkpoints.db`) | LangGraph `AsyncSqliteSaver` (`app/database/checkpoint.py`) | Graph checkpoints, one thread per execution (`thread_id` = execution id) |

The tables are created with `Base.metadata.create_all` when `Database` is constructed. There are no migrations
(see [limitations](limitations.md)). The mock dataset itself (`data/*.jsonl`) is read into memory by the tools and is
not stored in SQLite.

## Entity-relationship diagram

```mermaid
erDiagram
    executions ||--o{ steps : "has history"
    executions ||--o{ approvals : "requests"
    executions ||--o{ incidents : "creates (execution_id, no FK)"
    approvals  ||..o| idempotency_records : "same call_key (no FK)"

    executions {
        string id PK "exec_<16 hex>"
        text objective
        string status "indexed"
        int step_count
        text final_answer "nullable"
        text error "nullable"
        json context "latest ExecutionContext snapshot"
        datetime created_at
        datetime updated_at
    }
    steps {
        int id PK "autoincrement"
        string execution_id FK "indexed"
        datetime ts
        int step "LLM step the event belongs to"
        string type "event type"
        json payload
    }
    approvals {
        string id PK "apr_<16 hex>"
        string execution_id FK "indexed"
        string call_key UK "execution_id:step.index:call_id"
        string tool_name
        json arguments "exact payload shown to the human"
        string payload_hash "sha256 of tool name and arguments"
        string status "indexed: pending, approved, rejected, expired"
        string decided_by "nullable"
        text reason "nullable"
        datetime requested_at
        datetime expires_at
        datetime decided_at "nullable"
    }
    incidents {
        string incident_id PK "INC-<n>"
        string execution_id "nullable, not a FK"
        string call_key "unique, nullable"
        string title
        text description
        string severity
        string status
        datetime created_at
    }
    idempotency_records {
        string key PK "call_key"
        string tool_name
        json result
        datetime created_at
    }
```

`incidents.execution_id` and `idempotency_records.key` are plain columns, not foreign keys: the incident table stands
in for an external system (Jira, ServiceNow), and the idempotency key is a string derived from the call.

## Tables

### executions (`ExecutionRow`)

One row per run. `context` is the full `ExecutionContext` as JSON (messages, pending calls, counters, timings), saved
after every graph node and every finished tool call. The other columns are denormalised copies for querying.

| Column | Type | Notes |
|--------|------|-------|
| `id` | String(40), PK | `exec_` plus 16 hex characters |
| `objective` | Text | The user objective |
| `status` | String(32), indexed | `CREATED`, `RUNNING`, `WAITING_APPROVAL`, `COMPLETED`, `FAILED`, `REJECTED`, `TIMEOUT`, `LIMIT_REACHED` |
| `step_count` | Integer | LLM decisions made so far (default 0) |
| `final_answer` | Text, nullable | Final answer, or the rejection summary |
| `error` | Text, nullable | Reason for `FAILED`, `TIMEOUT` or `LIMIT_REACHED` |
| `context` | JSON | Latest `ExecutionContext` snapshot |
| `created_at` | DateTime(timezone=True) | |
| `updated_at` | DateTime(timezone=True) | |

### steps (`StepRow`)

The execution history and trace, one row per event written by `Tracer.record`. Served by `GET /runs/{run_id}/trace`.

| Column | Type | Notes |
|--------|------|-------|
| `id` | Integer, PK, autoincrement | Gives the event order |
| `execution_id` | String, FK `executions.id`, indexed | |
| `ts` | DateTime(timezone=True) | UTC time of the event |
| `step` | Integer | LLM step the event belongs to (0 for `execution_created`) |
| `type` | String(48) | Event type, see [architecture.md](architecture.md#observability) |
| `payload` | JSON | Event data (arguments, errors, latencies, tokens, ...) |

### approvals (`ApprovalRow`)

One row per `create_incident` call that needs a human decision.

| Column | Type | Notes |
|--------|------|-------|
| `id` | String(40), PK | `apr_` plus 16 hex characters |
| `execution_id` | String, FK `executions.id`, indexed | |
| `call_key` | String(128), unique | `"<execution_id>:<step>.<index>:<call_id>"` |
| `tool_name` | String(64) | |
| `arguments` | JSON | The exact payload shown to the human |
| `payload_hash` | String(64) | SHA-256 of `[tool_name, arguments]` serialised with sorted keys |
| `status` | String(16), indexed | `pending`, `approved`, `rejected` or `expired` |
| `decided_by` | String(128), nullable | Actor (`api-user`, `cli-user`, or `system` for expiry) |
| `reason` | Text, nullable | Free text given with the decision |
| `requested_at` | DateTime(timezone=True) | |
| `expires_at` | DateTime(timezone=True) | `requested_at + APPROVAL_EXPIRY_SECONDS` |
| `decided_at` | DateTime(timezone=True), nullable | |

### incidents (`IncidentRow`)

The mock incident-management system. `create_incident` inserts here after approval.

| Column | Type | Notes |
|--------|------|-------|
| `incident_id` | String(32), PK | `INC-<2001 + number of existing incidents>` |
| `execution_id` | String(40), nullable | Run that created it |
| `call_key` | String(128), unique, nullable | The approved call that created it; the same key returns this row instead of inserting |
| `title` | String(200) | |
| `description` | Text | |
| `severity` | String(8) | `SEV1` to `SEV4` |
| `status` | String(16) | Always `open` for new incidents |
| `created_at` | DateTime(timezone=True) | |

### idempotency_records (`IdempotencyRow`)

| Column | Type | Notes |
|--------|------|-------|
| `key` | String(128), PK | The call key `"<execution_id>:<step>.<index>:<provider call id>"` |
| `tool_name` | String(64) | |
| `result` | JSON | The validated tool output of the first successful execution |
| `created_at` | DateTime(timezone=True) | |

## SQL schema

The tables are declared with SQLAlchemy in `app/database/models.py` and created on start-up by
`Base.metadata.create_all` (`Database.__init__` in `app/database/repositories.py`); all inserts, updates and queries are in
that repository module (`session.add`, `update(...)`, `select(...)`). There is no hand-written SQL. The generated DDL is in
[schema.sql](schema.sql).

## Checkpoint file

`open_checkpointer` opens `Path(db_path).with_suffix(".checkpoints.db")` with `aiosqlite` and wraps it in
`AsyncSqliteSaver` (tables are created by `saver.setup()`). With the default `DB_PATH=opsagent.db` the file is
`opsagent.checkpoints.db`. The graph state is `{"ctx": <ExecutionContext as JSON>}`, checkpointed after every node.
When the approval node calls `interrupt()`, the checkpoint is what lets any process resume the run later: the
`test_resume_after_restart` test builds a second `AgentRunner` with a new checkpointer connection and resumes the run.

A separate file is used on purpose: the SQLAlchemy connection and the async checkpointer connection would otherwise
contend for the same SQLite write lock.

## Design notes

**Two sources of truth, different jobs.** The checkpoint is LangGraph's resumable state. The `executions` row and the
`steps` table are the product-facing record: they are what the API reads, and they can be queried without LangGraph.
Both hold the same `ExecutionContext`.

**Conditional updates instead of locks.** Two guards are single `UPDATE ... WHERE` statements whose `rowcount` decides
the winner:

- `ApprovalRepository.resolve` updates a row only `WHERE id = ? AND status = 'pending'`. If two requests decide the
  same approval at once, exactly one gets `rowcount == 1`; the other gets `ApprovalConflict` (HTTP 409).
- `ExecutionRepository.claim_for_resume` updates `status` to `RUNNING` only `WHERE status = 'WAITING_APPROVAL'`.
  Only the caller that wins the claim resumes the graph, so a run is resumed exactly once.

**`call_key`.** `ExecutionContext.call_key(call)` returns `"<execution_id>:<step>.<index>:<call_id>"`. It identifies one tool call
across retries and resumes, and is used as the approval's unique key (one approval per call, even though the approval
node re-runs on resume) and as the idempotency key. It is also passed to tools in `ToolContext.call_key`.

**`payload_hash`.** When the approval is created, the SHA-256 of `[tool_name, arguments]` (sorted keys) is stored.
Before executing, `ApprovalManager.matches` recomputes it from the call about to run. A mismatch raises
`PolicyViolation` and the run ends as `FAILED` without writing (`test_tampered_payload_is_not_executed`).

**Idempotency.** For tools whose definition has `idempotent=True` (only `create_incident`), `ToolExecutor` first looks up
the call key in `idempotency_records`. If a record exists it returns that result with `replayed=True` and does not
call the tool. After a successful execution it saves the validated output. The record is written after the
incident insert, in a separate transaction, so it is only a replay cache: the incident insert itself looks up
`incidents.call_key` first, in the same transaction, which is what prevents a second incident if the process dies between
the insert and the record (`test_crash_after_the_write_does_not_create_a_second_incident`).

**Incident ids.** `IncidentRepository.create` counts the rows and uses `INC-{2001 + count}` inside one transaction.
This is adequate for a single-writer SQLite mock, not for a real system.

**Timezones.** Every timestamp is created as UTC (`utcnow()`), and columns are `DateTime(timezone=True)`. SQLite does not
keep time zone information and returns naive datetimes, so `aware()` re-attaches UTC. `_row()` applies it to every
datetime of every row returned by a repository, whether the row was just created or read back. Approval expiry
compares aware datetimes only.

**Approval expiry is lazy.** Nothing scans for expired approvals. When `ApprovalManager.resolve` is called on a
pending approval past `expires_at`, it marks it `expired` (actor `system`), the run moves to `TIMEOUT` and the
caller still gets the execution back.
