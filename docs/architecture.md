# Architecture

OpsAgent is an agent harness: the code around an LLM that decides what the model may do, runs the tools, keeps the
state and records what happened. The model proposes actions; the harness decides.

## Design principles

1. **The harness owns policy, the LLM only proposes.** Which tools exist, whether arguments are valid, whether a human
   must approve, how many steps and seconds are allowed, and whether a payload may run are decided by code
   (`PolicyEngine`, `ExecutionLimiter`, `ToolValidator`, `StateMachine`). The model cannot approve its own action and
   cannot switch a safety rule off.
2. **LangGraph sequences, our components decide.** The `StateGraph` only wires the nodes `agent`, `tools` and `approval`
   and gives checkpointing and `interrupt()`. Every policy lives in plain classes that are unit-tested without the graph.
3. **Fail into the conversation, not into a crash.** Tool errors, invalid arguments and invalid outputs become a
   tool message the model can react to. Only unrecoverable conditions end a run, each with its own terminal status.
4. **Safety is not configurable.** Access level, approval, validation and idempotency are fixed in each `ToolDefinition`.
   Only timeouts and retry counts can be set through environment variables.
5. **Everything is recorded.** Each execution has persisted state (`executions`), an ordered event history (`steps`) and
   JSON logs tagged with `execution_id`.
6. **Retrieved text is data.** The system prompt (`PromptManager`) and the tool descriptions tell the model to treat tool
   results as untrusted. The dataset contains a prompt-injection article (KB-030) for exercising this.

## Component diagram

```mermaid
flowchart TB
    subgraph Entry["Entry points"]
        API["FastAPI app/main.py<br/>app/api/routes.py"]
        CLI["Typer CLI app/cli.py<br/>agent run / agent serve"]
    end
    Container["Container app/container.py<br/>build_container()"]
    API --> Container
    CLI --> Container
    Container --> Runner

    subgraph Core["Agent core (app/agent)"]
        Runner["AgentRunner<br/>start / resolve"]
        Loop["AgentLoop<br/>LangGraph StateGraph"]
        Ctx["ExecutionContext"]
        Router["DecisionRouter"]
        SM["StateMachine"]
        Runner --> Loop
        Loop --> Router
        Loop --> SM
        Loop --- Ctx
    end

    subgraph LLM["LLM Engine (app/llm)"]
        Base["BaseLLMProvider"]
        Mock["MockLLMProvider"]
        Local["LocalLLMProvider"]
        Gem["GeminiProvider"]
        PM["PromptManager"]
        RP["ResponseParser"]
        TT["TokenTracker"]
        Base --- Mock
        Base --- Local
        Base --- Gem
        Local --> RP
        Gem --> RP
    end

    subgraph Safety["Safety (app/safety)"]
        Policy["PolicyEngine"]
        AV["ActionValidator"]
        AL["ToolAllowlist"]
        AM["ApprovalManager"]
        IM["IdempotencyManager"]
        Policy --> AV --> AL
        Policy --> AM
    end

    subgraph Tools["Tools (app/tools)"]
        Reg["ToolRegistry"]
        Exec["ToolExecutor"]
        Val["ToolValidator"]
        T1["search_knowledge_base"]
        T2["get_service_status"]
        T3["create_incident"]
        Reg --> T1
        Reg --> T2
        Reg --> T3
        Exec --> Val
    end

    subgraph Rel["Reliability (app/reliability)"]
        Retry["retry.py Tenacity"]
        DL["Deadline"]
        Lim["ExecutionLimiter"]
    end

    subgraph Obs["Observability"]
        Tracer["Tracer app/core/tracing.py"]
        Log["structlog JSON logs"]
    end

    subgraph DB["Storage (app/database)"]
        SQL[("opsagent.db<br/>SQLAlchemy")]
        CP[("opsagent.checkpoints.db<br/>AsyncSqliteSaver")]
    end

    Loop --> Base
    Loop --> PM
    Loop --> TT
    Loop --> Policy
    Loop --> Exec
    Loop --> Lim
    Loop --> Tracer
    Exec --> IM
    Exec --> Retry
    Exec --> DL
    Loop --> Retry
    Policy --> Reg
    AL --> Reg
    Tracer --> SQL
    Tracer --> Log
    AM --> SQL
    IM --> SQL
    T3 --> SQL
    Loop --> SQL
    Loop --> CP
```

## Components per module

### LLM Engine (`app/llm`)

| Component | File | Responsibility |
|-----------|------|----------------|
| `BaseLLMProvider` | `app/llm/base.py` | The single interface the harness depends on: `complete(system, messages, tools) -> LLMResponse`. Raises `LLMTransientError`, `LLMPermanentError` or `MalformedLLMResponse`. |
| `MockLLMProvider` | `app/llm/mock.py` | Deterministic rule-based "LLM" (default). Searches the KB, checks the service named in the objective, proposes `create_incident` if the objective asks for one and the service is DEGRADED or DOWN, with the severity from the KB-001 tier/status matrix. |
| `LocalLLMProvider` | `app/llm/langchain_provider.py` | LangChain `ChatOpenAI` against an OpenAI-compatible local server (LM Studio, Ollama, vLLM). |
| `GeminiProvider` | `app/llm/langchain_provider.py` | LangChain `ChatGoogleGenerativeAI` (Gemini via Google AI Studio). Requires `GEMINI_API_KEY`. |
| `PromptManager` | `app/llm/prompt.py` | System prompt (`prompt_version` `ops-agent-v4`: role, goal and rules), the repair instruction after a malformed response, and the rejection summary. |
| `ResponseParser` | `app/llm/parser.py` | Turns a LangChain `AIMessage` into `LLMResponse` (strips `<think>` blocks, keeps invalid tool calls with their `parse_error`, keeps the original message in `meta` for lossless replay) and classifies provider errors as transient or permanent. |
| `TokenTracker` | `app/llm/tokens.py` | Adds input and output tokens to the `ExecutionContext` and builds the summary logged at the end. |
| `create_llm_provider` | `app/llm/factory.py` | Chooses the provider from `LLM_PROVIDER` (`mock`, `local`, `google`). |

There is intentionally no OpenAI-cloud provider. Client-level retries are disabled (`max_retries=0`) so that every retry
is done, and traced, by the harness.

### Agent core (`app/agent`)

| Component | File | Responsibility |
|-----------|------|----------------|
| `AgentRunner` | `app/agent/runner.py` | Entry point. `start(objective)` creates and runs an execution. `resolve(...)` records a human decision and resumes the paused graph exactly once. `recover(...)` continues an interrupted execution from its checkpoint. Owns the checkpointer. |
| `ContextWindow` | `app/agent/context_window.py` | Builds the view sent to the LLM: older tool results are shortened above `MAX_CONTEXT_CHARS`. |
| `AgentLoop` | `app/agent/loop.py` | Builds the LangGraph `StateGraph` (`agent`, `tools`, `approval` nodes). A node wrapper loads the context, applies the deadline, maps exceptions to terminal statuses and saves the context. |
| `ExecutionContext` | `app/agent/context.py` | Pydantic model of one run: messages, `pending_calls`, `pending_approval_id`, counters, tokens, `active_seconds`, `approval_wait_seconds`, status. It is the graph state. |
| `DecisionRouter` | `app/agent/router.py` | Classifies an LLM response (`tool_calls`, `final_answer`, `malformed`) and chooses the next node after `agent` and after `tools`. |
| `StateMachine` | `app/agent/state_machine.py` | `ExecutionStatus` and the `TRANSITIONS` table; refuses illegal changes with `InvalidTransition`. |
| `ExecutionLimiter` | `app/reliability/limits.py` | Max steps and active-time budget (listed under Reliability). |

### Tools (`app/tools`)

| Component | File | Responsibility |
|-----------|------|----------------|
| `BaseTool` | `app/tools/base.py` | Abstract tool: a `ToolDefinition` plus `async run(args, ctx)`. |
| `ToolDefinition` | `app/tools/base.py` | Frozen dataclass: name, description, input and output schema, `access`, `requires_approval`, `timeout_seconds`, `max_retries`, `idempotent`. Produces the JSON schema sent to the LLM. |
| `ToolRegistry` | `app/tools/registry.py` | Registers and looks up tools; refuses duplicate names. Adding a tool needs no change in the agent core. |
| `ToolExecutor` | `app/tools/executor.py` | Runs a validated action under the tool policy: per-attempt timeout bounded by the execution deadline, retries with backoff, idempotency lookup and record, output validation. Returns a `ToolOutcome`. |
| `ToolValidator` | `app/tools/validator.py` | Validates input before and output after execution with the tool's Pydantic schemas. |
| `SearchKnowledgeBaseTool` | `app/tools/knowledge_base.py` | Keyword search over `data/knowledge_base.jsonl` (title weight 3, tags 2, body 1). |
| `ServiceStatusTool` | `app/tools/service_status.py` | Latest snapshot per service from `data/service_status.jsonl` plus tier and owner from `data/services.jsonl`. Deterministic faults: `flaky-*` fails twice then succeeds, `slow-*` hangs, `broken-*` returns invalid output. |
| `CreateIncidentTool` | `app/tools/incident.py` | Inserts into the `incidents` table (the mock external system). |

Tool policy (timeouts and retries come from `Settings`; everything else is fixed in the `ToolDefinition`):

| Tool | Access | Approval | Timeout | Retries | Input and output validation | Idempotency | Environment variables |
|------|--------|----------|---------|---------|-----------------------------|-------------|-----------------------|
| `search_knowledge_base` | read | no | 5 s | 2 | yes | no | `SEARCH_KB_TIMEOUT_SECONDS`, `SEARCH_KB_MAX_RETRIES` |
| `get_service_status` | read | no | 5 s | 2 | yes | no | `SERVICE_STATUS_TIMEOUT_SECONDS`, `SERVICE_STATUS_MAX_RETRIES` |
| `create_incident` | write | yes | 10 s | 0 | yes | yes | `CREATE_INCIDENT_TIMEOUT_SECONDS`, `CREATE_INCIDENT_MAX_RETRIES` |

### Safety (`app/safety`)

| Component | File | Responsibility |
|-----------|------|----------------|
| `PolicyEngine` | `app/safety/policy.py` | For each proposed call returns `deny`, `execute`, `await_approval` or `rejected`, independently of the LLM. Raises `PolicyViolation` if the payload to run differs from the approved one. |
| `ActionValidator` | `app/safety/action_validator.py` | Allowlist check, malformed-argument check, then schema validation. Failures become error outcomes sent back to the LLM. |
| `ToolAllowlist` | `app/safety/allowlist.py` | Only registered tools resolve; everything else is unknown. |
| `ApprovalManager` | `app/safety/approval.py` | Creates one approval per call, records decisions once, computes and checks the `payload_hash`, handles expiry. |
| `IdempotencyManager` | `app/safety/idempotency.py` | Looks up and stores the result of a write call by its call key. |

### Reliability (`app/reliability`)

| Component | File | Responsibility |
|-----------|------|----------------|
| Retry (Tenacity) | `app/reliability/retry.py` | `retrying(...)`: bounded attempts, exponential backoff with jitter, never sleeps past the deadline, reports each retry. Used for LLM calls and tool calls. |
| `Deadline` | `app/reliability/deadline.py` | The execution's time budget. `run(awaitable, timeout, what)` waits for `min(timeout, remaining)` and raises `TimeoutError` (the call's own timeout) or `ExecutionTimeout` (the execution deadline). |
| `ExecutionLimiter` | `app/reliability/limits.py` | `check_before_tool`: raises `LimitReached` after `MAX_TOOL_CALLS` tool calls. `check_before_step`: raises `LimitReached` when `step >= MAX_AGENT_STEPS`, `ExecutionTimeout` when the budget is used up. `deadline_for(ctx)` subtracts active time already used, so approval wait never counts. |

### Observability

| Component | File | Responsibility |
|-----------|------|----------------|
| Structured logging | `app/core/logging.py` | structlog, one JSON line per event on stderr, with ISO UTC timestamps and the `execution_id`. |
| `Tracer` | `app/core/tracing.py` | `record(ctx, type, **payload)` writes the event to the `steps` table and to the log. |
| Token tracking | `app/llm/tokens.py` | Input, output and total tokens per run, in the API response and the `execution_finished` event. |
| Trace endpoint | `app/api/routes.py` | `GET /runs/{run_id}/trace` returns the messages and the steps. |

### Other modules

| Module | Files | Content |
|--------|-------|---------|
| `app/api` | `routes.py` | The four REST endpoints. |
| `app/schemas` | `api.py`, `llm.py`, `tools.py` | Request/response models, `Message`/`ToolCall`/`LLMResponse`, tool input/output models. |
| `app/core` | `config.py`, `exceptions.py`, `logging.py`, `tracing.py` | `Settings`, the exception hierarchy, logging, tracer. |
| `app/database` | `models.py`, `repositories.py`, `checkpoint.py` | See [database.md](database.md). |

## Agent loop

```mermaid
flowchart LR
    S([START]) --> A["agent<br/>one LLM decision"]
    A -->|"tool calls"| T["tools<br/>policy, execute, validate"]
    A -->|"empty or unparseable: repair prompt"| A
    A -->|"final answer"| E([END])
    T -->|"all calls done"| A
    T -->|"call needs approval"| P["approval<br/>interrupt()"]
    P -->|"decision recorded, resume"| T
    T -->|"rejected"| E
    A -->|"limit, timeout, failure"| E
    T -->|"timeout, failure"| E
```

1. **`agent` node** (`AgentLoop._agent_step`): `ExecutionLimiter.check_before_step` (steps and deadline), then one LLM call
   with retries for transient errors. `DecisionRouter.classify` decides: tool calls are queued in `pending_calls`; text
   without tool calls is the final answer (`COMPLETED`); an empty answer or a `MalformedLLMResponse` triggers a repair turn
   (a `[harness]` user message), at most `MAX_REPAIR_ATTEMPTS` times, then `FAILED`.
2. **`tools` node** (`AgentLoop._tools_step`): takes the queued calls in order. `PolicyEngine.evaluate` returns
   - `deny`: the error (`unknown_tool`, `malformed_arguments`, `invalid_arguments`) is appended as a tool message for the LLM;
   - `execute`: `ToolExecutor.execute`, then the result is appended as a tool message;
   - `await_approval`: stop, leave the call queued, go to the `approval` node;
   - `rejected`: append the rejection, set the final answer, status `REJECTED`.
3. **`approval` node** (`AgentLoop._approval_step`): `ApprovalManager.request` (idempotent per call), status
   `WAITING_APPROVAL`, then `interrupt(...)` pauses the graph. The checkpoint is stored; no LLM call or timer runs while waiting.
4. After a decision, `AgentRunner.resolve` resumes the graph with `Command(resume=approved)`. The approval node re-runs, finds
   the decided approval and continues to `tools`, where `PolicyEngine` executes (payload hash must match) or rejects.

Tool calls in one LLM turn run sequentially, in order. The `recursion_limit` passed to LangGraph is
`(MAX_AGENT_STEPS + MAX_TOOL_CALLS) * 4 + 10`; it is only a backstop (`GraphRecursionError` is mapped to `LIMIT_REACHED`).

## Crash recovery

`AgentRunner.recover_interrupted` picks executions that no process is working on: `CREATED` or `RUNNING` with no update for
`MAX_EXECUTION_SECONDS + 30` seconds, or `WAITING_APPROVAL` whose approval is already decided. A conditional update claims
each one, so only one process recovers it. The graph then continues from its last checkpoint (`ainvoke(None)`), which runs the
interrupted node again; a write that had already happened returns its stored result because the call key is part of the
checkpoint. The API runs this at start-up and every `RECOVERY_INTERVAL_SECONDS` (`app/main.py`); `agent recover` does it by
hand. Each attempt is traced (`execution_recovered`); after 3 attempts the execution is `FAILED`.
Tests: `tests/unit/test_recovery.py`.

## State machine

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> RUNNING
    RUNNING --> WAITING_APPROVAL: create_incident proposed
    WAITING_APPROVAL --> RUNNING: approved or rejected
    WAITING_APPROVAL --> TIMEOUT: approval expired
    RUNNING --> COMPLETED: final answer
    RUNNING --> REJECTED: human rejected
    RUNNING --> FAILED: LLM unavailable, repair exhausted, policy violation, internal error
    RUNNING --> TIMEOUT: execution deadline
    RUNNING --> LIMIT_REACHED: max agent steps
    COMPLETED --> [*]
    FAILED --> [*]
    REJECTED --> [*]
    TIMEOUT --> [*]
    LIMIT_REACHED --> [*]
```

`TRANSITIONS` in `app/agent/state_machine.py` (staying in the same non-terminal state is also allowed, which is how
consecutive nodes re-enter `RUNNING`):

| From | Allowed next statuses |
|------|-----------------------|
| `CREATED` | `RUNNING` |
| `RUNNING` | `WAITING_APPROVAL`, `COMPLETED`, `FAILED`, `REJECTED`, `TIMEOUT`, `LIMIT_REACHED` |
| `WAITING_APPROVAL` | `RUNNING`, `TIMEOUT` |
| `COMPLETED`, `FAILED`, `REJECTED`, `TIMEOUT`, `LIMIT_REACHED` | none (terminal) |

## Approval flow

```mermaid
sequenceDiagram
    actor U as User
    participant API as FastAPI
    participant R as AgentRunner
    participant G as AgentLoop graph
    participant L as LLM provider
    participant P as PolicyEngine
    participant M as ApprovalManager
    participant X as ToolExecutor
    participant D as SQLite

    U->>API: POST /runs {objective}
    API->>R: start(objective)
    R->>G: ainvoke
    G->>L: complete (history, tools)
    L-->>G: tool call create_incident
    G->>P: evaluate(call)
    P-->>G: await_approval
    G->>M: request(call): approval row, payload_hash
    M->>D: INSERT approvals (pending)
    G->>G: interrupt() and checkpoint
    G-->>R: paused
    R-->>API: WAITING_APPROVAL
    API-->>U: 200 status, pending_approval {id, tool, arguments, expires_at}

    U->>API: POST /runs/{id}/approvals/{approval_id} {decision, reason}
    API->>R: resolve(...)
    R->>M: resolve: UPDATE ... WHERE status = pending
    M->>D: conditional update (one winner)
    R->>D: claim_for_resume: UPDATE ... WHERE status = WAITING_APPROVAL
    R->>G: ainvoke(Command(resume=approved))
    G->>P: evaluate(call)
    alt approved and payload hash matches
        P-->>G: execute
        G->>X: execute(create_incident)
        X->>D: idempotency lookup, INSERT incidents (dedup by call_key), record
        G->>L: complete (history with tool result)
        L-->>G: final answer
        G-->>R: COMPLETED
    else rejected
        P-->>G: rejected
        G-->>R: REJECTED, no tool run, no more LLM calls
    end
    R-->>API: execution
    API-->>U: 200 status
    U->>API: POST same approval again
    API-->>U: 409 already resolved
```

If the approval is older than `APPROVAL_EXPIRY_SECONDS` when a decision arrives, it is marked `expired`, the run becomes
`TIMEOUT` and nothing is executed.

## Reliability and error handling

| Failure | How it is handled | Where | Test |
|---------|-------------------|-------|------|
| LLM timeout | The call is bounded by `LLM_TIMEOUT_SECONDS` and the remaining deadline; a call timeout is a `LLMTransientError`, retried with exponential backoff up to `LLM_MAX_RETRIES` extra attempts, each traced as `llm_retry`; then `FAILED`. | `AgentLoop._decide`, `_llm_call`; `Deadline.run`; `retry.py` | `test_llm_transient_error_is_retried`, `test_llm_unavailable_fails_the_execution`, `test_unreachable_local_server_is_transient` |
| LLM rate limit or 5xx | HTTP 408, 429, 5xx and network errors are classified as transient and retried the same way; 4xx such as 401 are permanent and fail the run at once. | `ResponseParser.classify_error` | `test_error_classification`, `test_llm_permanent_error_fails_fast` |
| Malformed LLM response | Empty answer or unparseable provider output: a `[harness]` repair message asks again, at most `MAX_REPAIR_ATTEMPTS` times, then `FAILED`. Tool arguments that are not valid JSON become a `malformed_arguments` error returned to the model. | `AgentLoop._repair`, `ActionValidator`, `ResponseParser.parse_arguments` | `test_empty_response_is_repaired`, `test_unparseable_provider_response_is_repaired`, `test_repair_is_bounded`, `test_malformed_json_arguments` |
| Unknown tool | Refused by the allowlist; `unknown_tool` error with the list of allowed tools goes back to the model. Nothing runs. | `ToolAllowlist`, `ActionValidator`, `PolicyEngine` | `test_unknown_tool_is_rejected`, `test_policy_read_tool_executes_and_unknown_tool_is_denied` |
| Invalid tool input | Pydantic validation; `invalid_arguments` error returned to the model, which can correct itself. Invalid `create_incident` arguments never create an approval. | `ToolValidator.validate_input`, `ActionValidator` | `test_invalid_input_goes_back_to_llm_which_corrects`, `test_invalid_incident_arguments_never_reach_a_human`, `test_tool_validator` |
| Invalid tool output | Output is validated against the output schema; a violation is an `invalid_output` failure, never a success. | `ToolValidator.validate_output`, `ToolExecutor` | `test_invalid_output_is_not_a_success`, `test_tool_validator` |
| Tool timeout | Per-attempt timeout from the tool policy, bounded by the execution deadline; `TimeoutError` is retried up to the tool's `max_retries`, then a `timeout` failure goes back to the model. | `ToolExecutor._run_with_policy`, `Deadline.run` | `test_tool_timeout_is_retried` |
| Tool transient error | `TransientToolError` is retried with backoff (`flaky-*` services); when retries are exhausted a `transient_error` failure goes back to the model. `create_incident` has 0 retries. | `ToolExecutor` | `test_retry_succeeds`, `test_retry_exhausted_goes_back_to_llm`, `test_create_incident_is_never_retried` |
| Tool permanent error | `ToolError` (for example unknown service) is not retried; `tool_error` goes back to the model. | `ToolExecutor` | `test_permanent_tool_error_is_not_retried` |
| Tool internal error | Any other exception from a tool is logged and returned as `unexpected_error`; the run continues. | `ToolExecutor._run_with_policy` | `test_tool_internal_error_is_controlled` |
| Infinite loop | `MAX_AGENT_STEPS` LLM decisions; the next step raises `LimitReached` and the run ends as `LIMIT_REACHED`. LangGraph recursion limit as backstop. | `ExecutionLimiter.check_before_step`, `AgentRunner._invoke` | `test_max_steps_reached` |
| Process crash | The run is continued from its checkpoint; writes are not repeated; 3 attempts at most. | `AgentRunner.recover`, `app/main.py` | `test_recovery.py` |
| Token budget | `LIMIT_REACHED` once `MAX_TOTAL_TOKENS` is used. | `ExecutionLimiter.check_before_step` | `test_token_budget_stops_the_run` |
| Long history | Older tool results are shortened in the LLM view only. | `ContextWindow` | `test_context_and_answer.py` |
| False final answer | Unknown incident id or claimed write: re-prompt once, then deliver with a correction. | `app/safety/answer_check.py` | `test_a_false_claim_is_sent_back_once_and_then_corrected` |
| Tool-call flood | At most `MAX_TOOL_CALLS` tool calls per execution, whatever the number per LLM turn; then `LIMIT_REACHED`. | `ExecutionLimiter.check_before_tool` | `test_tool_calls_are_capped_per_execution` |
| Repeated read call | The same tool with the same arguments runs at most `MAX_IDENTICAL_TOOL_CALLS` times; then a `repeated_call` error goes back to the model. | `AgentLoop._repeated` | `test_the_same_read_call_is_refused_after_two_runs` |
| Truncated answer | A text answer with finish reason `length` or `MAX_TOKENS` is not accepted; it is repaired like a malformed response. | `DecisionRouter.classify` | `test_truncated_answer_is_not_a_final_answer` |
| Stop by a limit | `LIMIT_REACHED` and `TIMEOUT` set a harness-written answer listing the tool calls completed and the changes made. | `AgentLoop._stop` | `test_step_limit_tells_the_user_what_was_done` |
| Rejection after a write | The answer states that the rejected call was not run and lists writes already made in the run. | `AgentLoop._writes`, `PromptManager.rejection_summary` | `test_rejection_after_a_write_reports_what_already_happened` |
| Reused provider call id | The harness numbers every call (`<step>.<index>`) and includes it in the call key, so a reused id never reuses an approval. | `AgentLoop._agent_step`, `ExecutionContext.call_key` | `test_a_reused_call_id_still_asks_for_its_own_approval` |
| Execution timeout | `Deadline` of `MAX_EXECUTION_SECONDS` of active time is applied inside every LLM and tool call, not only between steps; the run ends as `TIMEOUT`. Approval wait does not count. | `ExecutionLimiter`, `Deadline.run` | `test_deadline_reached`, `test_deadline_applies_during_llm_call`, `test_deadline_applies_during_tool_call`, `test_waiting_for_approval_is_not_execution_time` |
| Duplicate incident | One approval per call (`call_key` unique); a decision is made once (conditional update, 409 otherwise); resume happens once (`claim_for_resume`); executing the same call key again returns the stored result, and the incident insert itself is deduplicated by `call_key` in the same transaction, so a crash after the write cannot create a second incident. | `ApprovalManager`, `ApprovalRepository.resolve`, `ExecutionRepository.claim_for_resume`, `IdempotencyManager`, `IncidentRepository.create` | `test_duplicate_approval_is_refused`, `test_incident_idempotency`, `test_crash_after_the_write_does_not_create_a_second_incident`, `test_policy_write_tool_needs_exact_approved_payload` |
| Tampered payload | The hash of the call to run must equal the approved hash; otherwise `PolicyViolation` and `FAILED` without writing. | `PolicyEngine`, `ApprovalManager.matches` | `test_tampered_payload_is_not_executed` |
| Approval expired | Detected when a decision arrives; the run ends as `TIMEOUT`. | `ApprovalManager.resolve`, `AgentRunner.resolve` | `test_approval_expires` |
| Process restart while waiting | The checkpoint and the approval row survive; a new runner resumes the run. | `AsyncSqliteSaver`, `AgentRunner.resolve` | `test_resume_after_restart` |
| Unexpected crash in a node | Caught by the node wrapper; the run ends as `FAILED` (`internal error: ...`) instead of staying `RUNNING`. | `AgentLoop._node` | no dedicated test |

## Safety rules

1. Only registered tools can be called (allowlist); unknown names are refused.
2. Tool input is validated before execution; invalid calls never reach a human or a tool.
3. `create_incident` always requires human approval; `requires_approval` is fixed in the `ToolDefinition`, not in settings.
4. The LLM cannot approve: decisions only enter through `AgentRunner.resolve` (API or CLI).
5. The approval shows the exact arguments; only a call with the same payload hash can run (`PolicyViolation` otherwise).
6. An approval can be decided once; a second decision gets HTTP 409.
7. An approval expires after `APPROVAL_EXPIRY_SECONDS`.
8. Write calls are idempotent per call key and are not retried by default (`CREATE_INCIDENT_MAX_RETRIES=0`). The setting exists so the policy is visible in one place; a value above 0 is only safe because the incident insert is deduplicated by `call_key`.
9. Tool output is validated; invalid output is a failure.
10. Rejecting an action ends the run (`REJECTED`); no further LLM call is made.
11. Step and time limits bound every run; waiting for a human is excluded from the time limit but not from approval expiry.
12. Tool results are labelled untrusted in the system prompt. `<think>` blocks are stripped from the answer and the trace (the raw provider message is kept in the execution context only for replay to the model).
13. API keys are `SecretStr` and do not appear in `repr` or logs.

## Observability

Every event is written to the `steps` table (ordered by `id`, with `ts`, `step` and a JSON `payload`) and to the JSON
log. `GET /runs/{run_id}/trace` returns `messages` (the conversation, without provider metadata) and `steps`.

| Event `type` | Emitted by | Payload (main fields) |
|--------------|-----------|-----------------------|
| `execution_created` | `AgentRunner.start` | objective, provider, model, prompt_version |
| `llm_request` | `AgentLoop._llm_call` | attempt, messages |
| `llm_retry` | `AgentLoop._decide` | attempt, error, delay_s |
| `llm_decision` | `AgentLoop._llm_call` | latency_ms, content, stop_reason, tool_calls, input_tokens, output_tokens |
| `llm_malformed` | `AgentLoop._repair` | reason, repair_attempt |
| `tool_call` | `AgentLoop._tools_step` | tool, call_id, arguments |
| `tool_retry` | `AgentLoop._tools_step` | tool, attempt, delay_s, error, error_type, call_id |
| `tool_result` | `AgentLoop._finish_call` | tool, call_id, ok, error_type, error, attempts, latency_ms, replayed, output |
| `approval_requested` | `AgentLoop._approval_step` | approval_id, tool, arguments, expires_at |
| `approval_resolved` | `AgentRunner.resolve` | approval_id, decision, actor, reason, wait_seconds |
| `approval_expired` | `AgentRunner.resolve` | approval_id |
| `execution_resumed` | `AgentRunner.resolve` | none |
| `final_answer` | `AgentLoop._agent_step` | content |
| `limit_reached` | `AgentLoop._fail` | error |
| `execution_timeout` | `AgentLoop._fail` | error |
| `execution_failed` | `AgentLoop._fail` | error |
| `execution_finished` | `AgentRunner._finished` | status, steps, tool_calls, active_seconds, approval_wait_seconds, input_tokens, output_tokens, total_tokens |

`execution_finished` is written for every terminal status. A rejected run has no `final_answer` event; its answer is the
rejection summary stored in the execution. Token usage is also returned by `GET /runs/{run_id}` (`input_tokens`,
`output_tokens`) next to `active_seconds` and `approval_wait_seconds`.

## Technology stack

| Technology | Used for | Why |
|------------|----------|-----|
| Python 3.12 (3.11+) | Language | Async support, typing, ecosystem for LLM tooling. |
| FastAPI + Uvicorn | REST API, Swagger at `/docs` | Typed request/response models, automatic validation (422) and OpenAPI. |
| Typer | CLI (`agent run`, `agent serve`) | Small, typed CLI with an interactive approval prompt. |
| LangGraph (`StateGraph`) | Loop sequencing, checkpoint, `interrupt()` | Human-in-the-loop needs a pause that survives a process restart; LangGraph provides checkpointed state and `interrupt()`/`Command(resume=...)`, so we did not build a resume mechanism. Policies stay in our code, so the graph can be replaced without touching safety logic. |
| `langgraph-checkpoint-sqlite` + `aiosqlite` | Durable graph state | Zero-infrastructure persistence for the pause/resume feature. |
| LangChain (`langchain-core`, `langchain-openai`, `langchain-google-genai`) | Chat model clients | One tool-calling interface for LM Studio / Ollama (`ChatOpenAI`) and Gemini (`ChatGoogleGenerativeAI`); wrapped behind `BaseLLMProvider`. |
| Pydantic v2 + pydantic-settings | Schemas, tool validation, configuration | Same models validate API payloads, tool input/output and produce the JSON schema the LLM sees; settings come from env vars or `.env`. |
| SQLAlchemy 2.0 + SQLite | Executions, steps, approvals, incidents, idempotency | No server to install, easy to inspect and to run in tests. See [limitations](limitations.md). |
| Tenacity | Retries | Mature backoff-with-jitter retry, wrapped in `retrying()` so retries respect the deadline and are traced. |
| structlog | JSON logs | One structured line per event, tagged with `execution_id`. |
| pytest + pytest-asyncio, ruff | Tests, lint | 118 tests; async tests run without a server or network. |
| httpx | Error classification (and a dependency of the clients) | Detects transport errors as transient. |

Out of scope by decision: authentication, metrics/OpenTelemetry, PostgreSQL and an OpenAI-cloud provider
(see [limitations](limitations.md) for the plan).
