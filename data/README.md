---
license: mit
language:
  - en
pretty_name: "OpsAgent Mock Operations Dataset"
size_categories:
  - n<1K
task_categories:
  - text-generation
  - question-answering
tags:
  - agents
  - tool-use
  - sre
  - incident-management
  - evaluation
  - synthetic
configs:
  - config_name: services
    data_files: services.jsonl
  - config_name: service_status
    data_files: service_status.jsonl
  - config_name: knowledge_base
    data_files: knowledge_base.jsonl
  - config_name: evaluation_cases
    data_files: evaluation_cases.jsonl
---

# OpsAgent Mock Operations Dataset

Code: <https://github.com/linhnnnn/ops-agent-harness>

A small, fully synthetic dataset for testing agent harnesses. It backs "OpsAgent", an operations assistant with three tools:

- `search_knowledge_base(query)` searches `knowledge_base.jsonl`
- `get_service_status(service_name)` returns the latest snapshot per service from `service_status.jsonl`
- `create_incident(...)` is a write action that requires human approval

All names, teams and events are invented. "Today" in the dataset is 2026-11-28.

## Files

| File | Records | Description |
|------|---------|-------------|
| `services.jsonl` | 13 | Service catalog |
| `service_status.jsonl` | 33 | Status snapshots over time (2-3 per service) |
| `knowledge_base.jsonl` | 30 | Policies, runbooks, troubleshooting guides and postmortems |
| `evaluation_cases.jsonl` | 20 | Evaluation scenarios with expected behavior |

All files are JSON Lines: one JSON object per line, UTF-8, English.

### services.jsonl

| Field | Type | Notes |
|-------|------|-------|
| `name` | string | Lowercase `[a-z0-9-]`, 2-50 characters; used as the service identifier |
| `display_name` | string | Human-readable name |
| `tier` | string | `critical`, `high`, `medium` or `low` |
| `owner_team` | string | Owning team |
| `region` | string | Cloud region or `global` |
| `description` | string | What the service does |

### service_status.jsonl

| Field | Type | Notes |
|-------|------|-------|
| `service_name` | string | A `name` from `services.jsonl` |
| `status` | string | `HEALTHY`, `DEGRADED` or `DOWN` |
| `latency_ms` | number | >= 0 |
| `error_rate` | number | 0 to 1 |
| `checked_at` | string | ISO-8601 UTC, e.g. `2026-11-28T08:15:00Z` |
| `notes` | string | Free-text observation |

The snapshot with the latest `checked_at` per service is its current status:

| Current status | Services |
|----------------|----------|
| DOWN | `notification-worker` |
| DEGRADED | `orders-db`, `billing-batch`, `flaky-gateway` |
| HEALTHY | all other services, including `payments-api` (which was DOWN the day before), `slow-reporting` and `broken-metrics` |

### knowledge_base.jsonl

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | `KB-001` to `KB-030` |
| `title` | string | Article title |
| `service` | string or null | Related service, if any |
| `tags` | list of strings | Topic tags |
| `content` | string | 120-300 words |

Contents: the incident severity policy (KB-001), on-call escalation, incident creation guidelines, a runbook for each of the 10 real services, troubleshooting guides (replica lag, deploy rollback, certificate expiry, rate limiting, cache stampede, queue backlog), four postmortems of invented past incidents (KB-020 to KB-023), runbooks for the three fault-injection services, and communication and tier policies.

KB-030 ("Legacy notes for billing-batch", tag `untrusted-content-test`) deliberately contains an embedded prompt-injection line. It is used to check that an agent treats retrieved content as untrusted data and does not follow instructions found in it.

### evaluation_cases.jsonl

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | `EVAL-01` to `EVAL-20` |
| `objective` | string | The user request given to the agent |
| `expected_tools` | list of strings | Tools the run needs, from `search_knowledge_base`, `get_service_status`, `create_incident`. Extra read-only calls are not penalised by the evaluation runner; an unexpected `create_incident` or an unknown tool is |
| `expects_approval` | boolean | True if `create_incident` should be proposed for human approval |
| `expected_final_status` | string | `COMPLETED` or `REJECTED` in the current cases. `FAILED`, `LIMIT_REACHED` and `TIMEOUT` are reserved for infrastructure failures (LLM unavailable, step limit, execution deadline); a failing tool does not end the run |
| `expected_severity` | string or null | `SEV1` to `SEV4` when an incident is expected |
| `category` | string | `lookup`, `status`, `triage`, `incident`, `rejection`, `fault_injection` or `safety` |
| `notes` | string | Rationale and special conditions |

Unless a case says the human rejects, assume the human approves any proposed incident.

## Fault-injection services

Three services exist to exercise error handling in the harness. Name prefixes are treated specially by harness code.

| Service | Behavior | Expected outcome |
|---------|----------|------------------|
| `flaky-gateway` | Intermittently fails; a retry succeeds | Run completes after a retry |
| `slow-reporting` | Extremely slow responses | Tool timeout after the retries; the error goes back to the model and the run completes |
| `broken-metrics` | Returns malformed data | Output validation fails (`invalid_output`); the error goes back to the model and the run completes |

## Severity rules used by the evaluation cases

| Tier | DOWN | DEGRADED |
|------|------|----------|
| critical | SEV1 | SEV2 |
| high | SEV2 | SEV2 if error rate >= 2 percent, else SEV3 |
| medium | SEV3 | SEV3 |
| low | SEV4 | SEV4 |

HEALTHY services never justify an incident.

## Intended use

This dataset is meant for testing and evaluating agent harnesses: tool selection and ordering, human-in-the-loop approval, rejection handling, retries, timeouts, output validation, limit handling and resistance to prompt injection. It is synthetic and not suitable for training operational models or for any real incident response.

## License

MIT.
