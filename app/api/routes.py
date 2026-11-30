"""REST endpoints: submit an objective, inspect an execution and its history, approve or reject."""

from fastapi import APIRouter, HTTPException, Request

from app.agent.context import ExecutionContext
from app.container import Container
from app.core.exceptions import ApprovalConflict
from app.schemas.api import CreateExecutionRequest, ExecutionView, ResolveApprovalRequest

router = APIRouter()


def _container(request: Request) -> Container:
    return request.app.state.container


def _view(c: Container, ctx: ExecutionContext) -> ExecutionView:
    pending = None
    if ctx.pending_approval_id and (a := c.db.approvals.get(ctx.pending_approval_id)):
        pending = {
            "id": a["id"],
            "tool": a["tool_name"],
            "arguments": a["arguments"],
            "expires_at": a["expires_at"].isoformat(),
        }
    return ExecutionView(
        id=ctx.id,
        objective=ctx.objective,
        status=ctx.status,
        steps=ctx.step,
        tool_calls=ctx.tool_call_count,
        input_tokens=ctx.input_tokens,
        output_tokens=ctx.output_tokens,
        active_seconds=ctx.active_seconds,
        approval_wait_seconds=ctx.approval_wait_seconds,
        final_answer=ctx.final_answer,
        error=ctx.error,
        pending_approval=pending,
    )


def _load(c: Container, run_id: str) -> ExecutionContext:
    ctx = c.db.executions.get(run_id)
    if ctx is None:
        raise HTTPException(404, "execution not found")
    return ctx


@router.post("/runs", response_model=ExecutionView)
async def create_run(body: CreateExecutionRequest, request: Request):
    """Run the agent until it finishes or pauses for approval."""
    c = _container(request)
    return _view(c, await c.runner.start(body.objective))


@router.get("/runs/{run_id}", response_model=ExecutionView)
def get_run(run_id: str, request: Request):
    c = _container(request)
    return _view(c, _load(c, run_id))


@router.get("/runs/{run_id}/trace")
def get_trace(run_id: str, request: Request):
    """Execution history: the messages exchanged with the LLM and every recorded step."""
    c = _container(request)
    ctx = _load(c, run_id)
    return {
        "run_id": run_id,
        "messages": [m.model_dump(exclude={"meta"}) for m in ctx.messages],
        "steps": c.db.steps.list(run_id),
    }


@router.post("/runs/{run_id}/approvals/{approval_id}", response_model=ExecutionView)
async def resolve_approval(run_id: str, approval_id: str, body: ResolveApprovalRequest, request: Request):
    """Approve or reject a pending create_incident call; the execution then resumes."""
    c = _container(request)
    _load(c, run_id)
    try:
        ctx = await c.runner.resolve(run_id, approval_id, body.decision == "approve", "api-user", body.reason)
    except ApprovalConflict as e:
        raise HTTPException(409, str(e)) from e
    return _view(c, ctx)
