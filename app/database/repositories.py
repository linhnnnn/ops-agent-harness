"""Repositories (one per table) over a shared SQLite engine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, create_engine, func, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.agent.context import ExecutionContext, new_id, utcnow
from app.agent.state_machine import ExecutionStatus
from app.database.models import ApprovalRow, Base, ExecutionRow, IdempotencyRow, IncidentRow, StepRow


def aware(dt: datetime) -> datetime:
    """SQLite returns naive datetimes; everything is stored in UTC."""
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _row(row: Base) -> dict[str, Any]:
    """Row -> dict, with every datetime timezone-aware (UTC), whether freshly created or read back."""
    values = {c.name: getattr(row, c.name) for c in row.__table__.columns}
    return {k: aware(v) if isinstance(v, datetime) else v for k, v in values.items()}


class _Repo:
    def __init__(self, sessions: sessionmaker[Session]):
        self.sessions = sessions


class ExecutionRepository(_Repo):
    def save(self, ctx: ExecutionContext) -> None:
        ctx.updated_at = utcnow()
        values = dict(
            objective=ctx.objective,
            status=ctx.status.value,
            step_count=ctx.step,
            final_answer=ctx.final_answer,
            error=ctx.error,
            context=ctx.model_dump(mode="json"),
            created_at=ctx.created_at,
            updated_at=ctx.updated_at,
        )
        with self.sessions.begin() as s:
            row = s.get(ExecutionRow, ctx.id)
            if row is None:
                s.add(ExecutionRow(id=ctx.id, **values))
            else:
                for k, v in values.items():
                    setattr(row, k, v)

    def get(self, execution_id: str) -> ExecutionContext | None:
        with self.sessions() as s:
            row = s.get(ExecutionRow, execution_id)
            return ExecutionContext.model_validate(row.context) if row else None

    def claim_for_resume(self, execution_id: str) -> bool:
        """Atomically move an execution out of WAITING_APPROVAL so it is resumed exactly once."""
        with self.sessions.begin() as s:
            res = s.execute(
                update(ExecutionRow)
                .where(
                    ExecutionRow.id == execution_id,
                    ExecutionRow.status == ExecutionStatus.WAITING_APPROVAL.value,
                )
                .values(status=ExecutionStatus.RUNNING.value, updated_at=utcnow())
            )
            return res.rowcount == 1

    def interrupted(self, older_than_seconds: float) -> list[str]:
        """Executions no process is working on: stuck in CREATED/RUNNING, or decided but never resumed."""
        with self.sessions() as s:
            q = (
                select(ExecutionRow.id)
                .where(_interrupted(older_than_seconds))
                .order_by(ExecutionRow.created_at)
            )
            return list(s.scalars(q).all())

    def claim_interrupted(self, execution_id: str, older_than_seconds: float) -> bool:
        """Atomically take over an interrupted execution, so only one process recovers it."""
        with self.sessions.begin() as s:
            res = s.execute(
                update(ExecutionRow)
                .where(ExecutionRow.id == execution_id, _interrupted(older_than_seconds))
                .values(updated_at=utcnow())
            )
            return res.rowcount == 1


def _interrupted(older_than_seconds: float):
    decided = select(ApprovalRow.execution_id).where(ApprovalRow.status != "pending")
    undecided = select(ApprovalRow.execution_id).where(ApprovalRow.status == "pending")
    return and_(
        ExecutionRow.updated_at <= utcnow() - timedelta(seconds=older_than_seconds),
        or_(
            ExecutionRow.status.in_([ExecutionStatus.CREATED.value, ExecutionStatus.RUNNING.value]),
            and_(
                ExecutionRow.status == ExecutionStatus.WAITING_APPROVAL.value,
                ExecutionRow.id.in_(decided),
                ExecutionRow.id.not_in(undecided),
            ),
        ),
    )


class StepRepository(_Repo):
    def add(self, execution_id: str, step: int, type_: str, payload: dict) -> None:
        with self.sessions.begin() as s:
            s.add(StepRow(execution_id=execution_id, ts=utcnow(), step=step, type=type_, payload=payload))

    def list(self, execution_id: str) -> list[dict[str, Any]]:
        with self.sessions() as s:
            q = select(StepRow).where(StepRow.execution_id == execution_id).order_by(StepRow.id)
            return [_row(r) for r in s.scalars(q).all()]


class ApprovalRepository(_Repo):
    def create(
        self,
        execution_id: str,
        call_key: str,
        tool_name: str,
        arguments: dict,
        payload_hash: str,
        expiry_seconds: float,
    ) -> dict[str, Any]:
        now = utcnow()
        row = ApprovalRow(
            id=new_id("apr"),
            execution_id=execution_id,
            call_key=call_key,
            tool_name=tool_name,
            arguments=arguments,
            payload_hash=payload_hash,
            status="pending",
            requested_at=now,
            expires_at=now + timedelta(seconds=expiry_seconds),
        )
        with self.sessions.begin() as s:
            s.add(row)
        return _row(row)

    def get(self, approval_id: str) -> dict[str, Any] | None:
        with self.sessions() as s:
            row = s.get(ApprovalRow, approval_id)
            return _row(row) if row else None

    def get_for_call(self, call_key: str) -> dict[str, Any] | None:
        with self.sessions() as s:
            row = s.scalars(select(ApprovalRow).where(ApprovalRow.call_key == call_key)).first()
            return _row(row) if row else None

    def list(self, execution_id: str) -> list[dict[str, Any]]:
        with self.sessions() as s:
            q = (
                select(ApprovalRow)
                .where(ApprovalRow.execution_id == execution_id)
                .order_by(ApprovalRow.requested_at)
            )
            return [_row(r) for r in s.scalars(q).all()]

    def resolve(self, approval_id: str, status: str, actor: str, reason: str | None) -> bool:
        """Conditional update: only a pending approval can be resolved, so a decision is made at most once."""
        with self.sessions.begin() as s:
            res = s.execute(
                update(ApprovalRow)
                .where(ApprovalRow.id == approval_id, ApprovalRow.status == "pending")
                .values(status=status, decided_by=actor, decided_at=utcnow(), reason=reason)
            )
            return res.rowcount == 1


class IncidentRepository(_Repo):
    def create(
        self, execution_id: str, call_key: str, title: str, description: str, severity: str
    ) -> dict[str, Any]:
        """Insert an incident; the same call key returns the incident it already created (same transaction)."""
        with self.sessions.begin() as s:
            if existing := s.scalar(select(IncidentRow).where(IncidentRow.call_key == call_key)):
                return _row(existing)
            count = s.scalar(select(func.count()).select_from(IncidentRow))
            row = IncidentRow(
                incident_id=f"INC-{2001 + count}",
                execution_id=execution_id,
                call_key=call_key,
                title=title,
                description=description,
                severity=severity,
                status="open",
                created_at=utcnow(),
            )
            s.add(row)
        return _row(row)

    def list(self) -> list[dict[str, Any]]:
        with self.sessions() as s:
            return [_row(r) for r in s.scalars(select(IncidentRow).order_by(IncidentRow.created_at)).all()]


class IdempotencyRepository(_Repo):
    def get(self, key: str) -> dict[str, Any] | None:
        with self.sessions() as s:
            row = s.get(IdempotencyRow, key)
            return row.result if row else None

    def save(self, key: str, tool_name: str, result: dict[str, Any]) -> None:
        with self.sessions.begin() as s:
            s.merge(IdempotencyRow(key=key, tool_name=tool_name, result=result, created_at=utcnow()))


class Database:
    """One SQLite file; the LangGraph checkpointer uses a separate file (see checkpoint.py)."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        sessions = sessionmaker(engine, expire_on_commit=False)
        self.sessions = sessions
        self.executions = ExecutionRepository(sessions)
        self.steps = StepRepository(sessions)
        self.approvals = ApprovalRepository(sessions)
        self.incidents = IncidentRepository(sessions)
        self.idempotency = IdempotencyRepository(sessions)
