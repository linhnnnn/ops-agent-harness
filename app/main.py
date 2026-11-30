"""FastAPI entry point: `uvicorn app.main:app` (Swagger UI at /docs)."""

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from app.api.routes import router
from app.container import Container, build_container
from app.core.config import get_settings
from app.core.logging import log


async def recovery_loop(container: Container, interval: float) -> None:
    """Pick up executions whose process died (at start-up and then every ``interval`` seconds)."""
    while True:
        try:
            if picked := await container.runner.recover_interrupted():
                log.info("executions_recovered", ids=picked)
        except Exception:
            log.exception("recovery_loop_failed")
        await asyncio.sleep(interval)


def create_app(container: Container | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = c = container or build_container(get_settings())
        interval = c.settings.recovery_interval_seconds
        sweeper = asyncio.create_task(recovery_loop(c, interval)) if interval > 0 else None
        yield
        if sweeper:
            sweeper.cancel()
            with suppress(asyncio.CancelledError):
                await sweeper
        await c.runner.aclose()

    app = FastAPI(title="OpsAgent - Agent Harness", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
