"""Loopback-only ASGI application. Queue mutation stays on the event loop."""

import asyncio
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi import Request as HTTPRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .memory import Guard
from .quality import select_options
from .scheduler import Scheduler
from .state import EDGES, Options, Request


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = "tiny-a2d-mdlm"
    prompt: str = Field(min_length=1, max_length=8192)
    suffix: str | None = Field(None, max_length=8192)
    max_new_tokens: int = Field(32, ge=1, le=512)
    steps: int = Field(32, ge=1, le=512)
    policy: str = "reference"
    task: str = "completion"
    quality: float = Field(0.5, ge=0, le=1)
    seed: int = Field(42, ge=0, le=2**32 - 1)
    timeout: float = Field(60, gt=0, le=300)
    trace_level: Literal["off", "request"] = "request"
    priority: int = Field(0, ge=0, le=10)


def create_app(a, key="tiny-a2d-mdlm", capacity=32, budget=7, table=()):
    scheduler = Scheduler(a, capacity=capacity, guard=Guard(budget))
    records = {}
    stop = asyncio.Event()
    signal = asyncio.Event()

    async def worker():
        while not stop.is_set():
            await signal.wait()
            signal.clear()
            await asyncio.sleep(0.004)
            while scheduler.queue and not stop.is_set():
                batch = scheduler.take()
                try:
                    await asyncio.to_thread(scheduler.run, batch)
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    for r in batch:
                        if r.status in EDGES:
                            r.move("FAILED")
                        r.error = type(error).__name__
                    if isinstance(error, RuntimeError) and "CUDA" in str(error):
                        stop.set()
                        break

    @asynccontextmanager
    async def lifespan(app):
        job = asyncio.create_task(worker())
        try:
            yield
        finally:
            stop.set()
            signal.set()
            for r, _, _ in records.values():
                r.cancel.set()
            await job
            scheduler.take()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: HTTPRequest, exc):
        return JSONResponse(
            status_code=422, content={"detail": "invalid request fields"}
        )

    @app.get("/health")
    def health():
        return {"ready": not stop.is_set()}

    @app.get("/v1/models")
    def models():
        return [key]

    @app.get("/v1/capabilities")
    def capabilities():
        return a.spec.describe()

    @app.get("/v1/runtime/status")
    async def status():
        return {
            "queued": len(scheduler.queue),
            "capacity": capacity,
            "budget_gib": budget,
            "ready": not stop.is_set(),
        }

    @app.get("/v1/requests/{request_id}")
    async def lookup(request_id: str):
        if request_id not in records:
            raise HTTPException(404, "unknown request")
        r, policy, fallback = records[request_id]
        return {
            "request_id": r.id,
            "revision": a.spec.revision,
            "output": r.text if r.status == "COMPLETED" else None,
            "status": r.status,
            "reason": r.reason,
            "actual_length": r.metrics.get("actual"),
            "requested_policy": policy,
            "executed_policy": r.options.policy,
            "fallback": fallback,
            "metrics": {
                k: v
                for k, v in r.metrics.items()
                if k.endswith("_ms") or k in ("peak", "calls", "steps")
            },
            "error": "inference failure" if r.error else None,
        }

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel(request_id: str):
        if request_id not in records:
            raise HTTPException(404, "unknown request")
        r = records[request_id][0]
        if r.status in EDGES:
            r.cancel.set()
        return await lookup(request_id)

    async def submit(body, infill):
        if stop.is_set():
            raise HTTPException(503, "worker unavailable")
        if body.model != key:
            raise HTTPException(400, "model not resident")
        if infill != (body.suffix is not None) or (infill and a.spec.block):
            raise HTTPException(400, "invalid infill context")
        try:
            options, fallback = select_options(
                a,
                body.prompt,
                Options(
                    body.max_new_tokens,
                    body.steps,
                    policy=body.policy,
                    seed=body.seed,
                    trace=body.trace_level,
                ),
                body.task,
                table,
                scheduler.guard.budget,
                body.quality,
            )
            r = Request(
                body.prompt,
                options,
                body.suffix,
                deadline=perf_counter() + body.timeout,
                priority=body.priority,
                task=body.task,
            )
            scheduler.add(r)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        if r.status == "REJECTED":
            raise HTTPException(429, r.reason)
        if len(records) >= capacity + 256:
            for ident, (old, _, _) in list(records.items()):
                if old.status not in EDGES:
                    del records[ident]
                    break
        records[r.id] = (r, body.policy, fallback)
        signal.set()
        return await lookup(r.id)

    @app.post("/v1/generate", status_code=202)
    async def generate(body: Body):
        return await submit(body, False)

    @app.post("/v1/infilling", status_code=202)
    async def infill(body: Body):
        return await submit(body, True)

    return app
