"""Accept OTLP JSON from a producer into the registered managed trace source."""

import os
from pathlib import Path

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

from draftfit.agent_traces.collector import (
    MAX_BATCH,
    authorized,
    private_dir,
    store_batch,
)
from draftfit.agent_traces.otlp import OTLP_PATHS


def install_ingress(app, store):
    async def receive(request: Request):
        if len(request.headers.getlist("authorization")) != 1 or not authorized(
            request.headers.get("authorization", ""),
            os.getenv("DRAFTFIT_PRODUCER_TOKEN"),
        ):
            raise HTTPException(
                401, "Producer token required.", headers={"WWW-Authenticate": "Bearer"}
            )
        media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if (
            media != "application/json"
            or request.headers.get("content-encoding", "identity") != "identity"
        ):
            raise HTTPException(415, "Send uncompressed OTLP JSON.")
        length = request.headers.get("content-length")
        if length is not None:
            if not length.isascii() or not length.isdecimal() or len(length) > 20:
                raise HTTPException(400, "Invalid content length.")
            if int(length) > MAX_BATCH:
                raise HTTPException(413, "Trace batch too large.")

        def destination():
            paths = [
                item["path"]
                for item in store.list("trace_source")
                if item.get("kind") == "otel" and item.get("managed") is True
            ]
            if len(paths) != 1:
                raise HTTPException(409, "Register one managed OpenTelemetry source.")
            return Path(paths[0])

        path = await run_in_threadpool(destination)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_BATCH:
                raise HTTPException(413, "Trace batch too large.")
            body.extend(chunk)
        if length is not None and len(body) != int(length):
            raise HTTPException(400, "Incomplete trace batch.")

        def persist():
            if destination() != path:
                raise HTTPException(409, "Managed source changed during upload.")
            try:
                directory = private_dir(path)
            except (ValueError, OSError):
                raise HTTPException(503, "Managed spool is unavailable.") from None
            try:
                store_batch(directory, body, request.url.path)
            except (ValueError, RecursionError):
                raise HTTPException(400, "Invalid OTLP JSON.") from None
            except OSError:
                raise HTTPException(503, "Could not persist trace batch.") from None

        await run_in_threadpool(persist)
        return {}

    for route in OTLP_PATHS:
        app.post(route, include_in_schema=False)(receive)
