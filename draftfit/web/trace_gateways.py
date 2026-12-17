"""Own the opt-in model capture listener for one workspace lifespan."""

import threading

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from draftfit.agent_traces.gateway import create_gateway
from draftfit.agent_traces.protocols import ROUTES


class Listener(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    client: str
    session_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")
    upstream_port: int = Field(ge=1, le=65535)
    port: int = Field(default=4319, ge=1, le=65535)

    @model_validator(mode="after")
    def distinct_ports(self):
        if self.client not in ROUTES:
            raise ValueError("Unsupported capture client.")
        if self.port == self.upstream_port:
            raise ValueError("Listener and upstream ports must differ.")
        return self


class TraceGateways:
    def __init__(self, store, allowed):
        self.store = store
        self.allowed = allowed
        self.lock = threading.RLock()
        self.running = None
        self.config = None
        self.router = APIRouter(prefix="/api/trace-gateway")
        self.router.add_api_route("", self.status, methods=["GET"])
        self.router.add_api_route("", self.enable, methods=["PUT"])
        self.router.add_api_route("", self.close, methods=["DELETE"])
        self.router.add_api_route("/restart", self.restart, methods=["POST"])

    def status(self):
        with self.lock:
            return {
                "running": self.running is not None,
                "config": self.config,
                "endpoint": (
                    f"http://127.0.0.1:{self.config.port}{ROUTES[self.config.client]}"
                    if self.running
                    else None
                ),
            }

    def enable(self, body: Listener):
        with self.lock:
            if not self.allowed:
                raise HTTPException(
                    403, "Start the workspace with --allow-local-execution."
                )
            if self.running:
                if self.config == body:
                    return self.status()
                raise HTTPException(
                    409, "Stop the current listener before changing settings."
                )
            try:
                server = create_gateway(
                    body.client,
                    body.session_id,
                    body.upstream_port,
                    body.port,
                    self.store.path("trace-gateway"),
                )
            except OSError as exc:
                raise HTTPException(
                    409, f"Could not start the capture listener: {exc.strerror}."
                ) from None
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
            )
            try:
                self.store.put(
                    "trace_source",
                    {
                        "id": "gateway-otlp",
                        "kind": "otel",
                        "path": str(server.directory),
                    },
                )
                thread.start()
            except BaseException:
                server.server_close()
                raise
            self.config = body
            self.running = server, thread
            return self.status()

    def close(self):
        with self.lock:
            if self.running:
                server, thread = self.running
                server.shutdown()
                thread.join()
                server.server_close()
                self.running = None
            return self.status()

    def restart(self):
        with self.lock:
            if not self.config:
                raise HTTPException(409, "Enable capture with a session ID first.")
            self.close()
            return self.enable(self.config)
