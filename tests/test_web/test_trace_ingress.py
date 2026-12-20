import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from draftfit.web import trace_ingress
from draftfit.web.store import Store


@pytest.mark.parametrize(
    ("route", "resource", "scope", "entries", "wrong"),
    [
        ("/v1/traces", "resourceSpans", "scopeSpans", "spans", "resourceLogs"),
        ("/v1/logs", "resourceLogs", "scopeLogs", "logRecords", "resourceSpans"),
    ],
)
def test_only_managed_source_accepts_bounded_producer_stream(
    tmp_path, monkeypatch, route, resource, scope, entries, wrong
):
    store = Store(tmp_path / "state")
    spool = tmp_path / "spool"
    app = FastAPI()
    trace_ingress.install_ingress(app, store)
    headers = {"Authorization": "Bearer producer", "Content-Type": "application/json"}
    envelope = {resource: [{scope: [{entries: [{"traceId": "t", "spanId": "s"}]}]}]}
    batch = json.dumps(envelope).encode()
    try:
        with TestClient(app) as client:

            def post(content=batch, **kwargs):
                return client.post(
                    route,
                    content=content,
                    headers=kwargs.get("headers", headers),
                )

            monkeypatch.delenv("DRAFTFIT_PRODUCER_TOKEN", raising=False)
            assert post().status_code == 401
            monkeypatch.setenv("DRAFTFIT_PRODUCER_TOKEN", "producer")
            assert post(headers={"x-draftfit-token": "producer"}).status_code == 401
            store.put(
                "trace_source", {"id": "manual", "kind": "otel", "path": str(tmp_path)}
            )
            store.put(
                "trace_source",
                {
                    "id": "lang",
                    "kind": "langfuse",
                    "managed": True,
                    "path": str(tmp_path),
                },
            )
            assert post().status_code == 409
            source = {
                "id": "managed",
                "kind": "otel",
                "managed": True,
                "path": str(spool),
            }
            store.put("trace_source", source)
            assert post(json.dumps({wrong: []})).status_code == 400
            error = post(b'{"private-example":')
            assert error.status_code == 400
            assert "private-example" not in error.text
            invalid = {resource: [{scope: [{entries: ["private-example"]}]}]}
            error = post(json.dumps(invalid))
            assert error.status_code == 400
            assert "private-example" not in error.text
            monkeypatch.setattr(trace_ingress, "MAX_BATCH", len(batch))
            assert post(iter([batch, b" "])).status_code == 413
            assert (
                post(headers={**headers, "Content-Encoding": "gzip"}).status_code == 415
            )
            assert post(b"{}").status_code == 400
            assert not list(spool.glob("*.json"))
            assert post(iter([batch[:4], batch[4:]])).json() == {}
            assert post().status_code == 200
            (path,) = spool.glob("*.json")
            assert json.loads(path.read_bytes()) == envelope
            assert path.stat().st_mode & 0o777 == 0o600
            store.delete("trace_source", "managed")
            assert post().status_code == 409
    finally:
        store.close()


def test_workspace_tokens_over_http(tmp_path, monkeypatch):
    import http.client
    import socket
    import threading
    import time

    import uvicorn

    from draftfit.agent_traces.sources import read_calls
    from draftfit.web.server import create_app

    monkeypatch.setenv("DRAFTFIT_PRODUCER_TOKEN", "producer")
    app = create_app(tmp_path, tmp_path / "workspace")
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        worker = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        worker.start()
        client = http.client.HTTPConnection(*sock.getsockname(), timeout=4)
        try:
            deadline = time.monotonic() + 5
            while (
                not server.started and worker.is_alive() and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            assert server.started

            def exchange(method, path, body=None, headers=None):
                client.request(method, path, body, headers or {})
                response = client.getresponse()
                return response.status, json.loads(response.read())

            status, bootstrap = exchange("GET", "/api/bootstrap")
            assert status == 200
            ui = {
                "x-draftfit-token": bootstrap["token"],
                "Content-Type": "application/json",
            }
            producer = {
                "Authorization": "Bearer producer",
                "Content-Type": "application/json",
            }
            source = b'{"kind":"otel","managed":true}'
            route = "/api/trace-training/sources"
            assert exchange("POST", route, source, producer)[0] == 403
            status, registered = exchange("POST", route, source, ui)
            assert status == 200
            attrs = [
                {
                    "key": "gen_ai." + key + ".messages",
                    "value": {
                        "stringValue": json.dumps(
                            [{"role": role, "content": "chunked exchange"}]
                        )
                    },
                }
                for key, role in (("input", "user"), ("output", "assistant"))
            ]
            batch = json.dumps(
                {
                    "resourceSpans": [
                        {
                            "scopeSpans": [
                                {
                                    "spans": [
                                        {
                                            "traceId": "a" * 32,
                                            "spanId": "b" * 16,
                                            "attributes": attrs,
                                        }
                                    ]
                                }
                            ]
                        }
                    ]
                }
            ).encode()
            assert exchange("POST", "/v1/traces", batch, ui)[0] == 401
            assert exchange(
                "POST", "/v1/traces", iter([batch[:8], batch[8:]]), producer
            ) == (200, {})
            from pathlib import Path

            (path,) = Path(registered["path"]).glob("*.json")
            (call,) = read_calls("otel", path)
            assert call["messages"][0]["content"] == "chunked exchange"
            logs = (
                batch.replace(b"resourceSpans", b"resourceLogs")
                .replace(b"scopeSpans", b"scopeLogs")
                .replace(b'"spans"', b'"logRecords"')
            )
            assert exchange("POST", "/v1/logs", logs, ui)[0] == 401
            assert exchange("POST", "/v1/logs", batch, producer)[0] == 400
            assert exchange("POST", "/v1/logs", logs, producer) == (200, {})
            from draftfit.agent_traces.dataset import snapshot

            assert snapshot([registered], tmp_path)["call_count"] == 1
        finally:
            client.close()
            server.should_exit = True
            worker.join(6)
