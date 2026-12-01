import socket
from contextlib import closing

from fastapi.testclient import TestClient

from draftfit.web.server import create_app


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_listener_ownership_and_source_across_workspace_restart(tmp_path):
    root = "/api/trace-gateway"
    body = dict(client="pi", session_id="one", upstream_port=8000, port=port())
    state = tmp_path / "state"
    for enabled in (False, True, True):
        app = create_app(tmp_path, state, allow_local_execution=enabled)
        with TestClient(app) as client:
            client.headers["X-Draftfit-Token"] = client.get("/api/bootstrap").json()[
                "token"
            ]
            assert not client.get(root).json()["running"]
            if not enabled:
                assert client.put(root, json=body).status_code == 403
                continue
            with socket.socket() as taken:
                taken.bind(("127.0.0.1", 0))
                taken.listen()
                assert (
                    client.put(
                        root, json={**body, "port": taken.getsockname()[1]}
                    ).status_code
                    == 409
                )
            for _ in range(2):
                assert client.put(root, json=body).json()["running"]
            assert (
                client.put(root, json={**body, "session_id": "other"}).status_code
                == 409
            )
            assert client.post(root + "/restart").json()["running"]
            assert not client.delete(root).json()["running"]
            assert client.put(root, json=body).json()["running"]
            with closing(
                socket.create_connection(("127.0.0.1", body["port"]), timeout=2)
            ):
                pass
            (source,) = client.get("/api/trace-training").json()["sources"]
            assert source["kind"] == "otel"
            assert not app.state.store.list("job")
        with socket.socket() as probe:
            assert probe.connect_ex(("127.0.0.1", body["port"])) != 0


def test_capture_metadata_bounds_and_raw_body_is_not_a_fallback():
    import json

    import pytest

    from draftfit.agent_traces.formats import normalize_otlp

    attrs = {
        "gen_ai.request.model": "model",
        "gen_ai.conversation.id": "session",
        "gen_ai.input.messages": '[{"role":"user","content":"hi"}]',
        "gen_ai.output.messages": '[{"role":"assistant","content":"hi"}]',
        "draftfit.request.body": '{"original_input_ids":[1]}',
    }

    def call():
        span = {
            "traceId": "trace",
            "spanId": "span",
            "attributes": [
                {"key": k, "value": {"stringValue": v}} for k, v in attrs.items()
            ],
        }
        return next(
            normalize_otlp(
                {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}, line=1
            )
        )

    assert "original_input_ids" not in call()
    for ids in ([True], [-1], [0] * 32769):
        attrs["draftfit.original_input_ids"] = json.dumps(ids)
        with pytest.raises(ValueError):
            call()
    del attrs["draftfit.original_input_ids"]
    attrs["draftfit.chat_template_kwargs"] = json.dumps({"variable": "x" * 262144})
    with pytest.raises(ValueError):
        call()
