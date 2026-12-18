import json
import shlex
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from draftfit.data.qwen3_4b import REVISION, TARGET
from draftfit.web.server import create_app

API = "/api/trace-training"


def login(client):
    client.headers["x-draftfit-token"] = client.get("/api/bootstrap").json()["token"]


@pytest.mark.parametrize("kind", ["otel", "langfuse"])
def test_managed_history_stays_with_its_registered_owner_after_removal(tmp_path, kind):
    state = tmp_path / "state"
    data = dict(kind=kind, managed=True, contributor="alice")
    with TestClient(create_app(tmp_path, state)) as client:
        login(client)
        source = client.post(API + "/sources", json=data).json()
        (Path(source["path"]) / "old.json").write_text("{}")
        assert client.delete(API + "/sources/" + source["id"]).status_code == 200
    with TestClient(create_app(tmp_path, state)) as client:
        login(client)
        other = client.post(API + "/sources", json={**data, "contributor": "bob"})
        assert other.status_code == 400
        assert client.post(API + "/sources", json=data).json()["path"] == source["path"]


def test_a_contributor_cannot_be_silently_replaced(tmp_path):
    folder = tmp_path / "inbox"
    folder.mkdir()
    source = {"kind": "otel", "path": str(folder), "contributor": "worker-1"}
    with TestClient(create_app(tmp_path, tmp_path / "state")) as client:
        login(client)

        def add(label):
            return client.post(API + "/sources", json={**source, "contributor": label})

        first = add("worker-1").json()
        assert first["contributor"] == "worker-1"
        assert add("worker-1").json() == first
        assert add("worker-2").status_code == 400
        assert add("../invalid").status_code == 422


def test_sources_and_schedule_survive_restart_but_execution_needs_opt_in(tmp_path):
    data = tmp_path / "source"
    data.mkdir()
    state = tmp_path / "workspace"
    app = create_app(tmp_path, state, allow_local_execution=True)
    with TestClient(app) as client:
        body = {"kind": "codex", "path": str(data)}
        assert client.post(API + "/sources", json=body).status_code == 403
        login(client)
        source = client.post(API + "/sources", json=body).json()
        assert client.post(API + "/sources", json=body).json() == source
        assert (
            client.post(API + "/sources", json={**body, "path": str(state)}).status_code
            == 400
        )
        config = {"recipe": "tiny-cpu", "enabled": True, "interval_minutes": 1}
        assert client.put(API + "/schedule", json=config).status_code == 200
        overdue = app.state.store.get("trace_schedule", "trace_schedule")
        overdue["next_run_at"] = time.time() - 2
        app.state.store.put("trace_schedule", overdue)

    with TestClient(create_app(tmp_path, state)) as client:
        login(client)
        assert client.get(API).json()["sources"] == [source]
        assert client.get(API).json()["next_run_at"] == overdue["next_run_at"]
        assert client.post(API + "/run").status_code == 409
        assert not client.get(API).json()["runs"]

    with TestClient(create_app(tmp_path, state, allow_local_execution=True)) as client:
        login(client)
        deadline = time.monotonic() + 10
        while not client.get(API).json()["runs"] and time.monotonic() < deadline:
            time.sleep(0.05)
        view = client.get(API).json()
        assert len(view["runs"]) == 1
        assert view["next_run_at"] > time.time()
        client.delete(API + "/sources/" + source["id"]).raise_for_status()
        assert not client.get(API).json()["sources"]


def test_reused_export_is_actionable_but_missing_source_is_not(tmp_path):
    app = create_app(tmp_path, tmp_path / "state with spaces")
    with TestClient(app) as client:
        login(client)
        store = app.state.store
        batch = store.path("trace-batches/reuse")
        source = store.path("trace-batches/original")
        source.mkdir(parents=True)
        batch.mkdir()
        store.put(
            "job",
            {
                "id": "reuse",
                "name": "trace-training",
                "status": "succeeded",
                "metadata": {"folder": "trace-batches/reuse"},
            },
        )
        common = dict(
            output=str(source / "training"),
            call_count=9,
            fingerprint="same",
            checkpoint_sha256="a" * 64,
            snapshot_sha256="snapshot",
        )
        (batch / "result.json").write_text(json.dumps(dict(common, unchanged=True)))
        training = dict(
            profile="qwen3-4b-dspark",
            target=TARGET,
            target_revision=REVISION,
            checkpoint=str(source / "training" / "checkpoint"),
            device="mps",
            split={"test": ["team-a"]},
            metrics={"optimizer_steps": 6},
        )
        original = source / "result.json"
        original.write_text(json.dumps(dict(common, training=training)))
        run = client.get(API).json()["runs"][0]
        assert run["status"] == "unchanged"
        assert run["sessions"] == {"test": 1}
        assert run["checkpoint"] == training["checkpoint"]
        assert shlex.split(run["serve_command"])[-2:] == ["--batch", str(batch)]
        for key in (
            "serve_command",
            "bundle_command",
            "install_command",
            "evaluate_command",
            "launch_command",
        ):
            parts = shlex.split(run[key])
            assert parts[parts.index("--batch") + 1] == str(batch)
            assert (
                parts[parts.index("--expect-draft") + 1] == common["checkpoint_sha256"]
            )
        assert run["draft_sha256"] == common["checkpoint_sha256"]
        assert "--device mps" in run["evaluate_command"]
        assert "trace launch pi" in run["launch_command"]
        original.write_text(
            json.dumps(dict(common, training={**training, "split": {"test": []}}))
        )
        assert "evaluate_command" not in client.get(API).json()["runs"][0]
        assert str(batch) not in run["recipient_command"]
        assert "--bundle ./team-draft" in run["recipient_command"]
        original.write_text(
            json.dumps(dict(common, training={**training, "target_revision": "other"}))
        )
        assert "bundle_command" not in client.get(API).json()["runs"][0]
        original.unlink()
        unavailable = client.get(API).json()["runs"][0]
        assert unavailable["status"] == "unavailable"
        assert "serve_command" not in unavailable


def test_missing_latest_success_does_not_roll_back_session_history(tmp_path):
    data = tmp_path / "inbox"
    data.mkdir()
    app = create_app(tmp_path, tmp_path / "state", allow_local_execution=True)
    with TestClient(app) as client:
        login(client)
        client.post(
            API + "/sources", json=dict(kind="otel", path=str(data))
        ).raise_for_status()
        client.put(
            API + "/schedule",
            json=dict(recipe="tiny-cpu", enabled=False, interval_minutes=30),
        ).raise_for_status()
        store = app.state.store
        for name in ("first", "newest"):
            folder = "trace-batches/" + name
            store.path(folder).mkdir(parents=True)
            if name == "first":
                (store.path(folder) / "result.json").write_text("{}")
            store.put(
                "job",
                dict(
                    id=name,
                    name="trace-training",
                    status="succeeded",
                    metadata={"folder": folder},
                ),
            )
        result = client.post(API + "/run")
        assert result.status_code == 409
        assert "result.json" in result.text
        assert len(store.list("job")) == 2
        assert len(list(store.path("trace-batches").iterdir())) == 2


def test_disable_after_checkpoint_has_moved(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "model.safetensors").touch()
    with TestClient(
        create_app(tmp_path, tmp_path / "state", allow_local_execution=True)
    ) as client:
        login(client)
        client.post(
            API + "/sources", json={"kind": "pi", "path": str(base)}
        ).raise_for_status()
        cfg = {
            "enabled": True,
            "interval_minutes": 60,
            "recipe": "qwen3-4b-dspark",
            "base_draft": str(base.resolve()),
        }
        client.put(API + "/schedule", json=cfg).raise_for_status()
        base.rename(tmp_path / "moved")
        client.put(API + "/schedule", json={**cfg, "enabled": False}).raise_for_status()
        assert client.get(API).json()["next_run_at"] is None


def test_recipe_catalog_and_existing_schedule_payloads(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "model.safetensors").touch()
    with TestClient(create_app(tmp_path, tmp_path / "state")) as client:
        login(client)
        catalog = client.get(API).json()["recipes"]
        assert {entry["name"] for entry in catalog} == {
            "tiny-cpu",
            "qwen3-4b-dspark",
            "qwen3-4b-dspark-smoke",
            "qwen3-4b-dspark-heads",
            "qwen3-4b-dspark-native",
            "qwen3-4b-dspark-native-8k",
        }
        for entry in catalog:
            body = {"recipe": entry["name"], "enabled": False, "interval_minutes": 7}
            with_base = {**body, "base_draft": "base"}
            valid, invalid = (
                (with_base, body) if entry["requires_base_draft"] else (body, with_base)
            )
            assert client.put(API + "/schedule", json=invalid).status_code == 400
            stored = client.put(API + "/schedule", json=valid)
            stored.raise_for_status()
            assert stored.json()["recipe"] == body["recipe"]
            if entry["requires_base_draft"]:
                assert stored.json()["base_draft"] == str(base)
            assert client.get(API).json()["schedule"] == stored.json()
        assert (
            client.put(API + "/schedule", json={"recipe": "unknown"}).status_code == 422
        )


def test_workspace_trains_and_reuses_through_the_application_module(
    tmp_path, monkeypatch
):
    """Exercise the actual child process; a valid job record alone is insufficient."""
    import sys

    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    project = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("DRAFTFIT_TRAINER_PYTHON", sys.executable)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    app = create_app(project, tmp_path / "private state", allow_local_execution=True)
    source = "examples/data/agent_traces/three-sessions.jsonl"

    def run(client):
        job = client.post(API + "/run")
        job.raise_for_status()
        ident = job.json()["id"]
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            runs = client.get(API).json()["runs"]
            row = next(item for item in runs if item["id"] == ident)
            if row["status"] not in ("queued", "running", "cancelling"):
                return row
            time.sleep(0.1)
        pytest.fail("The trace batch worker did not finish")

    with TestClient(app) as client:
        login(client)
        client.post(
            API + "/sources", json={"kind": "transcript", "path": source}
        ).raise_for_status()
        client.put(API + "/schedule", json={"recipe": "tiny-cpu"}).raise_for_status()
        first = run(client)
        assert first["status"] == "succeeded", first
        assert first["metrics"]["optimizer_steps"] > 0
        assert first["sessions"] == {"train": 1, "eval": 1, "test": 1}
        assert (Path(first["checkpoint"]) / "model.safetensors").is_file()
        reused = run(client)
        assert reused["status"] == "unchanged"
        assert reused["checkpoint"] == first["checkpoint"]
        assert reused["metrics"] == first["metrics"]
        options = {
            "trainable": "heads",
            "accumulation_steps": 3,
            "learning_rate": 0.0002,
        }
        client.put(
            API + "/schedule", json={"recipe": "tiny-cpu", "options": options}
        ).raise_for_status()
        changed = run(client)
        assert changed["status"] == "succeeded", changed
        assert changed["checkpoint"] != first["checkpoint"]
        record = json.loads(
            (Path(changed["output"]).parent / "result.json").read_text()
        )
        assert {k: record["training"][k] for k in options} == options


def test_custom_source_and_batch_settings_survive_restart(tmp_path):
    source = tmp_path / "source.jsonl"
    source.touch()
    mapping = {"messages": "request.messages", "response": "result"}
    state = tmp_path / "private"
    config = {
        "recipe": "qwen3-4b-dspark-native",
        "base_draft": "base",
        "options": {
            "accumulation_steps": 2,
            "learning_rate": 0.00005,
            "max_length": 2048,
        },
    }
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "model.safetensors").touch()
    with TestClient(create_app(tmp_path, state)) as client:
        login(client)
        item = dict(kind="calls", path=str(source), field_map=mapping)
        for invalid in [
            dict(item, kind="otel"),
            dict(item, field_map={"source": "bad"}),
            dict(item, field_map='{"session_id":"a", "session_id":"b"}'),
            dict(item, field_map="null"),
        ]:
            assert client.post(API + "/sources", json=invalid).status_code == 400
        client.post(
            API + "/sources", json=dict(item, field_map=json.dumps(mapping))
        ).raise_for_status()
        client.post(API + "/sources", json=item).raise_for_status()
        assert (
            client.post(API + "/sources", json=dict(item, field_map={})).status_code
            == 400
        )
        client.put(API + "/schedule", json=config).raise_for_status()
        for bad in (
            {"max_length": 4097},
            {"max_steps": True},
            {"accumulation_steps": 0},
            {"device": "cpu"},
        ):
            assert (
                client.put(
                    API + "/schedule", json=dict(config, options=bad)
                ).status_code
                == 400
            )
    with TestClient(create_app(tmp_path, state)) as client:
        login(client)
        snapshot = client.get(API).json()
        assert snapshot["sources"][0]["field_map"] == mapping
        assert snapshot["schedule"]["options"] == config["options"]
        client.put(
            API + "/schedule", json={k: v for k, v in config.items() if k != "options"}
        ).raise_for_status()
        assert not client.get(API).json()["schedule"].get("options")
