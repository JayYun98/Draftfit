"""Persistent local batch schedules sharing the workspace's job lock and runner."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from draftfit.agent_traces.formats import SourceKind, validate_field_map
from draftfit.agent_traces.receipts import original
from draftfit.application.trace_recipes import (
    RecipeName,
    recipe_catalog,
    resolve_recipe,
)
from draftfit.artifacts import save, unique_object
from draftfit.data.qwen3_4b import REVISION, TARGET

ACTIVE = ("queued", "running", "cancelling")


def _run_result(batch):
    """Describe the original export even when a scheduled batch skipped training."""
    receipt = json.loads((batch / "result.json").read_text())
    output = Path(receipt["output"]).resolve()
    if output.parent.parent != batch.parent or output.name != "training":
        raise ValueError("This export is outside the trace workspace.")
    source = original(batch)
    training = source["training"]
    result = {
        "status": "unchanged" if receipt.get("unchanged") else "succeeded",
        "call_count": receipt["call_count"],
        "output": str(output),
        "metrics": training.get("metrics", {}),
        "checkpoint": training.get("checkpoint"),
        "sessions": {k: len(v) for k, v in training.get("split", {}).items()},
    }
    result.update(_delivery_commands(batch, training, source.get("checkpoint_sha256")))
    return result


def _delivery_commands(batch, training, digest):
    """Commands pin the displayed export; executing them verifies the actual files."""
    device = training.get("device")
    if (
        device not in {"mps", "cuda"}
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or training.get("profile") != "qwen3-4b-dspark"
        or training.get("target") != TARGET
        or training.get("target_revision") != REVISION
    ):
        return {}
    pin = ["--expect-draft", digest]
    source = [*pin, "--batch", str(batch)]
    dest = ["--output", "./my-draft"]
    local = ["--device", device]
    commands = {
        "draft_sha256": digest,
        "launch_command": shlex.join(
            ["draftfit", "trace", "launch", "pi", *local, *source]
        ),
        "install_command": shlex.join(["draftfit", "trace", "install", *source, *dest]),
        "serve_command": shlex.join(["draftfit", "trace", "serve", *local, *source]),
        "bundle_command": shlex.join(
            ["draftfit", "trace", "bundle", *source, "--output", "./team-draft"]
        ),
        "recipient_command": shlex.join(
            [
                "draftfit",
                "trace",
                "install",
                "--bundle",
                "./team-draft",
                *pin,
                *local,
                *dest,
            ]
        ),
    }
    if training.get("split", {}).get("test"):
        commands["evaluate_command"] = shlex.join(
            [
                "draftfit",
                "trace",
                "evaluate",
                *local,
                *source,
                "--output",
                f"./evaluation-{digest[:12]}.jsonl",
            ]
        )
    return commands


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: SourceKind
    field_map: dict[str, str] | str | None = None
    path: str | None = Field(default=None, min_length=1)
    managed: bool = False
    contributor: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    project_cwd: str | None = None
    recent_sessions: int = Field(default=4, ge=2, le=100)


class Schedule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    interval_minutes: int = Field(default=1440, ge=1, le=525600)
    recipe: RecipeName
    base_draft: str | None = None
    options: dict = Field(default_factory=dict)


class TraceTraining:
    def __init__(self, store, jobs, engine, lock, allowed):
        self.store, self.jobs, self.engine = store, jobs, engine
        self.lock, self.allowed = lock, allowed
        self.stop = threading.Event()
        self.thread = None
        self.router = APIRouter(prefix="/api/trace-training")
        for route, method, endpoint in [
            ("", "GET", self.state),
            ("/sources", "POST", self.add),
            ("/sources/{ident}", "DELETE", self.remove),
            ("/schedule", "PUT", self.configure),
            ("/run", "POST", self.run_now),
        ]:
            self.router.add_api_route(route, endpoint, methods=[method])

    def schedule(self):
        saved = self.store.list("trace_schedule")
        return (
            saved[0]
            if saved
            else {
                "id": "trace_schedule",
                "enabled": False,
                "interval_minutes": 1440,
                "recipe": "",
                "next_run_at": None,
            }
        )

    def state(self):
        with self.lock:
            schedule = self.schedule()
            runs = []
            for job in self.store.list("job"):
                if job["name"] != "trace-training":
                    continue
                run = {
                    k: job.get(k)
                    for k in ("id", "status", "started_at", "finished_at", "error")
                }
                result = self.store.path(job["metadata"]["folder"]) / "result.json"
                if job["status"] == "succeeded":
                    try:
                        run.update(_run_result(result.parent))
                    except (KeyError, TypeError, ValueError, OSError):
                        run.update(
                            status="unavailable",
                            error="Cannot read the original export record. Restore the batch folder or retrain.",
                        )
                if run["status"] == "failed" and not run["error"]:
                    run["error"] = "Training failed. Open the job log for details."
                runs.append(run)
            return {
                "schedule": schedule,
                "recipes": recipe_catalog(),
                "next_run_at": schedule["next_run_at"],
                "sources": self.store.list("trace_source"),
                "runs": runs,
            }

    def _claim_inbox(self, kind, contributor, path):
        """Removing a registration never transfers its spool or sync cursor."""
        ident = "trace-owner-" + kind
        for record in self.store.list("trace_owner"):
            if record["id"] == ident:
                owner = record["contributor"]
                break
        else:
            # Migrate a live registration, or treat an unclaimed legacy
            # directory with retained payloads as the original local pool.
            owner = None if path.is_dir() and any(path.iterdir()) else contributor
            for source in self.store.list("trace_source"):
                if source.get("managed") and source["kind"] == kind:
                    owner = source.get("contributor")
                    break
            self.store.put("trace_owner", {"id": ident, "contributor": owner})
        if contributor != owner:
            raise ValueError(
                "This managed inbox belongs to a different contributor. "
                "Use its original registration or a new workspace."
            )

    def add(self, body: Source):
        field_map = body.field_map
        if field_map is not None:
            if body.kind != "calls":
                raise ValueError("Field mapping requires the calls source.")
            # Preserve pasted JSON until duplicate destination keys can be rejected.
            if isinstance(field_map, str):
                field_map = json.loads(field_map, object_pairs_hook=unique_object)
            validate_field_map(field_map)
        if body.project_cwd is not None:
            if body.kind != "codex" or body.path or body.managed:
                raise ValueError(
                    "A project watch uses the native Codex sessions directory."
                )
            project = (
                self.engine.project / Path(body.project_cwd).expanduser()
            ).resolve(strict=True)
            codex_home = Path(
                os.environ.get("CODEX_HOME", Path.home() / ".codex")
            ).expanduser()
            path = (codex_home / "sessions").resolve(strict=True)
            if not project.is_dir() or not path.is_dir():
                raise ValueError(
                    "The project and Codex session directories must exist."
                )
        elif body.managed:
            if body.kind not in {"otel", "langfuse"} or body.path is not None:
                raise ValueError(
                    "Managed connections support OpenTelemetry and Langfuse only."
                )
            path = self.store.path("trace-inbox/" + body.kind)
            path.mkdir(parents=True, mode=0o700, exist_ok=True)
        else:
            if not body.path:
                raise ValueError("Choose a local trace path.")
            path = (self.engine.project / Path(body.path).expanduser()).resolve()
            if not (path.is_dir() or path.is_file()):
                raise ValueError("Choose an existing local file or directory.")
            if self.store.root.is_relative_to(path) or path.is_relative_to(
                self.store.root
            ):
                raise ValueError(
                    "Choose a source separate from the workspace state directory."
                )
        with self.lock:
            if body.managed:
                self._claim_inbox(body.kind, body.contributor, path)
            for source in self.store.list("trace_source"):
                if (
                    source["kind"],
                    source["path"],
                    source.get("project_cwd"),
                    source.get("recent_sessions"),
                ) == (
                    body.kind,
                    str(path),
                    str(project) if body.project_cwd is not None else None,
                    body.recent_sessions if body.project_cwd is not None else None,
                ):
                    if source.get("contributor") != body.contributor:
                        raise ValueError(
                            "This source already belongs to a different contributor."
                        )
                    if source.get("field_map", {}) != (field_map or {}):
                        raise ValueError(
                            "Remove this source before replacing its field map."
                        )
                    return source
            return self.store.put(
                "trace_source",
                {
                    "id": uuid.uuid4().hex,
                    "kind": body.kind,
                    **({"field_map": field_map} if field_map else {}),
                    "managed": body.managed,
                    **({"contributor": body.contributor} if body.contributor else {}),
                    "path": str(path),
                    **(
                        {
                            "project_cwd": str(project),
                            "recent_sessions": body.recent_sessions,
                        }
                        if body.project_cwd is not None
                        else {}
                    ),
                },
            )

    def remove(self, ident: str):
        with self.lock:
            source = self.store.get("trace_source", ident)
            if source.get("managed"):
                self._claim_inbox(
                    source["kind"], source.get("contributor"), Path(source["path"])
                )
            self.store.delete("trace_source", ident)
            if not self.store.list("trace_source"):
                config = self.schedule()
                config.update(enabled=False, next_run_at=None)
                self.store.put("trace_schedule", config)
        return {"removed": ident}

    def configure(self, body: Schedule):
        with self.lock:
            data = body.model_dump(mode="json")
            if not body.options:
                data.pop("options")
            current = self.schedule()
            if (
                not body.enabled
                and current.get("options", {}) == body.options
                and all(current.get(k) == v for k, v in data.items() if k != "enabled")
            ):
                return self.store.put(
                    "trace_schedule", {**current, "enabled": False, "next_run_at": None}
                )
            recipe = resolve_recipe(body.recipe, body.base_draft, body.options)
            if recipe.training_settings and "base_draft" in recipe.training_settings:
                base = (
                    self.engine.project
                    / Path(recipe.training_settings["base_draft"]).expanduser()
                ).resolve()
                if not (base / "config.json").is_file() or not any(
                    base.glob("*.safetensors")
                ):
                    raise ValueError(
                        "The base draft must contain config.json and safetensors weights."
                    )
                data["base_draft"] = str(base)
            if body.enabled:
                self.check_ready(body.recipe)
            return self.store.put(
                "trace_schedule",
                {
                    "id": "trace_schedule",
                    **data,
                    "next_run_at": (
                        time.time() + body.interval_minutes * 60
                        if body.enabled
                        else None
                    ),
                },
            )

    def check_ready(self, recipe):
        if not self.allowed:
            raise HTTPException(
                409, "Start the workspace with --allow-local-execution to train."
            )
        if not self.store.list("trace_source") or not recipe.strip():
            raise ValueError("Register a source and save a training recipe first.")

    def launch(self, config):
        self.check_ready(config["recipe"])
        jobs = self.store.list("job")
        if any(job["status"] in ACTIVE for job in jobs):
            raise HTTPException(409, "A workspace job is active.")
        previous = next(
            (
                self.store.path(j["metadata"]["folder"]) / "result.json"
                for j in jobs
                if j["name"] == "trace-training" and j["status"] == "succeeded"
            ),
            None,
        )
        if previous is not None and not previous.is_file():
            raise HTTPException(
                409,
                "Restore result.json from the latest successful trace batch before training.",
            )
        relative = "trace-batches/" + uuid.uuid4().hex
        folder = self.store.path(relative)
        folder.mkdir(parents=True, mode=0o700)
        manifest = folder / "manifest.json"
        save(
            manifest,
            {
                "sources": self.store.list("trace_source"),
                "recipe": config["recipe"],
                "previous": str(previous) if previous else None,
                "base_draft": config.get("base_draft"),
                "options": config.get("options", {}),
            },
        )
        return self.jobs.start(
            "trace-training",
            [
                [
                    self.engine.python,
                    "-m",
                    "draftfit.application.trace_batch",
                    str(manifest),
                ]
            ],
            self.engine.project,
            metadata={"folder": relative},
            timeout=86400,
        )

    def run_now(self):
        with self.lock:
            return self.launch(self.schedule())

    def tick(self):
        with self.lock:
            config = self.schedule()
            if (
                not self.allowed
                or not config["enabled"]
                or config["next_run_at"] > time.time()
            ):
                return
            if any(job["status"] in ACTIVE for job in self.store.list("job")):
                return
            config["next_run_at"] = time.time() + config["interval_minutes"] * 60
            self.store.put("trace_schedule", config)
            self.launch(config)

    def start(self):
        def loop():
            while not self.stop.wait(1):
                try:
                    self.tick()
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Trace schedule could not start"
                    )

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
