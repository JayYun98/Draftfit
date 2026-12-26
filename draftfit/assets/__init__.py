"""Packaged recipes; root configs/examples remain the source of truth."""

from importlib.resources import files
from pathlib import Path

DOCUMENTS = (
    "LICENSE",
    "THIRDPARTY_NOTICES.md",
    "licenses/torchspec-LICENSE",
    "licenses/angelspec-LICENSE",
    "licenses/z-lab-dflash-LICENSE",
    "docs/PUBLIC_WORKFLOW.md",
    "docs/PUBLIC_RELEASE.md",
    "docs/PUBLIC_SUPPORT.md",
    "docs/EAGLE4.md",
    "docs/SOURCE_ATTRIBUTION.md",
    "docs/RUNTIME_PROFILES.md",
    "docs/NATIVE_LING_REPLAY.md",
    "docs/MODEL_VALIDATION.md",
    "docs/PERSONAL_INFERENCE.md",
    "docs/TARGET_EXTENSION.md",
    "docs/PERFORMANCE_GATE.md",
    "docs/RELEASE_GATES.md",
    "docs/CODE_OWNERSHIP.md",
    "docs/ENVIRONMENT.md",
    "docs/OWNED_GPU_ENVIRONMENT.md",
    "docs/CALIBRATION.md",
    "docs/TRAINING_SEARCH.md",
    "docs/WEB_WORKSPACE.md",
    "examples/data/agent_traces/message-trace.json",
    "examples/data/agent_traces/three-sessions.jsonl",
    "docs/AGENT_TRACE_QUICKSTART.md",
    "docs/reports/agent-trace-local-serving.md",
    "docs/reports/agent-trace-connections.md",
    "docs/reports/agent-trace-langfuse.md",
    "docs/reports/agent-trace-live-evaluation.md",
    "docs/reports/agent-trace-live-qwen.jsonl",
    "docs/reports/agent-trace-live-tiny.jsonl",
    "docs/AGENT_TRACE_SOURCES.md",
    "docs/AGENT_TRACE_REPLAY_EXPORT.md",
    "docs/AGENT_TRACE_COLLECTOR.md",
    "docs/AGENT_TRACE_GATEWAY.md",
    "docs/benchmarks/agent-trace-evaluation.md",
    "docs/recipes/agent-trace-workspace-service.md",
    "docs/specs/agent-trace-training.md",
    "docs/specs/training-feature-integration.md",
    "docs/specs/quantized-capture.md",
    "docs/specs/research-methods.md",
    "docs/specs/async-joint-capture.md",
    "docs/specs/eagle4-minicpm.md",
    "docs/specs/d3d-corrected-kl.md",
    "docs/specs/dforktree-scoring.md",
    "docs/specs/mfd-prefix-tree.md",
    "docs/specs/paper-intake.md",
    "docs/specs/real-loss.md",
    "docs/research/README.md",
    "docs/research/d3d-corrected-kl.md",
    "docs/research/dforktree-scoring.md",
    "docs/research/paper-intake.md",
    "docs/research/real-loss.md",
    "docs/research/experimental-platform.md",
    "docs/research/latest-speculative-methods.md",
    "docs/research/eagle4-minicpm.md",
    "docs/research/results/paper-studies-20261212.md",
    "docs/research/results/paper-studies-20261212.json",
    "docs/research/results/causal-losses-20261212.md",
    "docs/research/results/causal-losses-20261212.csv",
    "docs/research/results/causal-losses-20261212-rows.json",
    "docs/research/results/eagle4-minicpm-20261029.json",
    "docs/research/results/eagle4-minicpm-diagnosis-20261029.json",
    "docs/research/results/eagle4-minicpm-extension-20261029.json",
    "docs/research/results/eagle4-minicpm-gpu-followup-20261030.json",
    "docs/research/results/latest-methods-effects-20261028.json",
    "docs/research/results/d3d-corrected-kl-20261111.json",
    "docs/research/results/dforktree-scoring-20261112.json",
    "docs/research/results/mfd-prefix-tree-20261114.json",
    "docs/research/results/paper-components-small100-20261113.json",
    "docs/research/results/paper-components-small100-20261113.md",
    "docs/research/results/paper-intake-20261111.json",
    "examples/configs/research/README.md",
)


def asset_root():
    """Return the resource root for bundled or checkout recipes and guides."""
    bundled = files(__package__).joinpath("_data")
    if bundled.is_dir():
        return bundled
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file() and (checkout / "configs").is_dir():
        return checkout
    raise FileNotFoundError(
        "Recipe assets are missing; reinstall a complete draftfit wheel."
    )


def _walk(node, prefix):
    for child in sorted(node.iterdir(), key=lambda item: item.name):
        name = f"{prefix}/{child.name}"
        if child.is_dir():
            yield from _walk(child, name)
        elif child.name.endswith((".json", ".yaml", ".yml")):
            yield name, child


def list_assets():
    """Return bundled relative names, preserving paths referenced by recipes."""
    root = asset_root()
    return [
        name
        for directory in ("configs", "examples/configs")
        for name, _ in _walk(root.joinpath(directory), directory)
    ] + list(DOCUMENTS)


def export_assets(destination):
    """Export into a new directory; never overwrite a user's customized recipe."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    root = asset_root()
    for name in list_assets():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(root.joinpath(name).read_bytes())
    return destination
