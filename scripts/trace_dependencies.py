"""Inspect the trace adapter and the full set of execution owners across revisions."""

import ast
import json
import subprocess
import sys
from collections import Counter
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

ROOT = "draftfit/agent_traces"
ADAPTER = "draftfit.agent_traces"
# Include the same existing shared files on both sides. This exposes relocation
# costs that counting only the shrinking adapter package would hide.
OWNERS = (
    "draftfit/application/trace_*.py",
    "draftfit/data/qwen3_4b.py",
    "draftfit/training/dspark_replay.py",
    "draftfit/training/dspark_updates.py",
    "draftfit/export/dspark_bundle.py",
    "draftfit/inference/dspark.py",
    "draftfit/inference/speculative.py",
    "draftfit/algorithms/dspark/providers.py",
    "draftfit/artifacts.py",
    "draftfit/assets/__init__.py",
    "draftfit/cli.py",
    "draftfit/export/to_hf.py",
    "draftfit/modeling/draft/dflash.py",
    "draftfit/web/trace_training.py",
)


def commit(revision, root=Path(".")):
    """Resolve to a commit, never pass a user-supplied option to ls-tree/show."""
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        cwd=root,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("Missing comparison revision. Fetch the base commit first.")
    return result.stdout.strip()


def sources(revision, root=Path(".")):
    if revision is None:
        for pattern in (ROOT + "/**/*.py", *OWNERS):
            for path in sorted(root.glob(pattern)):
                yield path.relative_to(root), path.read_text()
        return
    revision = commit(revision, root)
    names = subprocess.check_output(
        ["git", "ls-tree", "--name-only", "-r", revision, "draftfit"],
        text=True,
        cwd=root,
    )
    for name in names.splitlines():
        path = Path(name)
        if path.suffix != ".py" or not (
            path.is_relative_to(ROOT) or any(path.match(p) for p in OWNERS)
        ):
            continue
        yield path, subprocess.check_output(
            ["git", "show", f"{revision}:{name}"], text=True, cwd=root
        )


def imports(source, package=ADAPTER):
    """Include function-local, type-only and relative Python imports."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        if isinstance(node, ast.ImportFrom):
            parent = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                yield f"{parent}.{item.name}"


def dependency_graph(files):
    """One edge per ordered pair, excluding dependencies outside this inventory."""
    modules = {
        p.with_suffix("").as_posix().replace("/", ".").removesuffix(".__init__"): s
        for p, s in files.items()
    }
    packages = {
        p.parent.as_posix().replace("/", ".") for p in files if p.name == "__init__.py"
    }
    graph = {module: set() for module in modules}
    for module, source in modules.items():
        package = module if module in packages else module.rpartition(".")[0]
        for path in imports(source, package):
            while path and path not in graph:
                path = path.rpartition(".")[0]
            if path and path != module:
                graph[module].add(path)
    return graph


def summarize(files):
    graph = dependency_graph(files)
    try:
        TopologicalSorter(graph).prepare()
        cyclic = False
    except CycleError:
        cyclic = True
    fanout = Counter({k: len(v) for k, v in graph.items()})
    return {
        "modules": len(graph),
        "lines": sum(len(s.splitlines()) for s in files.values()),
        "edges": sum(fanout.values()),
        "max_fanout": max(fanout.values(), default=0),
        "most_dependencies": dict(fanout.most_common(3)),
        "cyclic": cyclic,
    }


def measure(files):
    adapters = {p: s for p, s in files.items() if p.is_relative_to(ROOT)}
    return {
        "agent_traces": summarize(adapters),
        "expanded": summarize(files),
        "adapter_torch_importers": sorted(
            p.name
            for p, text in adapters.items()
            if any(name.split(".")[0] == "torch" for name in imports(text))
        ),
    }


def report(revision=None):
    return measure(dict(sources(revision)))


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1] if len(sys.argv) > 1 else None), indent=2))
