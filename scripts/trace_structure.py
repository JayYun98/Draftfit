"""Report trace function size and decision points."""

import ast
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = "draftfit/agent_traces"


def sources(revision):
    if revision is None:
        for path in sorted(Path(ROOT).glob("*.py")):
            yield path.stem, path.read_text()
        return
    names = subprocess.check_output(
        ["git", "ls-tree", "--name-only", "-r", revision, ROOT], text=True
    )
    for name in names.splitlines():
        if Path(name).suffix == ".py" and str(Path(name).parent) == ROOT:
            yield Path(name).stem, subprocess.check_output(
                ["git", "show", f"{revision}:{name}"], text=True
            )


def decisions(function):
    """Count decision sites, excluding nested functions and short-circuit operands."""
    pending = list(function.body)
    count = 0
    while pending:
        node = pending.pop()
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            continue
        count += isinstance(
            node,
            (
                ast.If,
                ast.IfExp,
                ast.For,
                ast.While,
                ast.ExceptHandler,
                ast.comprehension,
                ast.match_case,
            ),
        )
        pending.extend(ast.iter_child_nodes(node))
    return count


def report(revision):
    return measure(sources(revision))


def measure(modules):
    functions = {}
    sizes = {}
    for module, source in modules:
        sizes[module] = len(source.splitlines())
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions[f"{module}.{node.name}:{node.lineno}"] = {
                    "lines": node.end_lineno - node.lineno + 1,
                    "decisions": decisions(node),
                }
    result = {
        "modules": len(sizes),
        "lines": sum(sizes.values()),
        "functions": len(functions),
    }
    for key, threshold in (("lines", 80), ("decisions", 15)):
        values = Counter({k: v[key] for k, v in functions.items()})
        result[key + "_over_" + str(threshold)] = sum(
            n > threshold for n in values.values()
        )
        result["largest_" + key] = dict(values.most_common(6))
    return result


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1] if len(sys.argv) > 1 else None), indent=2))
