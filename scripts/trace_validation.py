"""Build review tables from static import inventories and coverage.py counts."""

from scripts.trace_dependencies import ROOT
from scripts.trace_structure import measure as structure

SCOPES = {"agent_traces": "agent_traces", "expanded": "Including shared modules"}


def dependency_table(before, after):
    rows = [
        "### Python AST dependencies",
        "",
        "| Scope | Revision | Modules | Lines | Edges | Max outgoing | Cycle | Torch importers |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for scope, label in SCOPES.items():
        for version, data in (("Before", before), ("After", after)):
            stats = data[scope]
            if not stats["modules"]:
                rows.append(f"| {label} | {version} | Absent | — | — | — | — | — |")
                continue
            cyclic = "Yes" if stats["cyclic"] else "No"
            torch = (
                len(data["adapter_torch_importers"]) if scope == "agent_traces" else "—"
            )
            rows.append(
                f"| {label} | {version} | {stats['modules']} | {stats['lines']} | "
                f"{stats['edges']} | {stats['max_fanout']} | {cyclic} | {torch} |"
            )
    rows += [
        "",
        "Each edge is a distinct directed module pair within its scope. "
        "Torch importers count adapter modules importing PyTorch directly. Absent means no such modules in that revision.",
    ]
    return "\n".join(rows)


def structure_table(before, after):
    rows = [
        "### Adapter function structure",
        "",
        "| Revision | Functions | Longest (lines) | Over 80 lines | Most decisions | Over 15 decisions |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for version, files in (("Before", before), ("After", after)):
        stats = structure(
            (path.as_posix(), source)
            for path, source in files.items()
            if path.is_relative_to(ROOT)
        )
        if not stats["modules"]:
            rows.append(f"| {version} | Absent | — | — | — | — |")
            continue
        length = max(stats["largest_lines"].values(), default=0)
        decisions = max(stats["largest_decisions"].values(), default=0)
        rows.append(
            f"| {version} | {stats['functions']} | {length} | {stats['lines_over_80']} | "
            f"{decisions} | {stats['decisions_over_15']} |"
        )
    rows += ["", "These are local review flags, not pass/fail thresholds."]
    return "\n".join(rows)


def coverage_table(files, inventory):
    missing = set(inventory).difference(files)
    if missing:
        raise ValueError(f"Missing files from coverage: {sorted(missing)}")
    rows = [
        "### Test coverage",
        "",
        "| Scope | Files | Lines | Branches | Combined | All > 80% |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    passed = True
    for scope, label in SCOPES.items():
        names = [
            p for p in inventory if scope == "expanded" or p.startswith(ROOT + "/")
        ]
        totals = [0, 0, 0, 0]
        for name in names:
            summary = files[name]["summary"]
            counts = [
                summary[k]
                for k in (
                    "covered_lines",
                    "num_statements",
                    "covered_branches",
                    "num_branches",
                )
            ]
            if (
                not all(type(value) is int and value >= 0 for value in counts)
                or counts[0] > counts[1]
                or counts[2] > counts[3]
            ):
                raise ValueError(f"Invalid coverage counts for {name}")
            totals = [a + b for a, b in zip(totals, counts)]
        lines, statements, hits, branches = totals
        if not statements or not branches:
            raise ValueError(f"Missing line or branch data for {label}")
        metrics = [
            (lines, statements),
            (hits, branches),
            (lines + hits, statements + branches),
        ]
        ok = all(5 * covered > 4 * total for covered, total in metrics)
        passed &= ok
        cells = " | ".join(f"{n}/{d} ({n/d:.2%})" for n, d in metrics)
        rows.append(
            f"| {label} | {len(names)} | {cells} | {'Pass' if ok else 'Fail'} |"
        )
    rows.extend(
        [
            "",
            "Measured on the candidate, including child processes and web tests. "
            "Weighted by measured counts, not file averages. This is not repository-wide coverage.",
        ]
    )
    return "\n".join(rows), passed
