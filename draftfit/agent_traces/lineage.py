"""Assign Pi fork families together while retaining native IDs in the replay ledger."""

import hashlib
import json
import re


def scope_call(call, contributor):
    """Qualify session and fork keys together, before deduplication or splitting."""
    if contributor is None:
        if any(
            str(call.get(k, "")).startswith("df-member:")
            for k in ("session_id", "parent_session_id")
        ):
            raise ValueError("Reserved contributor session ID.")
        return call
    if not isinstance(contributor, str) or not re.fullmatch(
        r"[a-zA-Z0-9_.-]{1,64}", contributor
    ):
        raise ValueError(
            "Use a contributor ID with 1–64 letters, digits, dots, dashes or underscores."
        )
    scoped = dict(call)
    for key in (
        "session_id",
        "parent_session_id",
        "session_file_ref",
        "parent_session_ref",
    ):
        if key in call:
            scoped[key] = f"df-member:{contributor}:{call[key]}"
    scoped["provenance"] = {**call["provenance"], "contributor": contributor}
    return scoped


def resolve_pi_file(files, ref):
    candidates = files.get(ref, set())
    if len(candidates) != 1:
        raise ValueError("cannot resolve Pi parent session in selected files")
    return next(iter(candidates))


def _parents(calls):
    active, parents, files, refs = set(), {}, {}, {}
    for call in calls:
        session = call["session_id"]
        active.add(session)
        if ref := call.get("session_file_ref"):
            files.setdefault(ref, set()).add(session)
        if ref := call.get("parent_session_ref"):
            refs.setdefault(session, set()).add(ref)
        if parent := call.get("parent_session_id"):
            if parents.setdefault(session, parent) != parent:
                raise ValueError("conflicting session parents")

    for session, references in refs.items():
        for ref in references:
            parent = resolve_pi_file(files, ref)
            if parents.setdefault(session, parent) != parent:
                raise ValueError("conflicting session parents")

    return active, parents


def _root_index(parents):
    roots = {}
    for session in parents:
        path = set()
        node = session
        while node in parents and node not in roots:
            if node in path:
                raise ValueError("cyclic session lineage")
            path.add(node)
            node = parents[node]
        roots.update(dict.fromkeys(path, roots.get(node, node)))

    def root_of(session):
        root = roots.get(session, session)
        while root in roots and roots[root] != root:
            root = roots[root]
        roots[session] = root
        return root

    return roots, root_of


def _connect_copies(calls, roots, root_of):
    entries = {}
    for call in calls:
        if call.get("source") != "pi":
            continue
        copied = [call[k] for k in ("call_id", "messages", "response")]
        copied.append(call.get("provenance", {}).get("contributor"))
        key = hashlib.sha256(json.dumps(copied, sort_keys=True).encode()).digest()
        session = call["session_id"]
        left = root_of(entries.setdefault(key, session))
        right = root_of(session)
        if left != right:
            roots[max(left, right)] = min(left, right)


def split_call_sessions(calls, previous, session_split, *, eligible_sessions=None):
    """Partition a reiterable call snapshot with the trainer's stable split policy."""
    active, parents = _parents(calls)
    roots, root_of = _root_index(parents)
    # A missing intermediate header can hide a link even when both ends of
    # the fork are selected. Match copied entries without retaining their text.
    if set(parents.values()) - active:
        _connect_copies(calls, roots, root_of)
    prior = {
        role: {root_of(s) for s in sessions}
        for role, sessions in (previous or {}).items()
    }
    eligible = active if eligible_sessions is None else active & eligible_sessions
    _, root_history = session_split({root_of(s) for s in eligible}, prior)
    active_split, history = {}, {}
    members = active | set(parents.values())
    for role, assigned in root_history.items():
        group = set(assigned)
        selected = {s for s in members if root_of(s) in group}
        active_split[role] = sorted(selected & eligible)
        history[role] = sorted(
            selected | set(assigned) | set((previous or {}).get(role, []))
        )
    return active_split, history
