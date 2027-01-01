"""Request-local retrieval, phrase tries and constrained proposals."""

from itertools import product

from .core import Example, require


def matches(source, history, minimum=1):
    """Yield end offsets with a nonempty continuation at the longest usable suffix."""
    require(minimum > 0)
    for length in range(min(len(source) - 1, len(history)), minimum - 1, -1):
        ends = [
            i
            for i in range(length, len(source))
            if source[i - length : i] == history[-length:]
        ]
        if ends:
            return length, ends
    return 0, []


def pan(source, output, width):
    require(width >= 0)
    _, ends = matches(source, output)
    if not ends:
        return []
    i = min(ends, key=lambda e: abs(e - len(output)))
    return source[i : i + width]


def copyro(committed, block, mask, minimum):
    require(committed and block >= 1)
    length, ends = matches(committed, committed, minimum)
    hint = committed[ends[-1] : ends[-1] + block - 1] if ends else []
    return [length, [committed[-1]] + hint + [mask] * (block - 1 - len(hint))]


def tess(fragments, output, width):
    require(width >= 0)
    best, proposal = 0, []
    for source in fragments:
        length, ends = matches(source, output)
        if length > best:
            best = length
            proposal = source[ends[0] : ends[0] + width]
    return proposal


def phrase_tree(phrases, limit):
    """Insert decoded phrases in head rank order. Share target-token prefixes."""
    require(limit >= 0)
    ids = {}
    nodes = []
    for seq in phrases:
        parent = -1
        for token in seq:
            key = (parent, token)
            if key not in ids:
                if len(ids) == limit:
                    return nodes
                ids[key] = len(nodes)
                nodes.append([parent, token])
            parent = ids[key]
    return nodes


def factorspec(domains, factors, prefix):
    """Exact small-domain oracle; each factor is a scope and allowed tuples."""
    require(len(prefix) <= len(domains))
    feasible = []
    for row in product(*domains):
        if list(row[: len(prefix)]) != list(prefix):
            continue
        if all([row[i] for i in scope] in allowed for scope, allowed in factors):
            feasible.append(row)
    require(feasible, "no feasible completion")
    forced = []
    for column in list(zip(*feasible))[len(prefix) :]:
        if len(set(column)) != 1:
            break
        forced.append(column[0])
    return forced


def grammar_draft(valid_rows, model, width):
    """Finite tokenized language with explicit EOS; no mutation of matcher state."""
    require(valid_rows and 0 <= width <= min(map(len, valid_rows)))
    result = []
    active = True
    for i in range(width):
        allowed = {row[i] for row in valid_rows}
        proposed = model[i] if active and i < len(model) else None
        if len(allowed) == 1:
            token = next(iter(allowed))
            active &= token == proposed
            flag = "grammar"
        elif proposed in allowed:
            token = proposed
            flag = "model"
        else:
            break
        result.append([token, flag])
        valid_rows = [row for row in valid_rows if row[i] == token]
    return result


STUDIES = {
    "2612.01605v1": Example(
        pan,
        (
            [1, 2, 4, 1, 2, 7],
            [0, 0, 0, 1, 2],
            1,
        ),
        "Source-only nearest-offset n-gram proposal",
    ),
    "2611.27217v1": Example(
        copyro,
        (
            [1, 2, 9, 1, 2],
            5,
            -1,
            2,
        ),
        "Longest suffix copy hints with mask padding",
    ),
    "2612.14213v1": Example(
        tess,
        (
            [[1, 3], [2, 1, 4], [9]],
            [2, 1],
            3,
        ),
        "Static-fragment-only template continuation",
    ),
    "2611.12464v1": Example(
        phrase_tree,
        (
            [[1, 2], [1, 3], [4, 5]],
            4,
        ),
        "Ranked phrase expansion into a bounded target-token trie",
    ),
    "2611.02297v1": Example(
        factorspec,
        (
            [[1, 2], [3, 4], [5, 6]],
            [([0, 1], [[1, 3], [2, 4]]), ([1, 2], [[3, 5], [4, 6]])],
            [2],
        ),
        "Globally feasible forced prefix over extensional relations",
    ),
    "2611.28349v2": Example(
        grammar_draft,
        (
            [[1, 2, 3], [1, 2, 4]],
            [9, 2, 3],
            3,
        ),
        "Mixed grammar and model slots with suffix invalidation",
    ),
}
