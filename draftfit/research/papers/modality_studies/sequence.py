"""Synthetic transcript, speech, document, diffusion and SID traces."""

from itertools import groupby, permutations
from math import isclose

from .learning import fit, mtp_objective


def unmask_round(state, predict, width):
    """FreeDave static greedy path. predict returns (token, confidence) per site."""
    if width < 1:
        raise ValueError("Positive width required")
    first = predict(state)
    masked = [i for i, token in enumerate(state) if token is None]
    order = sorted(masked, key=lambda i: -first[i][1])[:width]
    drafts = []
    for i in order:
        state = list(state)
        state[i] = first[i][0]
        drafts.append(state)
    merged = 0
    for step, draft in enumerate(drafts):
        previous = drafts[step - 1] if step else None
        if previous is not None:
            scores = predict(previous)
            j = max(
                (k for k in masked if previous[k] is None), key=lambda k: scores[k][1]
            )
            advanced = previous.copy()
            advanced[j] = scores[j][0]
            if advanced != draft:
                break
        merged += 1
    return {"state": drafts[merged - 1] if merged else list(state), "merged": merged}


def freedave():
    def predict(x):
        return [("a", 0.95), ("b", 0.8), ("c" if x[1] else "x", 0.6)]

    return unmask_round([None] * 3, predict, 3)


def speaker_links(local, global_segments):
    """One chunk, absolute times, exact small assignment by enumeration."""
    speakers = sorted({who for _, _, who in local})
    labels = sorted({who for _, _, who in global_segments})
    if len(speakers) > len(labels) or len(labels) > 8:
        raise ValueError(
            "Need at least one global label per local speaker, up to eight"
        )
    overlap = {
        (s, g): sum(
            max(0, min(b, d) - max(a, c))
            for a, b, u in local
            if u == s
            for c, d, v in global_segments
            if v == g
        )
        for s in speakers
        for g in labels
    }
    assignment = max(
        permutations(labels, len(speakers)),
        key=lambda p: sum(overlap[pair] for pair in zip(speakers, p)),
    )
    return dict(zip(speakers, assignment))


def transcript_draft(timed_tokens, start, prefix, budget=8):
    """One target token per timestamped word, nearest-time tie break on repeated suffixes."""
    if not timed_tokens:
        return []
    times, tokens = zip(*timed_tokens)
    for n in range(min(4, len(prefix)), 0, -1):
        hits = [
            i for i in range(n, len(tokens)) if tokens[i - n : i] == tuple(prefix[-n:])
        ]
        if hits:
            j = min(hits, key=lambda i: abs(times[i - n] - start))
            return list(tokens[j : j + budget])
    if prefix:
        return []
    j = min(range(len(times)), key=lambda i: abs(times[i] - start))
    return list(tokens[j : j + budget])


def murmur():
    links = speaker_links([(0, 5, "A"), (5, 8, "B")], [(0, 2, "x"), (2, 8, "y")])
    transcript = [(0, "yes"), (2, "but"), (5, "yes"), (6, "and")]
    return {"linked": links, "unverified": transcript_draft(transcript, 5.1, ["yes"])}


def pool_draft(history, pool, stop, order=4, budget=128):
    """Speculative Listening: longest suffix, then newest source, then latest occurrence."""
    for n in range(min(order, len(history)), 0, -1):
        for seq in [*reversed(pool), history]:
            for j in range(len(seq) - 1, n - 1, -1):
                if seq[j - n : j] == history[-n:]:
                    out = seq[j : j + budget]
                    return out[: out.index(stop) + 1] if stop in out else out
    return []


def listening():
    return {"unverified": pool_draft([1, 2], [[1, 2, 4, 0, 8], [2, 3]], 0)}


def codec_frames(steps, temporal, local, books=16):
    """Temporal callback sees prior frames; local callback sees only current frame and context."""
    frames = []
    for _ in range(steps):
        context, first = temporal(tuple(frames))
        frame = [first]
        for _ in range(1, books):
            frame.append(local(context, tuple(frame)))
        frames.append(tuple(frame))
    return [list(frame) for frame in frames]


def m5():
    def temporal(frames):
        return len(frames), frames[-1][-1] if frames else 1

    return {"frames": codec_frames(2, temporal, lambda h, codes: (h + sum(codes)) % 13)}


def speech_spans(tokens, starts, width):
    """In-place masking; the predecessor and the masked positions predict clean successors."""
    masked = list(tokens)
    labels = []
    for start in starts:
        if (
            width < 1
            or start < 1
            or start + width >= len(tokens)
            or None in masked[start - 1 : start + width]
        ):
            raise ValueError("Each disjoint span needs a real anchor and a successor")
        masked[start : start + width] = [None] * width
        labels.append(list(tokens[start : start + width + 1]))
    return {"input": masked, "labels": labels}


def msmtp():
    data = speech_spans([0, 1, 1, 0, 1, 1, 0], [1, 4], 2)
    labels = [x for block in data["labels"] for x in block]
    offsets = [1, 0, -1] * 2
    return {**data, **fit(offsets, lambda z: mtp_objective(z, labels, decay=1.0))}


def schema_values(fields, blank="_"):
    """Each pass supplies full slot predictions, including any revised prefix."""
    values = {}
    for key, blocks in fields.items():
        value = []
        for i, block in enumerate(blocks[:3]):
            value = [t for t, _ in groupby(block) if t != blank]
            if i and '"' in value:
                break
        values[key] = value
    return values


def fill_blanks():
    return schema_values({"name": ["All", "Al_le", 'Al_len"'], "qty": ["11_", '1"_']})


def ptp_visibility(document_ids, anchor, block, window=2048):
    """PTPv2: same-document frozen prefix and causal anchor/mask rows."""
    if not 0 <= anchor < len(document_ids) or block < 1 or window < 0:
        raise ValueError("Invalid anchor, block or prefix window")
    start = anchor
    while (
        start > max(0, anchor - window)
        and document_ids[start - 1] == document_ids[anchor]
    ):
        start -= 1
    return [list(range(start, anchor + offset + 1)) for offset in range(block)]


def venusocr():
    return {"visible": ptp_visibility([0, 0, 1, 1, 1], 4, 5)}


def settle_box(box, greedy, passes=8):
    """LOCUS with one token per coordinate and fixed four-coordinate grammar."""
    draft = [round(1000 * max(0.0, min(1.0, x))) for x in box]
    if len(draft) != 4:
        raise ValueError("Need four normalized coordinates")
    committed = rounds = 0
    while committed < 4 and rounds < passes:
        predictions = [greedy(draft[:i]) for i in range(committed, 4)]
        first = next(
            (j for j, y in enumerate(predictions) if draft[committed + j] != y), None
        )
        draft[committed:] = predictions
        committed = 4 if first is None else committed + first + 1
        rounds += 1
    fallback = 4 - committed
    for i in range(committed, 4):
        draft[i] = greedy(draft[:i])
    return {"coordinates": draft, "passes": rounds, "fallback": fallback}


def locus():
    return settle_box(
        [0.1, 0.25, 0.3, 0.5], lambda prefix: (prefix[-1] if prefix else 0) + 100
    )


def certify(catalog, candidates, conditional, k, extra):
    """SIDECAR for fixed-length strings; extra bounds single-node expansions."""
    catalog = set(catalog)
    if not 1 <= k <= len(catalog) or not set(candidates) <= catalog or extra < 0:
        raise ValueError("Invalid draft, k or budget")
    length = len(next(iter(catalog)))
    if not length or any(len(x) != length for x in catalog):
        raise ValueError("Equal positive ID lengths required")
    frontier = {"": 1.0}
    scored = {}

    def expand(prefix):
        mass = frontier.pop(prefix)
        symbols = sorted({x[len(prefix)] for x in catalog if x.startswith(prefix)})
        row = {symbols[0]: 1.0} if len(symbols) == 1 else conditional(prefix)
        if (
            set(row) != set(symbols)
            or min(row.values()) < 0
            or not isclose(sum(row.values()), 1.0)
        ):
            raise ValueError("Bad constrained conditional")
        for symbol in symbols:
            key = prefix + symbol
            if len(key) == length:
                scored[key] = mass * row[symbol]
            else:
                frontier[key] = mass * row[symbol]
                if len({x[len(key)] for x in catalog if x.startswith(key)}) == 1:
                    expand(key)

    for candidate in candidates:
        for i in range(length):
            if candidate[:i] in frontier:
                expand(candidate[:i])
    for used in range(extra + 1):
        best = sorted(scored, key=scored.__getitem__, reverse=True)[:k]
        upper = max(frontier.values(), default=0.0)
        certified = len(best) == k and scored[best[-1]] >= upper
        if certified or used == extra:
            return {
                "top": best,
                "upper": upper,
                "certified": certified,
                "expanded": used,
            }
        expand(max(frontier, key=frontier.__getitem__))


def sidecar():
    rows = {
        "": {"a": 0.6, "b": 0.4},
        "a": {"1": 0.5, "2": 0.5},
        "b": {"1": 0.99, "2": 0.01},
    }
    return certify(["a1", "a2", "b1", "b2"], ["a1"], rows.__getitem__, 1, 1)
