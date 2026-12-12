"""Pass-weighted accepted length, following Exstill section 5.6."""

from collections.abc import Sequence


def committed_lengths(
    answer: Sequence[int], predictions: Sequence[int], k: int, *, eos_id: int
) -> list[int]:
    """Return committed tokens per pass, including the target token when present.

    predictions[i] is the draft argmax conditioned on the prompt and answer[:i].
    Values after a mismatch are valid only after the target corrects that token.
    The answer must already end at the generation budget or the first EOS.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not len(answer) or len(predictions) != len(answer):
        raise ValueError("expected equal, nonempty answer and prediction sequences")
    if eos_id in answer[:-1]:
        raise ValueError("answer continues after EOS")
    lengths = []
    cursor = 0
    while cursor < len(answer):
        start = cursor
        limit = min(start + k, len(answer))
        while cursor < limit and predictions[cursor] == answer[cursor]:
            cursor += 1
        # The target corrects a mismatch or adds a bonus after a full block.
        if cursor < len(answer):
            cursor += 1
        lengths.append(cursor - start)
    return lengths
