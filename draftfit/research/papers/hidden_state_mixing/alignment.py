"""One HSM replacement step on a fixed token grid. Research prototype only."""

import torch


def mix_previous_step(teacher, draft, documents, replace):
    """Use draft[t-1] at selected columns in the same contiguous document.

    Inputs are [batch, sequence, width] states and [batch, sequence] layout
    and selection tensors. Negative document IDs mark padding. Keep teacher
    states at padding, document starts, and unselected positions.
    """
    if teacher.ndim != 3 or teacher.shape != draft.shape:
        raise ValueError(
            "teacher and draft must have matching three-dimensional shapes"
        )
    if documents.shape != teacher.shape[:2] or replace.shape != documents.shape:
        raise ValueError("layout and selection must match the token grid")
    if documents.dtype not in (torch.int32, torch.int64) or replace.dtype != torch.bool:
        raise ValueError("use integer document IDs and a boolean selection mask")
    use = (
        replace[:, 1:]
        & (documents[:, 1:] >= 0)
        & (documents[:, 1:] == documents[:, :-1])
    )
    tail = torch.where(use.unsqueeze(-1), draft[:, :-1], teacher[:, 1:])
    return torch.cat((teacher[:, :1], tail), dim=1)


def sample_history(teacher, outputs, documents, *, generator, detach_history=False):
    """Draw one whole aligned vector per token from teacher and all prior passes.

    A pass on the fixed grid consumes x[j+1], so its output at j is an
    alternative to the teacher at j+1, regardless of the pass number.
    """
    if not outputs:
        raise ValueError("history requires at least one draft output")
    choices = torch.randint(
        len(outputs) + 1, documents.shape, generator=generator, device=teacher.device
    )
    selected = teacher
    for depth, output in enumerate(outputs, 1):
        source = output.detach() if detach_history else output
        selected = mix_previous_step(selected, source, documents, choices == depth)
    return selected


def document_attention(documents):
    """Build the SDPA visibility mask and local rotary positions for packed rows."""
    if documents.ndim != 2 or documents.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a two-dimensional tensor of integer document IDs")
    cols = torch.arange(documents.size(1), device=documents.device).expand_as(documents)
    starts = torch.ones_like(documents, dtype=torch.bool)
    starts[:, 1:] = documents[:, 1:] != documents[:, :-1]
    first = torch.where(starts, cols, 0).cummax(dim=1).values
    # A label may recur in disjoint spans. Compare span starts, not labels.
    visible = (first[:, :, None] == first[:, None, :]) & (
        cols[:, :, None] >= cols[:, None, :]
    )
    valid = documents >= 0
    return (visible & valid[:, :, None] & valid[:, None, :])[:, None], (
        cols - first
    ).masked_fill(~valid, 0)
