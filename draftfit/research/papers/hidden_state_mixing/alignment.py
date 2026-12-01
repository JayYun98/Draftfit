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
