"""Research-only HSM on the raw document grid; no trainer registration."""

import torch

from .alignment import document_attention, mix_previous_step, sample_history


def same_document_successor(documents):
    """True where the next column is a real token of this contiguous span."""
    valid = torch.zeros_like(documents, dtype=torch.bool)
    valid[:, :-1] = (documents[:, :-1] >= 0) & (documents[:, :-1] == documents[:, 1:])
    return valid


def observed_loss_mask(documents, loss_mask):
    """Offline EAGLE3 anchor j needs both the embedding j+1 and label j+2."""
    successor = same_document_successor(documents)
    mask = torch.zeros_like(loss_mask)
    mask[:, :-1] = loss_mask[:, :-1] * (successor[:, :-1] & successor[:, 1:])
    return mask


def _grid(draft, ids, aux, documents):
    successor = same_document_successor(documents)
    inputs = torch.zeros_like(ids)
    inputs[:, :-1] = ids[:, 1:] * successor[:, :-1]
    embeds = draft.embed_input_ids(inputs)
    mask, positions = document_attention(documents)
    teacher = draft.project_hidden_states(aux)
    return teacher, embeds, mask, positions


def fixed_grid_states(
    draft, ids, aux, documents, replacements, *, detach_history=False
):
    """Yield outputs at teacher column j, consuming x[j+1] at every depth."""
    teacher, embeds, mask, positions = _grid(draft, ids, aux, documents)
    hidden = draft.backbone(embeds, teacher, None, mask, positions)
    yield hidden
    for replace in replacements:
        source = hidden.detach() if detach_history else hidden
        hidden = mix_previous_step(teacher, source, documents, replace)
        hidden = draft.backbone(embeds, hidden, None, mask, positions)
        yield hidden


def history_states(
    draft, ids, aux, documents, *, steps, generator, detach_history=False
):
    """Yield cache-free hidden states with uniform, token-wise history sampling."""
    if steps < 1:
        raise ValueError("steps must be positive")
    teacher, embeds, mask, positions = _grid(draft, ids, aux, documents)
    history = []
    for _ in range(steps):
        mixed = (
            sample_history(
                teacher,
                history,
                documents,
                generator=generator,
                detach_history=detach_history,
            )
            if history
            else teacher
        )
        output = draft.backbone(embeds, mixed, None, mask, positions)
        history.append(output)
        yield output
