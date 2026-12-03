"""Research-only HSM on the raw document grid; no trainer registration."""

import torch

from .alignment import document_attention, mix_previous_step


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


def fixed_grid_states(draft, ids, aux, documents, replacements):
    """Yield outputs at teacher column j, consuming x[j+1] at every depth."""
    successor = same_document_successor(documents)
    inputs = torch.zeros_like(ids)
    inputs[:, :-1] = ids[:, 1:] * successor[:, :-1]
    embeds = draft.embed_input_ids(inputs)
    mask, positions = document_attention(documents)
    teacher = draft.project_hidden_states(aux)
    hidden = draft.backbone(embeds, teacher, None, mask, positions)
    yield hidden
    for replace in replacements:
        hidden = mix_previous_step(teacher, hidden, documents, replace)
        hidden = draft.backbone(embeds, hidden, None, mask, positions)
        yield hidden
