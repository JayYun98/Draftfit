"""PA-Tree sparse labels, distillation loss and draw-aware base scores on CPU."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Logit = Annotated[float, Field(strict=True, ge=-1e6, le=1e6)]


def sparse_labels(target_logits, ids):
    """Pool omitted tokens into gaps. Inputs are [rows, vocabulary] and sorted IDs."""
    import torch

    probs = target_logits.detach().softmax(-1)
    zero = torch.zeros_like(ids[:, :1])
    ends = torch.cat((ids, zero + probs.size(1)), dim=1)
    starts = torch.cat((zero, ids + 1), dim=1)
    cdf = torch.nn.functional.pad(probs.cumsum(-1), (1, 0))
    gaps = cdf.gather(1, ends) - cdf.gather(1, starts)
    labels = probs.new_zeros((ids.size(0), 2 * ids.size(1) + 1))
    labels[:, ::2] = gaps
    labels[:, 1::2] = probs.gather(1, ids)
    valid = torch.ones_like(labels, dtype=torch.bool)
    valid[:, ::2] = ends > starts
    return labels, valid


def distill(logits, labels, valid, cdf_weight=3.0):
    """Equation 7 per row. Empty gaps have neither mass nor gradient."""
    log_p = logits.masked_fill(~valid, -float("inf")).log_softmax(-1)
    prediction = log_p.exp()
    ce = -(labels * log_p.masked_fill(~valid, 0)).sum(-1)
    mse = (prediction.cumsum(-1) - labels.cumsum(-1)).square().mean(-1)
    return ce + cdf_weight * mse, prediction, mse


def edge_scores(masses, draw, depth):
    """Equation 4, before calibration tables or main-path protection."""
    alpha = 0.85 if depth == 1 else 0.65 if depth <= 4 else 0.0
    cdf = masses.cumsum(-1)
    smooth = ((cdf - draw) / 0.08).sigmoid()
    hits = smooth[..., 1::2] - smooth[..., :-1:2]
    return (1 - alpha) * masses[..., 1::2] + alpha * hits


class PATreeConfig(StrictConfigModel):
    method: Literal["pa_tree"]
    output_dir: str = Field(min_length=1)
    target_logits: list[Logit] = Field(min_length=1)
    candidate_ids: list[Annotated[int, Field(strict=True, ge=0)]] = Field(min_length=1)
    bin_logits: list[Logit]
    draw: float = Field(strict=True, ge=0, lt=1)
    depth: int = Field(strict=True, ge=1, le=7)

    @model_validator(mode="after")
    def check_bins(self):
        ids = self.candidate_ids
        if ids != sorted(set(ids)) or ids[-1] >= len(self.target_logits):
            raise ValueError("use strictly increasing in-vocabulary candidate IDs")
        if len(self.bin_logits) != 2 * len(ids) + 1:
            raise ValueError("supply alternating gap and token logits ending in a gap")
        return self

    def execute(self):
        import torch

        labels, valid = sparse_labels(
            torch.tensor([self.target_logits], dtype=torch.float64),
            torch.tensor([self.candidate_ids]),
        )
        loss, pred, mse = distill(
            torch.tensor([self.bin_logits], dtype=torch.float64), labels, valid
        )
        scores = edge_scores(pred[0], self.draw, self.depth)
        return {
            "teacher_masses": labels[0].tolist(),
            "predicted_masses": pred[0].tolist(),
            "loss": loss.item(),
            "cdf_mse": mse.item(),
            "edge_scores": scores.tolist(),
            "best_candidate": self.candidate_ids[scores.argmax().item()],
        }
