"""Dispatch only reviewed, versioned CPU exercises. No dynamic imports from recipes."""

from .papers import modality_studies, reference_studies, training_studies
from .papers.reference_studies import historical


def resolve(paper):
    matches = [
        (family, group.STUDIES[paper])
        for family, group in (
            ("reference", reference_studies),
            ("modality", modality_studies),
            ("training", training_studies),
        )
        if paper in group.STUDIES
    ]
    if len(matches) != 1:
        raise ValueError(f"unknown or ambiguous paper revision: {paper}")
    return matches[0]


def describe(paper):
    family, exercise = resolve(paper)
    return {
        "paper": "https://arxiv.org/abs/" + paper,
        "family": family,
        "scope": getattr(
            exercise, "scope", "CPU component exercise; see the family guide"
        ),
        "withdrawn_at_v2": paper in historical.STUDIES,
        "author_parity": "not-verified",
        "gpu_execution": "not-run",
        "full_reproduction": False,
    }


def execute(paper):
    _, exercise = resolve(paper)
    return {**describe(paper), "execution": "cpu-example", "result": exercise()}
