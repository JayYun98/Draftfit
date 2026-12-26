"""Small, executable references indexed by exact paper revision."""

from . import (
    adjacent,
    alignment,
    budgets,
    copying,
    diagnostics,
    diffusion,
    historical,
    iterations,
    loops,
    pipeline,
    reports,
    residency,
    scheduling,
    state,
    systems,
    trees,
    verification,
)

STUDIES = {}
for group in (
    verification,
    trees,
    copying,
    budgets,
    state,
    alignment,
    diagnostics,
    reports,
    residency,
    systems,
    pipeline,
    scheduling,
    diffusion,
    iterations,
    loops,
    adjacent,
    historical,
):
    if STUDIES.keys() & group.STUDIES.keys():
        raise RuntimeError("duplicate reference study")
    STUDIES.update(group.STUDIES)
