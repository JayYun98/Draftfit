"""Small, deterministic paper examples. Inputs are never mutated by the registry."""

import math
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Example:
    method: Callable
    args: tuple
    scope: str

    def __call__(self):
        return {
            "component": self.method.__name__,
            "scope": self.scope,
            "value": self.method(*self.args),
        }


def require(condition, reason="invalid study input"):
    if not condition:
        raise ValueError(reason)


def distribution(p):
    require(
        p and all(x >= 0 for x in p) and math.isclose(sum(p), 1, abs_tol=1e-9),
        "expected a probability vector",
    )
    return p


def normalize(xs):
    total = sum(xs)
    require(total > 0 and all(x >= 0 for x in xs), "zero or negative mass")
    return [x / total for x in xs]


def ranked(xs):
    return sorted(range(len(xs)), key=xs.__getitem__, reverse=True)


def softmax(xs):
    peak = max(xs)
    return normalize([math.exp(x - peak) for x in xs])
