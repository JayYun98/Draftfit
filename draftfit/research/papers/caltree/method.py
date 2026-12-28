"""Compare two best-first allocations of the same merged candidate tree."""

from fractions import Fraction
from heapq import heappop, heappush
from typing import Annotated, Literal

from pydantic import Field, model_validator

from draftfit.config.schema import StrictConfigModel

Index = Annotated[int, Field(ge=0, strict=True)]
Score = Annotated[float, Field(ge=0, le=1, strict=True, allow_inf_nan=False)]


class Edge(StrictConfigModel):
    parent: Index
    token: Index
    frequency: Score
    conditional: Score


class CalTreeConfig(StrictConfigModel):
    method: Literal["caltree"]
    budget: Index
    edges: list[Edge]
    target_tokens: list[Index]
    output_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_tree(self):
        seen = set()
        for node, edge in enumerate(self.edges, 1):
            if edge.parent >= node:
                raise ValueError("parent must be root 0 or an earlier node")
            key = edge.parent, edge.token
            if key in seen:
                raise ValueError("merge duplicate tokens under the same parent")
            seen.add(key)
        return self

    def execute(self):
        children = [[] for _ in range(len(self.edges) + 1)]
        for node, edge in enumerate(self.edges, 1):
            children[edge.parent].append(node)

        def allocate(score):
            # Path products can only decrease. Expand the best available
            # child, keeping even subnormal products ordered before ties.
            frontier = []
            selected = []
            transitions = {}

            def expand(parent, mass, depth):
                for node in children[parent]:
                    product = mass * Fraction(score(self.edges[node - 1]))
                    heappush(frontier, (-product, depth + 1, node))

            expand(0, Fraction(1), 0)
            while frontier and len(selected) < self.budget:
                negative, depth, node = heappop(frontier)
                edge = self.edges[node - 1]
                selected.append(node)
                transitions[edge.parent, edge.token] = node
                expand(node, -negative, depth)

            parent = matched = 0
            for token in self.target_tokens:
                parent = transitions.get((parent, token))
                if parent is None:
                    break
                matched += 1
            return dict(nodes=selected, matched_prefix=matched)

        return dict(
            frequency=allocate(lambda edge: edge.frequency),
            conditional=allocate(lambda edge: edge.conditional),
        )
