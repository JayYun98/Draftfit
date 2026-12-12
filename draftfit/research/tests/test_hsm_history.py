"""Whole-vector uniform mixing and recurrent gradient controls."""

import unittest

import torch

from draftfit.research.papers.hidden_state_mixing.alignment import sample_history
from draftfit.research.papers.hidden_state_mixing.probe import history_states


class HistoryTests(unittest.TestCase):
    def test_all_depths_and_packed_boundaries(self):
        docs = torch.tensor(
            [[0, 0, 0, 0, 1, 1, -1, 0, 0], [-1, 2, 2, 2, 2, 2, 2, 2, 2]]
        )
        rng = torch.Generator().manual_seed(37)
        labels = torch.randint(4, docs.shape, generator=rng)
        sources = [
            torch.randn(2, 9, 5, generator=rng, requires_grad=True) for _ in range(4)
        ]
        selected = sample_history(
            sources[0], sources[1:], docs, generator=torch.Generator().manual_seed(37)
        )
        expected = torch.empty_like(selected)
        gradients = [torch.zeros_like(v) for v in sources]
        for b, row in enumerate(docs.tolist()):
            for j, doc in enumerate(row):
                depth = int(labels[b, j]) if j and doc >= 0 and row[j - 1] == doc else 0
                col = j - int(depth > 0)
                expected[b, j] = sources[depth][b, col]
                gradients[depth][b, col] += 1
        self.assertTrue(all(g.any() for g in gradients))
        torch.testing.assert_close(selected, expected, rtol=0, atol=0)
        selected.sum().backward()
        for v, g in zip(sources, gradients, strict=True):
            torch.testing.assert_close(v.grad, g, rtol=0, atol=0)

    def test_detach_only_stops_recurrent_edges(self):
        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.5))

            def project_hidden_states(self, aux):
                return aux

            def embed_input_ids(self, ids):
                return ids.float().unsqueeze(-1)

            def backbone(self, embeds, hidden, cache, mask, positions):
                return self.scale * hidden + embeds

        def run(detach):
            model = Decoder()
            ids = torch.arange(24)[None]
            docs = torch.zeros_like(ids)
            aux = torch.ones(1, 24, 1, requires_grad=True)
            states = list(
                history_states(
                    model,
                    ids,
                    aux,
                    docs,
                    steps=3,
                    generator=torch.Generator().manual_seed(11),
                    detach_history=detach,
                )
            )
            for state in states:
                state.retain_grad()
            states[-1].sum().backward()
            self.assertGreater(float(model.scale.grad), 0)
            self.assertGreater(float(aux.grad.sum()), 0)
            return states

        linked = run(False)
        detached = run(True)
        for a, b in zip(linked, detached, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for i in (0, 1):
            self.assertGreater(float(linked[i].grad.sum()), 0)
            self.assertIsNone(detached[i].grad)
