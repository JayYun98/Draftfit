"""Compare a fixed-grid, cache-free HSM probe to isolated EAGLE3 documents."""

import copy
import os
import unittest

import torch
from transformers import LlamaConfig

from draftfit.modeling.draft.llama3_eagle import LlamaForCausalLMEagle3
from draftfit.research.papers.hidden_state_mixing.alignment import (
    document_attention,
    mix_previous_step,
)


def steps(model, ids, aux, choices, docs=None):
    teacher = model.project_hidden_states(aux)
    hidden = teacher
    mask, positions = (
        (None, torch.arange(ids.size(1), device=ids.device)[None])
        if docs is None
        else document_attention(docs)
    )
    for depth in range(3):
        if depth:
            if docs is None:
                # Independent oracle: one document, no padding or shared layout code.
                hidden = torch.stack(
                    [
                        (
                            hidden[:, i - 1]
                            if i and choices[depth - 1, 0, i]
                            else teacher[:, i]
                        )
                        for i in range(ids.size(1))
                    ],
                    dim=1,
                )
            else:
                hidden = mix_previous_step(teacher, hidden, docs, choices[depth - 1])
        hidden = model.backbone(
            model.embed_input_ids(ids), hidden, None, mask, positions
        )
        yield model.compute_logits(hidden)


class ThreeStepAlignmentTests(unittest.TestCase):
    def test_packed_against_individual_documents(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            self.compare(torch.device("cpu"))

    @unittest.skipUnless(
        os.getenv("DRAFTFIT_HSM_CUDA") == "1", "opt-in CUDA comparison"
    )
    def test_cuda_against_cpu_documents(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            self.compare(torch.device("cuda"))

    def compare(self, device):
        model = LlamaForCausalLMEagle3(
            LlamaConfig(
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=1,
                vocab_size=32,
                draft_vocab_size=32,
                max_position_embeddings=32,
            )
        ).eval()
        oracle = copy.deepcopy(model)
        model = model.to(device)
        docs = torch.tensor(
            [[7, 7, 4, 4, 7, 7, -1], [-1, 3, 3, 3, 3, 3, -1]], device=device
        )
        spans = [(0, 0, 2), (0, 2, 4), (0, 4, 6), (1, 1, 6)]
        ids = torch.randint(32, docs.shape).to(device)
        aux = torch.randn(2, 7, 48).to(device).requires_grad_()
        aux_ref = aux.detach().cpu().clone().requires_grad_()
        choices = torch.tensor(
            [
                [[1, 1, 0, 1, 1, 1, 0], [0, 1, 1, 0, 1, 1, 0]],
                [[0, 0, 1, 1, 0, 1, 0], [0, 1, 0, 1, 1, 0, 0]],
            ],
            dtype=torch.bool,
            device=device,
        )
        params = (aux, *model.parameters())
        perturbed = aux.detach().clone()
        perturbed[1, 5] += 1
        with torch.no_grad():
            suffix = list(steps(model, ids, perturbed, choices, docs))
        for k in range(3):
            batch = list(steps(model, ids, aux, choices, docs))
            single = [
                list(
                    steps(
                        oracle,
                        ids[r : r + 1, a:b].cpu(),
                        aux_ref[r : r + 1, a:b],
                        choices[:, r : r + 1, a:b].cpu(),
                    )
                )
                for r, a, b in spans
            ]
            out = batch[k]
            packed = torch.cat([out[r, a:b] for r, a, b in spans])
            ref = torch.cat([row[k][0] for row in single])
            torch.testing.assert_close(packed.cpu(), ref, atol=1e-5, rtol=1e-4)
            # Use the same nonconstant cotangent for both backward passes.
            weights = torch.linspace(-1, 1, packed.numel(), device=device).reshape_as(
                packed
            )
            for g, h in zip(
                torch.autograd.grad((packed * weights).sum(), params),
                torch.autograd.grad(
                    (ref * weights.cpu()).sum(), (aux_ref, *oracle.parameters())
                ),
            ):
                torch.testing.assert_close(g.cpu(), h, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(suffix[k][1, 1:5], out[1, 1:5], atol=0, rtol=0)
