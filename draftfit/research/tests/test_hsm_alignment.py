import unittest

import torch

from draftfit.research.papers.hidden_state_mixing.alignment import mix_previous_step


class AlignmentTests(unittest.TestCase):
    def test_packed_and_padded_rows_against_token_reference(self):
        documents = torch.tensor([[0, 0, 1, 1, 1, -1], [-1, 0, 0, 0, -1, -1]])
        select = torch.tensor(
            [[1, 1, 1, 0, 1, 1], [1, 1, 0, 1, 1, 1]], dtype=torch.bool
        )
        teacher = torch.arange(24.0).reshape(2, 6, 2).requires_grad_()
        draft = (teacher.detach() + 100).requires_grad_()
        actual = mix_previous_step(teacher, draft, documents, select)
        reference = teacher.clone()
        for row, token in [(0, 1), (0, 4), (1, 3)]:
            reference[row, token] = draft[row, token - 1]
        torch.testing.assert_close(actual, reference)
        weights = torch.arange(1.0, 25.0).reshape_as(actual)
        for actual_grad, expected in zip(
            torch.autograd.grad((weights * actual).sum(), (teacher, draft)),
            torch.autograd.grad((weights * reference).sum(), (teacher, draft)),
        ):
            torch.testing.assert_close(actual_grad, expected)

    def test_tail_perturbation_with_a_causal_decoder(self):
        from transformers import LlamaConfig, LlamaModel

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(27)
            model = LlamaModel(
                LlamaConfig(
                    hidden_size=16,
                    intermediate_size=32,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    num_hidden_layers=2,
                    vocab_size=32,
                )
            ).eval()
            draft = torch.randn(1, 8, 16)
            perturbed = draft.clone()
            perturbed[:, -1] += torch.randn_like(draft[:, -1])
            teacher = torch.randn_like(draft)
            docs = torch.zeros((1, 8), dtype=torch.long)
            select = torch.ones_like(docs, dtype=torch.bool)

            def prefix(x):
                return model(inputs_embeds=x, use_cache=False).last_hidden_state[:, 2:5]

            wrapped_delta = prefix(draft.roll(1, 1)) - prefix(perturbed.roll(1, 1))
            self.assertGreater(wrapped_delta.abs().max().item(), 1e-5)
            before = prefix(mix_previous_step(teacher, draft, docs, select))
            after = prefix(mix_previous_step(teacher, perturbed, docs, select))
            torch.testing.assert_close(before, after, atol=0, rtol=0)
