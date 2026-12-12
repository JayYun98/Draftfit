import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from draftfit.research.papers.cpa.probe import BINDING, digest, reopen
from draftfit.research.papers.cpa.reference import direct


class CPAProbeTests(unittest.TestCase):
    def test_head_reload_rejects_other_target_and_silent_dtype_cast(self):
        def factory():
            return torch.nn.Linear(3, 2, bias=False)

        state = factory().state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.safetensors"
            for weights, meta, reason in (
                (state, {**BINDING, "target": "different"}, "binding"),
                ({"weight": state["weight"].half()}, BINDING, "dtype"),
            ):
                save_file(weights, path, metadata=meta)
                with self.assertRaisesRegex(ValueError, reason):
                    reopen(factory, path, digest(path))

    def test_rejects_ambiguous_cutoff(self):
        logits = torch.tensor([[[4.0, 3.0, 2.0, 2.0]]])
        with self.assertRaisesRegex(ValueError, "Tied shortlist"):
            direct({}, None, logits, None, None)
