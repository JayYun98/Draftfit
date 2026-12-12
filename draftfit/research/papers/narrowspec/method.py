"""Run a DFlash draft at a different width from its frozen target tables."""

from torch import nn

from draftfit.modeling.draft.dflash import DFlashDraftModel


class WidthDraft(nn.Module):
    """One dense DFlash block. The caller owns the target embedding and head."""

    def __init__(self, config, *, target_width: int):
        super().__init__()
        if config.model_type != "qwen3":
            raise ValueError("Only the Qwen3 DFlash backbone is supported")
        width = config.hidden_size
        if type(target_width) is not int or target_width < width:
            raise ValueError(
                "target_width must be an integer at least as large as the draft width"
            )
        self.body = DFlashDraftModel(config)
        if target_width == width:
            self.input_adapter = nn.Identity()
            self.output_adapter = nn.Identity()
        else:
            self.body.fc = nn.Linear(
                len(self.body.target_layer_ids) * target_width, width, bias=False
            )
            self.input_adapter = nn.Linear(target_width, width, bias=False)
            self.output_adapter = nn.Linear(width, target_width, bias=False)

    def block_states(self, embeddings, context, positions):
        """Return normalized draft-width states before the output adapter."""
        return self.body(
            noise_embedding=self.input_adapter(embeddings),
            target_hidden=context,
            position_ids=positions,
            is_causal=False,
            use_cache=False,
        )

    def forward(self, embeddings, context, positions):
        return self.output_adapter(self.block_states(embeddings, context, positions))

    def folded_weight(self, readout):
        """Fold a bias-free target readout into the post-norm output projection."""
        if isinstance(self.output_adapter, nn.Identity):
            return readout
        return readout @ self.output_adapter.weight
