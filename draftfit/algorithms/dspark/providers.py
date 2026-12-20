"""Built-in DSpark registration and executable providers."""

from __future__ import annotations

from functools import partial

from draftfit.algorithms.common.defaults import (
    empty_options,
    no_missing_checkpoint_keys,
)
from draftfit.algorithms.common.dflash_family_data import (
    DSPARK_NORMALIZER_ID,
    build_dspark_collator,
    build_dspark_offline_normalizer,
    build_dspark_offline_reader,
)
from draftfit.algorithms.common.providers import (
    AlgorithmProviders,
    DraftConfigProvider,
    ModelProvider,
    OfflineCaptureLayout,
    OfflineDataProvider,
    ServerCaptureLayout,
    ServerStreamingProvider,
    StepProvider,
    TargetDerivedDraftDefaults,
    make_registration,
)
from draftfit.algorithms.contracts import (
    AlgorithmCapabilities,
    AlgorithmSpec,
    DraftRequirement,
    FeatureContract,
    FeatureMode,
    OfflineStorageContract,
)
from draftfit.data.loss_mask import has_consecutive_supervised_tokens

ALGORITHM_NAME = "dspark"
DRAFT_ARCHITECTURE = "DSparkDraftModel"
COMPATIBLE_DRAFT_ARCHITECTURES = frozenset({DRAFT_ARCHITECTURE})


def build_step(wrapped_model, *, target_head=None, **_options):
    del target_head
    from draftfit.training.strategies.base import DSparkTrainStrategy

    return DSparkTrainStrategy(wrapped_model)


def resume_contract(_config, draft_model, training_model):
    """Persist resolved DSpark model, sampling, and objective semantics."""

    contract = {
        "dspark_draft_num_hidden_layers": int(draft_model.config.num_hidden_layers),
        "dspark_target_layer_ids": tuple(
            int(layer_id) for layer_id in draft_model.target_layer_ids
        ),
        "dspark_block_size": int(training_model.block_size),
        "dspark_mask_token_id": int(training_model.mask_token_id),
        "dspark_attention_backend": str(training_model.attention_backend),
        "dspark_num_anchors": int(training_model.num_anchors),
        "dspark_anchor_sampling": str(
            getattr(training_model, "anchor_sampling", "random")
        ),
        "dspark_loss_decay_gamma": training_model.loss_decay_gamma,
        "dspark_ce_loss_alpha": float(training_model.dspark_ce_loss_alpha),
        "dspark_l1_loss_alpha": float(training_model.dspark_l1_loss_alpha),
        "dspark_confidence_head_alpha": float(
            training_model.dspark_confidence_head_alpha
        ),
    }
    if getattr(training_model, "dspark_acceptance_loss_alpha", 0.0):
        contract["dspark_acceptance_loss"] = training_model.dspark_acceptance_loss
        contract["dspark_acceptance_loss_alpha"] = float(
            training_model.dspark_acceptance_loss_alpha
        )
        contract["dspark_acceptance_temperature"] = float(
            training_model.dspark_acceptance_temperature
        )
    if getattr(_config.training, "dspark_head_only", False):
        contract["dspark_head_only"] = True
    if not getattr(training_model, "sample_from_anchor", True):
        contract["dspark_sample_from_anchor"] = False
    return contract


def train_heads_only(draft):
    """Use the same parameter boundary for distributed and local DSpark fits."""
    draft.requires_grad_(False)
    heads = [
        head for head in (draft.markov_head, draft.confidence_head) if head is not None
    ]
    for head in heads:
        head.requires_grad_(True)
    if not any(parameter.requires_grad for parameter in draft.parameters()):
        raise ValueError(
            "DSpark head-only training requires a Markov or confidence head"
        )
    return heads


def build_draft(config, draft_config):
    from draftfit.algorithms.model_providers import build_registered_draft

    draft = build_registered_draft(config, draft_config)
    if config.training.dspark_head_only:
        train_heads_only(draft)
    return draft


def build_training_model(config, draft_model, draft_config, target_config, tokenizer):
    from draftfit.algorithms.model_providers import build_dspark_model

    return build_dspark_model(
        config,
        draft_model,
        draft_config,
        target_config,
        tokenizer,
    )


def resolve_capture_layers(config, draft_config, target_config):
    from draftfit.algorithms.model_providers import resolve_dflash_capture_layers

    return resolve_dflash_capture_layers(config, draft_config, target_config)


def populate_target_defaults(payload, target_config, config):
    """Generate a DSpark draft from the target's Qwen-compatible fields."""

    from draftfit.algorithms.model_providers import populate_dspark_generated_config

    return populate_dspark_generated_config(payload, target_config, config)


def apply_draft_overrides(config, draft_config):
    from draftfit.algorithms.model_providers import apply_dflash_overrides

    apply_dflash_overrides(config, draft_config)


def minimum_loss_tokens(config, draft_config):
    from draftfit.algorithms.model_providers import dflash_min_loss_tokens

    return dflash_min_loss_tokens(config, draft_config)


def needs_input_tools(config, draft_model):
    from draftfit.algorithms.model_providers import dflash_needs_input_tools

    return dflash_needs_input_tools(config, draft_model)


def algorithm_spec() -> AlgorithmSpec:
    ready = {
        "input_ids",
        "loss_mask",
        "hidden_states",
        "target_last_hidden_states",
    }
    return AlgorithmSpec(
        name=ALGORITHM_NAME,
        draft=DraftRequirement(
            compatible_architectures=COMPATIBLE_DRAFT_ARCHITECTURES,
            default_architecture=DRAFT_ARCHITECTURE,
            supported_overrides={"num_hidden_layers", "block_size"},
        ),
        feature_contracts=(
            FeatureContract(
                mode=FeatureMode.OFFLINE,
                modality="text",
                required_tensors=ready,
                allowed_target_representations={"hidden_state"},
                default_target_representation="hidden_state",
                storage=OfflineStorageContract(
                    format="specforge_hidden_states_v1",
                    required_tensors=ready,
                    normalizer=DSPARK_NORMALIZER_ID,
                ),
            ),
            FeatureContract(
                mode=FeatureMode.STREAMING,
                modality="text",
                required_tensors=ready,
                allowed_target_representations={"hidden_state"},
                default_target_representation="hidden_state",
            ),
        ),
        capabilities=AlgorithmCapabilities(
            attention_backends={"eager", "sdpa", "flex_attention"},
        ),
    )


def algorithm_providers() -> AlgorithmProviders:
    return AlgorithmProviders(
        algorithm_name=ALGORITHM_NAME,
        step=StepProvider(
            build=build_step,
            options=empty_options,
            resume_contract=resume_contract,
            allowed_missing_checkpoint_keys=no_missing_checkpoint_keys,
            uses_external_target_head=False,
        ),
        model=ModelProvider(
            draft_config=DraftConfigProvider(
                architecture=DRAFT_ARCHITECTURE,
                compatible_architectures=COMPATIBLE_DRAFT_ARCHITECTURES,
                expected_auto_map_model="dspark.DSparkDraftModel",
                target_defaults=TargetDerivedDraftDefaults(
                    model_type="qwen3",
                    num_hidden_layers=3,
                    populate=populate_target_defaults,
                ),
                apply_overrides=apply_draft_overrides,
            ),
            build_draft=build_draft,
            build_training_model=build_training_model,
            resolve_capture_layers=resolve_capture_layers,
            minimum_loss_tokens=minimum_loss_tokens,
            needs_input_tools=needs_input_tools,
            default_dataloader_num_workers=8,
            loss_mask_filter=has_consecutive_supervised_tokens,
        ),
        offline=(
            OfflineDataProvider(
                modality="text",
                normalizer_id=DSPARK_NORMALIZER_ID,
                capture_layout=OfflineCaptureLayout(
                    capture_method="dspark",
                    aux_feature="hidden_states",
                    last_hidden_feature="target_last_hidden_states",
                    passthrough=(
                        ("input_ids", "input_ids"),
                        ("loss_mask", "loss_mask"),
                    ),
                ),
                build_reader=partial(build_dspark_offline_reader, ALGORITHM_NAME),
                build_normalizer=build_dspark_offline_normalizer,
                build_collator=build_dspark_collator,
            ),
        ),
        server_streaming=(
            ServerStreamingProvider(
                modality="text",
                capture_method="dspark",
                target_representation="hidden_state",
                layout=ServerCaptureLayout(
                    aux_feature="hidden_states",
                    last_hidden_feature="target_last_hidden_states",
                    passthrough=(
                        ("input_ids", "input_ids", ()),
                        ("loss_mask", "loss_mask", ()),
                    ),
                ),
                build_collator=build_dspark_collator,
            ),
        ),
    )


def create_registration():
    return make_registration(algorithm_spec(), algorithm_providers())


__all__ = ["algorithm_providers", "algorithm_spec", "create_registration"]
