"""Train a DSpark checkpoint from a reviewed batch of complete agent calls."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from draftfit.algorithms.common.dflash_family_model import OnlineDSparkModel
from draftfit.assets import _root
from draftfit.modeling.draft.dspark import DSparkDraftModel
from draftfit.offline_capture.transformers import OfflineTransformersCapture

from .head_updates import HEAD_LR, check_head_update
from .recipes import REVISION, TARGET, target_tokenizer
from .replay_dataset import ReplayDataset


def _tiny_models():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {piece: i for i, piece in enumerate(alphabet)}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.chat_template = (
        "{% if tools %}tools:{{ tools|tojson }}\n{% endif %}"
        "{% for m in messages %}{{ m.role }}:{{ m.content or '' }}"
        "{% if m.reasoning_content %}{{ m.reasoning_content }}{% endif %}"
        "{% if m.tool_calls %}{{ m.tool_calls|tojson }}{% endif %}"
        "{% if m.tool_call_id %}{{ m.tool_call_id }}{% endif %}{{ '\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    config = Qwen3Config(
        vocab_size=257,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
    )
    teacher = Qwen3ForCausalLM(config)
    config = Qwen3Config.from_dict(config.to_dict())
    config.architectures = ["DSparkDraftModel"]
    config.num_hidden_layers = 1
    config.layer_types = ["full_attention"]
    config.num_target_layers = 3
    config.block_size = 4
    config.dflash_config = {
        "target_layer_ids": [0, 2],
        "projector_type": "dspark",
        "mask_token_id": 256,
        "markov_rank": 8,
    }
    return teacher, tokenizer, config


def _production_models(device):
    # The tokenizer and the frozen teacher must come from the same snapshot.
    target, revision = TARGET, REVISION
    tokenizer = target_tokenizer()
    teacher = Qwen3ForCausalLM.from_pretrained(
        target,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    config = Qwen3Config.from_json_file(str(_root() / "configs/qwen3-4b-dspark.json"))
    return teacher, tokenizer, config


def train_batch(
    calls: list[dict],
    recipe: str,
    output: Path,
    *,
    previous_split=None,
    lineage_calls=None,
) -> dict:
    """Compatibility entry point for callers with selected trace calls."""
    return train_dataset(
        ReplayDataset(calls, previous_split, lineage_calls), recipe, output
    )


def _settings(recipe):
    base_draft = None
    profile = recipe
    settings = {}
    if recipe != "tiny-cpu":
        recipe_file = Path(recipe)
        if not recipe_file.is_file():
            raise ValueError("use tiny-cpu or a Qwen3-4B recipe JSON with base_draft")
        settings = json.loads(recipe_file.read_text())
        allowed = {
            "recipe",
            "base_draft",
            "device",
            "max_length",
            "max_steps",
            "max_eval_steps",
            "num_anchors",
            "trainable",
        }
        if not {"recipe", "base_draft"} <= set(settings) <= allowed or settings[
            "recipe"
        ] not in {
            "tiny-cpu",
            "qwen3-4b-dspark",
        }:
            raise ValueError("expected qwen3-4b-dspark recipe and a local base_draft")
        profile = settings["recipe"]
        base_draft = (recipe_file.parent / settings["base_draft"]).resolve(strict=True)
    for key in ("max_steps", "max_eval_steps", "max_length", "num_anchors"):
        if key in settings and (type(settings[key]) is not int or settings[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    trainable = settings.get("trainable", "all")
    if trainable not in {"all", "heads"}:
        raise ValueError("trainable must be all or heads")
    return profile, base_draft, settings, trainable


def _device(profile, settings):
    device = settings.get("device", "cpu" if profile == "tiny-cpu" else "auto")
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else "mps"
        )
    if device not in {"cpu", "cuda", "mps"} or (
        device == "cpu" and profile != "tiny-cpu"
    ):
        raise ValueError("production training requires a BF16 CUDA or MPS device")
    if device == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("BF16 CUDA device unavailable")
    if device == "mps" and not (
        torch.backends.mps.is_available()
        and torch.backends.mps.is_macos_or_newer(14, 0)
    ):
        raise RuntimeError("BF16 MPS requires an available MPS device on macOS 14+")
    return device


def _warm_start(draft, base_draft, profile):
    config = draft.config
    from draftfit.training.model_loading import (
        load_draft_config_source,
        warm_start_draft_model,
    )

    source_config = load_draft_config_source(str(base_draft))
    if (
        source_config.architectures != config.architectures
        or source_config.block_size != config.block_size
        or source_config.dflash_config.get("target_layer_ids") != draft.target_layer_ids
        or source_config.dflash_config.get("mask_token_id") != draft.mask_token_id
    ):
        raise ValueError(
            "base draft uses a different DSpark architecture or capture layout"
        )
    method = source_config.dflash_config
    if "sample_from_anchor" in method:
        if type(method["sample_from_anchor"]) is not bool:
            raise ValueError("sample_from_anchor must be a boolean")
        config.dflash_config["sample_from_anchor"] = method["sample_from_anchor"]
    if profile == "qwen3-4b-dspark":
        config.speculators_target_model_path = TARGET
        config.speculators_target_revision = REVISION
    warm_start_draft_model(
        draft, str(base_draft), draft_config=config, strategy="dspark"
    )


def _models(profile, device, base_draft, settings):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(29)
        teacher, tokenizer, config = (
            _tiny_models() if profile == "tiny-cpu" else _production_models(device)
        )
        if profile == "tiny-cpu" and device != "cpu":
            teacher.to(device=device, dtype=torch.bfloat16)
        draft = DSparkDraftModel(config).to(device=teacher.device, dtype=teacher.dtype)
    if base_draft is not None:
        _warm_start(draft, base_draft, profile)
    teacher.eval().requires_grad_(False)
    capture = OfflineTransformersCapture(teacher)
    capture.set_capture_layers(draft.target_layer_ids, capture_method="dspark")
    wrapper = OnlineDSparkModel(
        draft_model=draft,
        target_lm_head=teacher.lm_head,
        target_embed_tokens=teacher.get_input_embeddings(),
        mask_token_id=draft.mask_token_id,
        block_size=config.block_size,
        attention_backend="sdpa",
        num_anchors=settings.get("num_anchors", 8 if profile == "tiny-cpu" else 64),
        anchor_sampling="uniform",
        sample_from_anchor=draft.config.dflash_config.get("sample_from_anchor", True),
    )
    return teacher, tokenizer, draft, capture, wrapper


def _optimizer(draft, trainable, profile):
    # AdamW keeps moments in parameter dtype. Preserve sub-BF16 updates.
    if trainable == "heads":
        draft.requires_grad_(False)
        for module in (draft.markov_head, draft.confidence_head):
            if module is not None:
                module.float().requires_grad_(True)
    else:
        draft.float()
    trainable_params = [p for p in draft.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=1e-3 if profile == "tiny-cpu" else HEAD_LR
    )
    return optimizer, trainable_params


@dataclass
class _Step:
    capture: OfflineTransformersCapture
    wrapper: OnlineDSparkModel
    optimizer: torch.optim.AdamW
    parameters: list[torch.nn.Parameter]
    updates: int = 0

    def loss(self, window, device, train):
        ids = torch.tensor([window.ids], device=device)
        features = self.capture.capture(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            loss_mask=torch.tensor([window.loss_mask], device=device),
        )
        with (
            torch.set_grad_enabled(train),
            torch.autocast(
                device.type,
                dtype=torch.bfloat16,
                enabled=device.type != "cpu",
            ),
        ):
            loss, _, _ = self.wrapper(
                input_ids=ids,
                loss_mask=features.loss_mask,
                hidden_states=features.hidden_states,
                target_last_hidden_states=features.last_hidden_states,
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite DSpark loss")
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.parameters, 1.0, error_if_nonfinite=True
                )
                self.optimizer.step()
                self.updates += 1
        return float(loss.detach())


def _fit(dataset, tokenizer, limit, caps, draft, step):
    metrics = {}
    diagnostics = []
    for name in ("train", "eval"):
        train = name == "train"
        draft.train(train)
        losses = []
        step_count = 0
        for diag, windows in dataset.groups(name, tokenizer, limit, caps[name]):
            window_losses = [
                step.loss(window, draft.device, train) for window in windows
            ]
            step_count += len(window_losses)
            diagnostics.append(diag)
            losses.append(sum(window_losses) / len(window_losses))
        metrics[name + "_windows"] = step_count
        metrics[name + "_calls"] = len(losses)
        metrics[name + "_loss"] = sum(losses) / len(losses)
    metrics["optimizer_steps"] = step.updates
    return metrics, diagnostics


def _export(draft, dtype, staged):
    draft.to(dtype=dtype).save_pretrained(staged / "checkpoint")
    saved, status = DSparkDraftModel.from_pretrained(
        staged / "checkpoint",
        dtype="auto",
        output_loading_info=True,
    )
    if any(
        status.get(k)
        for k in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        )
    ):
        raise ValueError("exported DSpark checkpoint did not reload cleanly")
    reloaded = saved.state_dict()
    for key, weight in draft.state_dict().items():
        if not torch.equal(weight.cpu(), reloaded[key]):
            raise ValueError("exported DSpark weight differs after reload")


def _check_space(folder, draft):
    # Two independent HF exports, plus room for indexes, receipts, and filesystem overhead.
    weights = sum(t.numel() * t.element_size() for t in draft.state_dict().values())
    required = 2 * weights + (128 << 20)
    free = shutil.disk_usage(folder).free
    if free < required:
        raise ValueError(
            f"Not enough disk space for baseline and checkpoint: need about {required/(1<<30):.2f} GiB; "
            f"{free/(1<<30):.2f} GiB available. Choose another output directory."
        )


def train_dataset(dataset: ReplayDataset, recipe: str, output: Path) -> dict:
    """Return checkpoint path, metrics, replay fidelity counts and session split.

    tiny-cpu uses a seeded random teacher. qwen3-4b-dspark uses pinned Qwen3
    weights and one BF16 CUDA or MPS device. Both perform one pass over training calls.
    Losses are per-call means on the corresponding partition.
    """
    profile, base_draft, settings, trainable = _settings(recipe)
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("training output must be new or empty")
    device = _device(profile, settings)
    teacher, tokenizer, draft, capture, wrapper = _models(
        profile, device, base_draft, settings
    )
    limit = min(settings.get("max_length", 4096), draft.config.max_position_embeddings)
    if limit < 4:
        raise ValueError("max_length must allow at least four tokens")
    if profile != "tiny-cpu" and settings.get("max_length", limit) > limit:
        raise ValueError("The replay budget exceeds the draft context length.")
    caps = {
        "train": settings.get("max_steps"),
        "eval": settings.get("max_eval_steps", settings.get("max_steps")),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if profile != "tiny-cpu":
        _check_space(output.parent, draft)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "training"
        draft.save_pretrained(staged / "baseline")
        if profile == "tiny-cpu":
            teacher.save_pretrained(staged / "target")
            tokenizer.save_pretrained(staged / "target")
        optimizer, trainable_params = _optimizer(draft, trainable, profile)
        step = _Step(capture, wrapper, optimizer, trainable_params)
        metrics, diagnostics = _fit(dataset, tokenizer, limit, caps, draft, step)
        _export(draft, teacher.dtype, staged)
        if device == "mps" and profile != "tiny-cpu":
            check_head_update(staged, step.updates)
        (staged / "session-split.json").write_text(json.dumps(dataset.history))
        staged.rename(output)
    return {
        "recipe": recipe,
        "profile": profile,
        "checkpoint": str(output / "checkpoint"),
        "baseline": str(output / "baseline"),
        "target": str(output / "target") if profile == "tiny-cpu" else TARGET,
        "target_revision": None if profile == "tiny-cpu" else REVISION,
        "base_draft": str(base_draft) if base_draft else None,
        "metrics": metrics,
        "split": dataset.split,
        "max_length": limit,
        "device": device,
        "dtype": str(teacher.dtype),
        "max_steps": caps["train"],
        "max_eval_steps": caps["eval"],
        "num_anchors": wrapper.num_anchors,
        "trainable": trainable,
        "trainable_parameters": sum(p.numel() for p in trainable_params),
        "split_history": str(output / "session-split.json"),
        "replay_fidelity": _replay_fidelity(diagnostics),
        "replay": diagnostics,
        "source_fidelity": dataset.source_fidelity(),
    }


def _replay_fidelity(diagnostics):
    sources = {d["token_source"] for d in diagnostics}
    if sources == {"native"}:
        return "native"
    return "mixed" if "native" in sources else "template_reconstructed"
