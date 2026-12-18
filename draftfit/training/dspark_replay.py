"""Fit a local DSpark draft on grouped, supervised token windows."""

from __future__ import annotations

import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Protocol

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from draftfit.algorithms.common.dflash_family_model import OnlineDSparkModel
from draftfit.algorithms.dspark.providers import build_step, train_heads_only
from draftfit.assets import asset_root
from draftfit.data.qwen3_4b import REVISION, TARGET, target_tokenizer
from draftfit.export.to_hf import save_hf_draft
from draftfit.modeling.draft.dspark import DSparkDraftModel
from draftfit.offline_capture.transformers import OfflineTransformersCapture
from draftfit.runtime.contracts import TrainBatch
from draftfit.training.backend import FSDPTrainingBackend, ParallelConfig
from draftfit.training.controller import TrainerCore
from draftfit.training.dspark_updates import HEAD_LR, check_head_update


class TokenWindow(Protocol):
    ids: list[int]

    @property
    def loss_mask(self) -> list[int]: ...


class WindowGroups(Protocol):
    """A provider yields one nonempty iterable per sample in partition order."""

    def __call__(
        self, role: str, tokenizer, limit: int, max_windows: int | None, /
    ) -> Iterable[Iterable[TokenWindow]]: ...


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
    config = Qwen3Config.from_json_file(
        str(asset_root() / "configs/qwen3-4b-dspark.json")
    )
    return teacher, tokenizer, config


def _device(profile, settings):
    device = settings.get("device", "cpu" if profile == "tiny-cpu" else "auto")
    if device == "auto" and profile == "tiny-cpu":
        return "cpu"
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


def _optimizer(draft, trainable, learning_rate):
    # AdamW keeps moments in parameter dtype. Preserve sub-BF16 updates.
    if trainable == "heads":
        for head in train_heads_only(draft):
            head.float()
    else:
        draft.float()
    trainable_params = [p for p in draft.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)
    return optimizer, trainable_params


class _ReplayBackend(FSDPTrainingBackend):
    """Clear gradients once, immediately before the first backward in an update."""

    def __init__(self, wrapper, optimizer, parameters):
        super().__init__(ParallelConfig())
        self.prepare_model(wrapper, wrap=False)
        self.set_optimizer(optimizer)
        self.parameters = parameters
        self.start_update = True

    def backward(self, loss, *, is_boundary=True):
        if not torch.isfinite(loss):
            raise ValueError("nonfinite DSpark loss")
        if self.start_update:
            self.optimizer.zero_grad(set_to_none=True)
        self.start_update = is_boundary
        super().backward(loss, is_boundary=is_boundary)

    def step(self):
        norm = torch.nn.utils.clip_grad_norm_(
            self.parameters, 1.0, error_if_nonfinite=True
        )
        super().step()
        return norm


@dataclass
class _Step:
    capture: OfflineTransformersCapture
    core: TrainerCore
    updates: int = 0

    def loss(self, window: TokenWindow, device, train, sample_id):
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
            batch = TrainBatch(
                sample_ids=[sample_id],
                strategy=self.core.strategy.name,
                tensors={
                    "input_ids": ids,
                    "loss_mask": features.loss_mask,
                    "hidden_states": features.hidden_states,
                    "target_last_hidden_states": features.last_hidden_states,
                },
            )
            if train:
                result = self.core.train_step(batch)
                self.updates += int(result.optimizer_stepped)
                return result.loss
            loss = self.core.strategy.forward_loss(batch).loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite DSpark loss")
        return float(loss.detach())


def _samples(groups):
    for i, windows in enumerate(groups):
        count = 0
        for count, window in enumerate(windows, 1):
            yield i, count - 1, window
        if not count:
            raise ValueError(f"Empty window group for sample {i}.")


def _fit(groups: WindowGroups, tokenizer, limit, caps, draft, step):
    metrics = {}
    for name in ("train", "eval"):
        train = name == "train"
        draft.train(train)
        samples = _samples(groups(name, tokenizer, limit, caps[name]))
        size = step.core.accumulation_steps if train else 1
        totals, counts = [], []
        # Buffer only token windows. A short tail needs its actual denominator.
        while batch := list(islice(samples, size)):
            if train and len(batch) != size:
                step.core = TrainerCore(
                    step.core.strategy, step.core.backend, accumulation_steps=len(batch)
                )
            for i, j, window in batch:
                if not j:
                    totals.append(0.0)
                    counts.append(0)
                totals[i] += step.loss(window, draft.device, train, f"{name}:{i}:{j}")
                counts[i] += 1
        if not counts:
            raise ValueError(f"No samples in the {name} partition.")
        metrics[name + "_windows"] = sum(counts)
        metrics[name + "_samples"] = len(counts)
        metrics[name + "_loss"] = sum(x / n for x, n in zip(totals, counts)) / len(
            counts
        )
    metrics["optimizer_steps"] = step.updates
    return metrics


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


def fit_windows(
    groups: WindowGroups,
    staged: Path,
    *,
    profile: str,
    base_draft: Path | None,
    settings: dict,
    trainable: str,
) -> dict:
    """Capture frozen target features, accumulate windows, and export both drafts.

    Average windows within each sample before averaging samples. The caller
    owns publication of the staging directory and any source-specific metadata.
    """
    if profile not in {"tiny-cpu", "qwen3-4b-dspark"}:
        raise ValueError("Unknown DSpark replay profile.")
    if trainable not in {"all", "heads"}:
        raise ValueError("trainable must be all or heads")
    accumulation = settings.get("accumulation_steps", 1)
    if type(accumulation) is not int or not 1 <= accumulation <= 256:
        raise ValueError("accumulation_steps must be between 1 and 256")
    rate = settings.get("learning_rate", 1e-3 if profile == "tiny-cpu" else HEAD_LR)
    device = _device(profile, settings)
    teacher, tokenizer, draft, capture, wrapper = _models(
        profile, device, base_draft, settings
    )
    limit = min(settings.get("max_length", 4096), draft.config.max_position_embeddings)
    if limit < 4:
        raise ValueError("max_length must allow at least four tokens")
    if profile != "tiny-cpu" and settings.get("max_length", limit) > limit:
        raise ValueError("The replay budget exceeds the draft context length.")
    max_steps = settings.get("max_steps")
    caps = {
        "train": max_steps * accumulation if max_steps is not None else None,
        "eval": settings.get("max_eval_steps", settings.get("max_steps")),
    }
    if profile != "tiny-cpu":
        _check_space(staged.parent, draft)
    save_hf_draft(draft, staged / "baseline")
    if profile == "tiny-cpu":
        teacher.save_pretrained(staged / "target")
        tokenizer.save_pretrained(staged / "target")
    optimizer, trainable_params = _optimizer(draft, trainable, rate)
    backend = _ReplayBackend(wrapper, optimizer, trainable_params)
    step = _Step(
        capture,
        TrainerCore(build_step(wrapper), backend, accumulation_steps=accumulation),
    )
    metrics = _fit(groups, tokenizer, limit, caps, draft, step)
    save_hf_draft(draft.to(dtype=teacher.dtype), staged / "checkpoint", verify=True)
    if device == "mps" and profile != "tiny-cpu":
        check_head_update(staged, step.updates, rate)
    return {
        "metrics": metrics,
        "max_length": limit,
        "device": device,
        "dtype": str(teacher.dtype),
        "max_steps": max_steps,
        "accumulation_steps": accumulation,
        "learning_rate": rate,
        "max_eval_steps": caps["eval"],
        "num_anchors": wrapper.num_anchors,
        "trainable": trainable,
        "trainable_parameters": sum(p.numel() for p in trainable_params),
    }
