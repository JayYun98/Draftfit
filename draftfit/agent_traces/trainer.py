"""Train a DSpark checkpoint from a reviewed batch of complete agent calls."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from draftfit.algorithms.common.dflash_family_model import OnlineDSparkModel
from draftfit.assets import _root
from draftfit.modeling.draft.dspark import DSparkDraftModel
from draftfit.offline_capture.transformers import OfflineTransformersCapture

from .lineage import split_call_sessions
from .tokenization import prompt_agreement, tokenize_call

TARGET = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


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
    tokenizer = AutoTokenizer.from_pretrained(target, revision=revision)
    teacher = Qwen3ForCausalLM.from_pretrained(
        target,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    config = Qwen3Config.from_json_file(str(_root() / "configs/qwen3-4b-dspark.json"))
    return teacher, tokenizer, config


def session_split(sessions, previous=None):
    """Seed missing partitions once; only unseen sessions may receive a new role."""
    active = set(sessions)
    if len(active) < 2:
        raise ValueError("at least two independent sessions are required")
    history = {name: set(ids) for name, ids in (previous or {}).items()}
    names = ("train", "eval", "test")
    if set(history) - set(names):
        raise ValueError("unknown session partition")
    for name in names:
        history.setdefault(name, set())
    known = set.union(*history.values())
    if len(known) != sum(map(len, history.values())):
        raise ValueError("overlapping previous session partitions")
    unseen = sorted(active - known, key=lambda s: hashlib.sha256(s.encode()).digest())
    for name in names[: 3 if len(active) >= 3 else 2]:
        if not active & history[name] and unseen:
            history[name].add(unseen.pop())
    quota = max(1, len(active) // 10)
    for name in ("eval", "test") if len(active) >= 3 else ("eval",):
        need = quota - len(active & history[name])
        for _ in range(min(need, len(unseen))):
            history[name].add(unseen.pop())
    history["train"].update(unseen)
    split = {name: sorted(ids & active) for name, ids in history.items()}
    if not split["train"] or not split["eval"]:
        raise ValueError(
            "need new independent sessions to restore a missing train/eval partition"
        )
    return split, {name: sorted(ids) for name, ids in history.items()}


def train_batch(
    calls: list[dict],
    recipe: str,
    output: Path,
    *,
    previous_split=None,
    lineage_calls=None,
) -> dict:
    """Return checkpoint path, metrics, replay fidelity counts and session split.

    tiny-cpu uses a seeded random teacher. qwen3-4b-dspark uses pinned Qwen3
    weights and one BF16 CUDA or MPS device. Both perform one pass over training calls.
    Losses are per-call means on the corresponding partition.
    """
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
    split, assignment_history = split_call_sessions(
        calls if lineage_calls is None else lineage_calls,
        previous_split,
        session_split,
        eligible_sessions=(
            {c["session_id"] for c in calls} if lineage_calls is not None else None
        ),
    )
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("training output must be new or empty")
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
    for key in ("max_steps", "max_eval_steps", "max_length", "num_anchors"):
        if key in settings and (type(settings[key]) is not int or settings[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    trainable = settings.get("trainable", "all")
    if trainable not in {"all", "heads"}:
        raise ValueError("trainable must be all or heads")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(29)
        teacher, tokenizer, config = (
            _tiny_models() if profile == "tiny-cpu" else _production_models(device)
        )
        if profile == "tiny-cpu" and device != "cpu":
            teacher.to(device=device, dtype=torch.bfloat16)
        draft = DSparkDraftModel(config).to(device=teacher.device, dtype=teacher.dtype)
    if base_draft is not None:
        from draftfit.training.model_loading import (
            load_draft_config_source,
            warm_start_draft_model,
        )

        source_config = load_draft_config_source(str(base_draft))
        if (
            source_config.architectures != config.architectures
            or source_config.block_size != config.block_size
            or source_config.dflash_config.get("target_layer_ids")
            != draft.target_layer_ids
            or source_config.dflash_config.get("mask_token_id") != draft.mask_token_id
        ):
            raise ValueError(
                "base draft uses a different DSpark architecture or capture layout"
            )
        if profile == "qwen3-4b-dspark":
            config.speculators_target_model_path = TARGET
            config.speculators_target_revision = REVISION
        warm_start_draft_model(
            draft, str(base_draft), draft_config=config, strategy="dspark"
        )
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
    )
    limit = min(settings.get("max_length", 4096), config.max_position_embeddings)
    if limit < 4:
        raise ValueError("max_length must allow at least four tokens")
    caps = {
        "train": settings.get("max_steps"),
        "eval": settings.get("max_eval_steps", settings.get("max_steps")),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "training"
        draft.save_pretrained(staged / "baseline")
        if profile == "tiny-cpu":
            teacher.save_pretrained(staged / "target")
            tokenizer.save_pretrained(staged / "target")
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
            trainable_params, lr=1e-3 if profile == "tiny-cpu" else 1e-4
        )

        metrics = {"optimizer_steps": 0}
        diagnostics = []
        for name in ("train", "eval"):
            session_ids = split[name]
            train = name == "train"
            draft.train(train)
            losses = []
            step_count = 0
            partition = set(session_ids)
            for call in calls:
                if caps[name] and step_count >= caps[name]:
                    break
                if call["session_id"] not in partition:
                    continue
                replay = tokenize_call(call, tokenizer, limit)
                original = call.get("original_input_ids", call.get("input_ids"))
                diag = {
                    k: call[k]
                    for k in ("session_id", "trace_id", "call_id", "fidelity")
                }
                diag.update(
                    prompt_tokens=replay.prompt_length,
                    response_tokens=len(replay.ids) - replay.prompt_length,
                    original_input_diff=prompt_agreement(
                        replay.ids[: replay.prompt_length], original
                    ),
                    source_template_matches=(
                        call.get("chat_template", call.get("template"))
                        == tokenizer.chat_template
                        if "chat_template" in call or "template" in call
                        else None
                    ),
                )
                windows = []
                observed_response_tokens = 0
                for window in replay.windows(limit):
                    if caps[name] and step_count >= caps[name]:
                        break
                    observed_response_tokens += (
                        len(window.ids) - window.prompt_length - bool(windows)
                    )
                    if not windows:
                        diag["dropped_prompt_tokens"] = (
                            replay.prompt_length - window.prompt_length
                        )
                    ids = torch.tensor([window.ids], device=teacher.device)
                    features = capture.capture(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        loss_mask=torch.tensor(
                            [window.loss_mask], device=teacher.device
                        ),
                    )
                    with (
                        torch.set_grad_enabled(train),
                        torch.autocast(
                            teacher.device.type,
                            dtype=torch.bfloat16,
                            enabled=teacher.device.type != "cpu",
                        ),
                    ):
                        loss, _, _ = wrapper(
                            input_ids=ids,
                            loss_mask=features.loss_mask,
                            hidden_states=features.hidden_states,
                            target_last_hidden_states=features.last_hidden_states,
                        )
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite DSpark loss")
                        if train:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(
                                trainable_params, 1.0, error_if_nonfinite=True
                            )
                            optimizer.step()
                            metrics["optimizer_steps"] += 1
                    step_count += 1
                    windows.append(float(loss.detach()))
                diag["windows"] = len(windows)
                diag["processed_response_tokens"] = observed_response_tokens
                diagnostics.append(diag)
                losses.append(sum(windows) / len(windows))
            metrics[name + "_windows"] = step_count
            metrics[name + "_calls"] = len(losses)
            metrics[name + "_loss"] = sum(losses) / len(losses)
        draft.to(dtype=teacher.dtype).save_pretrained(staged / "checkpoint")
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
        (staged / "session-split.json").write_text(json.dumps(assignment_history))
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
        "split": split,
        "max_length": limit,
        "device": device,
        "dtype": str(teacher.dtype),
        "max_steps": caps["train"],
        "max_eval_steps": caps["eval"],
        "num_anchors": wrapper.num_anchors,
        "trainable": trainable,
        "trainable_parameters": sum(p.numel() for p in trainable_params),
        "split_history": str(output / "session-split.json"),
        "replay_fidelity": "template_reconstructed",
        "replay": diagnostics,
        "source_fidelity": dict(Counter(c["fidelity"] for c in calls)),
    }
