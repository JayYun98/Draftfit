"""Pinned inputs for one CPU experiment. External code is supplied by the caller."""

import hashlib
import sys
from pathlib import Path
from types import ModuleType

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Qwen3Config

from draftfit.modeling.draft.dflash import DFlashDraftModel, extract_context_feature

TARGET = "1cfa9a7208912126459214e8b04321603b3df60c"
DRAFT = "b74e3a329c4d963783143b1e970d95b002be72bd"
AUTHOR = "68ca545434a6345edc6cd60b92ec7a0c0959ecaa"
PROMPT = [9707, 11, 1879, 374, 264, 1296, 30]
SHARDS = [
    "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
]


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def author_modules(directory):
    # Execute only the two verified source byte strings, never a local __init__.py.
    pkg = "_draftfit_pinned_cpa"
    sys.modules[pkg] = ModuleType(pkg)
    modules = []
    for name, expected in (
        (
            "selector_v2",
            "c2ef2a8d96a931e6aaf2cc37c5efef5c3a267c7da375c4b3dfd9fa0178c956c7",
        ),
        (
            "compiled_selector",
            "2024f2f22858ffb49747fbd3b9d71a8431ad9dcdc573ad61938b083db57d627c",
        ),
    ):
        path = directory / (name + ".py")
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"Wrong author source: {name}")
        module = ModuleType(f"{pkg}.{name}")
        module.__package__ = pkg
        sys.modules[module.__name__] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
        modules.append(module)
    return modules[0].unary_topk, modules[1].CompiledPrefixSelector


def capture(target_dir, draft_dir):
    files = {
        target_dir
        / "config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
        target_dir
        / "model.safetensors.index.json": "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2",
        draft_dir
        / "config.json": "2de97cdf48f429628074d229d024753f1ea02b575732983d6ed2bc882bbd63c8",
        draft_dir
        / "model.safetensors": "a21d0ffe5970c84e9a0710ccb12087d1a4bcbedf979e623476c92c9d005a9cd4",
    }
    for i, expected in enumerate(SHARDS, 1):
        files[target_dir / f"model-{i:05}-of-00003.safetensors"] = expected
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f"Wrong model file: {path.name}")

    # Supply the verified index explicitly through a clean directory so optional
    # files in a user's model snapshot cannot select a different checkpoint.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for path in files:
            if path.parent == target_dir:
                (Path(tmp) / path.name).symlink_to(path.resolve())
        target = (
            AutoModelForCausalLM.from_pretrained(
                tmp,
                dtype=torch.bfloat16,
                attn_implementation="eager",
                local_files_only=True,
                use_safetensors=True,
            )
            .eval()
            .requires_grad_(False)
        )
    cfg = Qwen3Config.from_json_file(draft_dir / "config.json")
    cfg._attn_implementation = "eager"
    draft = DFlashDraftModel(cfg).to(torch.bfloat16).eval().requires_grad_(False)
    draft.load_state_dict(load_file(draft_dir / "model.safetensors"), strict=True)
    ids = torch.tensor([PROMPT])
    out = target(ids, output_hidden_states=True, use_cache=False)
    anchor = out.logits[:, -1].argmax(-1)
    noise = torch.full((1, draft.block_size), draft.mask_token_id)
    noise[:, 0] = anchor
    embed = target.get_input_embeddings()
    hidden = draft(
        position_ids=torch.arange(ids.numel() + draft.block_size)[None],
        target_hidden=extract_context_feature(
            out.hidden_states, draft.target_layer_ids
        ),
        noise_embedding=embed(noise),
        use_cache=False,
        is_causal=False,
    )[:, 1:5].float()
    logits = torch.nn.functional.linear(
        hidden, target.get_output_embeddings().weight.float()
    )
    return hidden, logits, anchor, embed.weight.detach().float()
