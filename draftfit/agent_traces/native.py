"""Validate per-invocation token evidence for the pinned Qwen teacher."""

from __future__ import annotations

import hashlib

from draftfit.data.qwen3_4b import REVISION, TARGET

from .functions import proposal


def template_digest(tokenizer):
    return hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()


def completion_evidence(tokenizer, tokens):
    return {
        "version": 1,
        "target": TARGET,
        "revision": REVISION,
        "template_sha256": template_digest(tokenizer),
        "ids": tokens,
    }


def validate_evidence(evidence):
    if not isinstance(evidence, dict) or set(evidence) != {
        "version",
        "target",
        "revision",
        "template_sha256",
        "ids",
    }:
        raise ValueError("Incomplete native token evidence.")
    ids = evidence["ids"]
    if (
        type(evidence["version"]) is not int
        or evidence["version"] != 1
        or evidence["target"] != TARGET
        or evidence["revision"] != REVISION
        or not isinstance(evidence["template_sha256"], str)
        or not isinstance(ids, list)
        or not 2 <= len(ids) <= 32768
        or not all(type(t) is int and 0 <= t <= 2147483647 for t in ids)
    ):
        raise ValueError(
            "Expected a pinned Qwen3-4B completion with at least two tokens."
        )


def verified_completion(call, prompt, tokenizer):
    evidence = call["native_completion"]
    validate_evidence(evidence)
    if call.get("model") != TARGET or evidence["template_sha256"] != template_digest(
        tokenizer
    ):
        raise ValueError(
            "The captured target or template differs from the training profile."
        )
    recorded = call.get("original_input_ids")
    if (
        not prompt
        or recorded != prompt
        or not all(type(token) is int for token in recorded)
    ):
        raise ValueError("The recorded prompt tokens differ from the training prompt.")
    ids = evidence["ids"]
    if any(token >= len(tokenizer) for token in ids):
        raise ValueError("Captured completion token is outside the target vocabulary.")
    stops = {tokenizer.eos_token_id, tokenizer.pad_token_id} - {None}
    if ids[-1] not in stops or stops.intersection(ids[:-1]):
        raise ValueError("A native completion must end at its first stop token.")
    text = tokenizer.decode(
        ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    response = call["response"]
    if response.get("reasoning_content") or call.get("response_boundary"):
        raise ValueError("Expected one completed native response.")
    function = proposal(text, call.get("tools"))
    if function:
        calls = response.get("tool_calls") or []
        if (
            response.get("content")
            or len(calls) != 1
            or not calls[0].get("id")
            or calls[0] != function.as_call(calls[0]["id"])
        ):
            raise ValueError("The native tool call differs from the recorded response.")
    elif response.get("tool_calls") or text != response.get("content"):
        raise ValueError("The native completion does not match the recorded response.")
    return ids
