"""One local greedy request at a time. The HTTP adapter owns transport and capture."""

from __future__ import annotations

import json
from dataclasses import dataclass
from secrets import token_hex
from time import perf_counter

from .artifacts import load_draft, load_target
from .decoder import configure_reference, decode, verifier_mode
from .functions import definitions, proposal
from .invocation import messages_for
from .native import completion_evidence
from .protocols import prefix_for
from .receipts import serving_artifact
from .recipes import TARGET
from .replies import Answer
from .storage import encode
from .tokenization import prompt_ids


@dataclass(frozen=True)
class Generation:
    answer: Answer
    prompt: dict
    evidence: dict
    stats: dict


def model_input(client, request, *, tools=False):
    messages = [msg for raw in prefix_for(client, request) for msg in messages_for(raw)]
    if not messages or any(isinstance(msg.get("content"), list) for msg in messages):
        raise ValueError("Use a self-contained text request.")
    prompt = {
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        if specs := definitions(request, namespaces=client == "codex"):
            prompt["tools"] = specs
    elif request.get("tool_choice", "auto") not in (
        "auto",
        "none",
        None,
        {"type": "auto"},
        {"type": "none"},
    ):
        raise ValueError("Text-only requests cannot require a tool.")
    # A live prompt and its persisted snapshot must render schema keys in the same order.
    return json.loads(encode(prompt))


class Engine:
    def __init__(
        self, batch, arm, device, max_tokens, max_prompt, *, bundle=None, expected=None
    ):
        configure_reference(device)
        training, path, sha = serving_artifact(
            batch, arm, bundle=bundle, expected=expected
        )
        self.target, self.tokenizer = load_target(training, device)
        self.draft = load_draft(path, self.target.dtype).to(device) if path else None
        self.max_tokens = max_tokens
        self.max_prompt = max_prompt
        self.info = {
            "model": (
                "draftfit-tiny" if training.get("profile") == "tiny-cpu" else TARGET
            ),
            "revision": training["target_revision"],
            "arm": arm,
            "draft_sha256": sha,
            "device": device,
            "verification": verifier_mode(device),
            "max_tokens": max_tokens,
            "max_prompt": max_prompt,
            "mode": "greedy-text",
        }
        eos = self.target.generation_config.eos_token_id
        self.stops = set(eos if isinstance(eos, list) else [eos]) | {
            self.tokenizer.eos_token_id
        }
        self.stops.discard(None)

    def _budget(self, request, ids):
        requested = next(
            (
                request[key]
                for key in ("max_output_tokens", "max_completion_tokens", "max_tokens")
                if request.get(key) is not None
            ),
            self.max_tokens,
        )
        if type(requested) is not int or requested < 1:
            raise ValueError("Expected a positive token budget.")
        budget = min(requested, self.max_tokens)
        limit = self.target.config.max_position_embeddings
        if self.draft is not None:
            limit = (
                min(limit, self.draft.config.max_position_embeddings)
                - self.draft.block_size
                + 2
            )
        if not ids or len(ids) > self.max_prompt or len(ids) + budget > limit:
            raise ValueError("Request exceeds the local context budget.")
        return budget

    def generate(self, client, request, *, tools=False):
        started = perf_counter()
        if request.get("n", 1) != 1 or request.get("tool_choice") == "required":
            raise ValueError("Only one text completion is supported.")
        prompt = model_input(client, request, tools=tools)
        ids = prompt_ids(prompt, self.tokenizer)
        budget = self._budget(request, ids)
        tokens, rounds, seconds = decode(
            self.target, self.draft, ids, budget, stops=self.stops
        )
        stopped = tokens[-1] in self.stops
        visible = tokens[:-1] if stopped else tokens
        text = self.tokenizer.decode(
            visible, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        function = proposal(text, prompt.get("tools")) if stopped else None
        call = function.as_call("call_" + token_hex(12)) if function else None
        answer = Answer(request["model"], text, len(ids), len(tokens), stopped, call)
        stats = {
            "input_tokens": len(ids),
            "output_tokens": len(tokens),
            "draft_rounds": len(rounds),
            "accepted_tokens": sum(rounds),
            "elapsed_seconds": perf_counter() - started,
            "decode_seconds": seconds,
            "finish": "stop" if stopped else "length",
        }
        evidence = {"original_input_ids": ids}
        if stopped and text and self.info["model"] == TARGET:
            evidence["native_completion"] = completion_evidence(self.tokenizer, tokens)
        return Generation(answer, prompt, evidence, stats)
