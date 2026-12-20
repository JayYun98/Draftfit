"""One local greedy request at a time. The HTTP adapter owns transport and capture."""

from __future__ import annotations

import json
from dataclasses import dataclass
from secrets import token_hex
from time import perf_counter

from draftfit.artifacts import encode
from draftfit.data.qwen3_4b import TARGET

from .functions import definitions, proposal
from .invocation import messages_for
from .native import completion_evidence
from .protocols import prefix_for
from .replies import Answer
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
    def __init__(self, session, info):
        self.session = session
        self.info = info
        self.tokenizer = session.tokenizer
        self.max_tokens = info["max_tokens"]
        self.max_prompt = info["max_prompt"]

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
        if len(ids) > self.max_prompt:
            raise ValueError("Request exceeds the local context budget.")
        return budget

    def generate(self, client, request, *, tools=False):
        started = perf_counter()
        if request.get("n", 1) != 1 or request.get("tool_choice") == "required":
            raise ValueError("Only one text completion is supported.")
        prompt = model_input(client, request, tools=tools)
        ids = prompt_ids(prompt, self.tokenizer)
        budget = self._budget(request, ids)
        tokens, rounds, seconds, stopped = self.session.generate(ids, budget)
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
