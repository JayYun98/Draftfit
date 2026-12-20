"""Render a complete call once, then window it without dropping its response."""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from itertools import takewhile

from draftfit.data.qwen3_4b import NATIVE_LIMIT

from .native import verified_completion


@dataclass(frozen=True)
class Replay:
    ids: list[int]
    prompt_length: int

    @property
    def loss_mask(self):
        return [0] * self.prompt_length + [1] * (len(self.ids) - self.prompt_length)

    def windows(self, max_length):
        """Retain nearby context; one response token anchors each continuation."""
        if max_length < 4:
            raise ValueError("replay windows need at least four tokens")
        cursor = self.prompt_length
        while cursor < len(self.ids):
            first = cursor == self.prompt_length
            remaining = len(self.ids) - cursor
            count = min(
                remaining, max_length // 2 if remaining >= max_length else remaining
            )
            end = cursor + count
            start = max(0, end - max_length)
            yield Replay(self.ids[start:end], cursor - start - int(not first))
            cursor = end


def prompt_agreement(prompt, original):
    if original is None:
        return None
    if not isinstance(original, list) or not all(
        type(i) is int and i >= 0 for i in original
    ):
        raise ValueError("original input tokens must be a list of nonnegative integers")
    common = sum(
        1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(prompt, original))
    )
    return {
        "exact": prompt == original,
        "original_tokens": len(original),
        "replayed_tokens": len(prompt),
        "common_prefix_tokens": common,
        "first_difference": None if prompt == original else common,
    }


def _messages(message):
    from .invocation import normalize_blocks

    content = message.get("content")
    if isinstance(content, list):
        messages = list(normalize_blocks(message["role"], content))
    else:
        messages = [dict(message)]
    for msg in messages:
        if isinstance(msg.get("content"), list):
            raise TypeError("unsupported structured or multimodal content")
        if msg["role"] == "developer":
            msg["role"] = "system"
        if msg.get("tool_calls"):
            # Qwen's template expects function calls, including for Codex custom tools.
            msg["tool_calls"] = [
                (
                    {
                        "id": tool["id"],
                        "type": "function",
                        "function": {
                            "name": tool["custom"]["name"],
                            "arguments": {"input": tool["custom"]["input"]},
                        },
                    }
                    if tool.get("type") == "custom"
                    else tool
                )
                for tool in msg["tool_calls"]
            ]
    return messages


def _options(call, tokenizer):
    kwargs = call.get("chat_template_kwargs", call.get("template_kwargs", {}))
    if not isinstance(kwargs, dict):
        raise TypeError("expected a dict of template kwargs")
    # Only template variables can be supplied by a trace. Tokenization controls
    # such as truncation or a replacement chat template belong to the recipe.
    reserved = set(signature(tokenizer.apply_chat_template).parameters)
    if set(kwargs) & (reserved | {"tools", "messages", "kwargs"}):
        raise ValueError("template kwargs conflict with tokenizer controls")
    return dict(tokenize=True, return_dict=False, tools=call.get("tools"), **kwargs)


def _prefix(call):
    prefix = call["messages"]
    if not isinstance(prefix, list) or not prefix:
        raise ValueError("a nonempty message prefix is required")
    return [normalized for msg in prefix for normalized in _messages(msg)]


def prompt_ids(call, tokenizer):
    """Generation prompt only. Never access the recorded response."""
    return tokenizer.apply_chat_template(
        _prefix(call), add_generation_prompt=True, **_options(call, tokenizer)
    )


def tokenize_call(call, tokenizer, max_length):
    if max_length < 4:
        raise ValueError("replay windows need at least four tokens")
    response = call["response"]
    if response.get("role", "assistant") != "assistant":
        raise ValueError("response must be an assistant message")
    if not any(response.get(k) for k in ("content", "tool_calls", "reasoning_content")):
        raise ValueError("empty assistant response")
    prefix = _prefix(call)
    replies = _messages({"role": "assistant", **response})
    if len(replies) != 1 or replies[0]["role"] != "assistant":
        raise ValueError("expected one assistant response")
    options = _options(call, tokenizer)
    prompt = tokenizer.apply_chat_template(
        prefix, add_generation_prompt=True, **options
    )
    if "native_completion" in call:
        return Replay(
            prompt + verified_completion(call, prompt, tokenizer), len(prompt)
        )
    ids = tokenizer.apply_chat_template(
        prefix + replies,
        add_generation_prompt=False,
        **(
            {"continue_final_message": True}
            if call.get("response_boundary") == "before_tool"
            else {}
        ),
        **options,
    )
    if not prompt or ids[: len(prompt)] != prompt:
        raise ValueError("chat template does not preserve the generation prompt")
    if len(ids) - len(prompt) < 2:
        raise ValueError("DSpark requires two consecutive response tokens")
    return Replay(ids, len(prompt))


def validate_snapshot(calls, tokenizer, limit=NATIVE_LIMIT):
    """Measure exact calls and reject partial replays before allocating the teacher."""
    longest = prompt_tokens = completion_tokens = 0
    for index, call in enumerate(calls, 1):
        if "native_completion" not in call:
            raise ValueError(
                f"Call {index} lacks native tokens. Use a dedicated capture folder or a text recipe."
            )
        try:
            prompt = prompt_ids(call, tokenizer)
            completion = verified_completion(call, prompt, tokenizer)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"Native token check failed at call {index}.") from exc
        length = len(prompt) + len(completion)
        if length > limit:
            raise ValueError(
                f"Call {index} needs {length} tokens; native replay allows {limit}. "
                "Select shorter calls or use a windowed recipe."
            )
        longest = max(longest, length)
        prompt_tokens += len(prompt)
        completion_tokens += len(completion)
    return dict(
        max_length=limit,
        longest_call=longest,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
