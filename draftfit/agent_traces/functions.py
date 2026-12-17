"""Map one Qwen function proposal to a declared tool. Never execute it."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .storage import encode

_NAME = re.compile(r"[a-zA-Z0-9_-]{1,128}")


@dataclass(frozen=True)
class Proposal:
    name: str
    arguments: dict

    def as_call(self, call_id):
        return {
            "type": "function",
            "id": call_id,
            "function": {"name": self.name, "arguments": encode(self.arguments)},
        }


def _definition(spec):
    if spec.get("type", "function") != "function" and not (
        spec.get("type") == "custom" and "input_schema" in spec
    ):
        raise ValueError("Expected a function tool.")
    tool = spec.get("function", spec)
    name = tool["name"]
    params = tool.get(
        "parameters", tool.get("input_schema", {"type": "object", "properties": {}})
    )
    if (
        not isinstance(name, str)
        or not _NAME.fullmatch(name)
        or not isinstance(params, dict)
        or params.get("type", "object") != "object"
    ):
        raise ValueError("Expected a named function with object arguments.")
    fn = dict(name=name, parameters=params)
    if "description" in tool:
        fn["description"] = tool["description"]
    return {"type": "function", "function": fn}


def definitions(request):
    """Only auto and disabled tools are supported. Preserve the order of the functions."""
    choice = request.get("tool_choice", "auto")
    if isinstance(choice, dict):
        choice = choice.get("type")
    if choice == "none":
        return []
    if choice not in ("auto", None):
        raise ValueError("Only automatic function selection is supported.")
    specs = request.get("tools") or []
    if not isinstance(specs, list) or len(specs) > 128:
        raise ValueError("Expected at most 128 function definitions.")
    tools = [_definition(spec) for spec in specs]
    if len({t["function"]["name"] for t in tools}) != len(tools):
        raise ValueError("Duplicate tool name.")
    return tools


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate function field.")
    return obj


def proposal(text, tools):
    """A call must occupy the entire output, with exactly one JSON object."""
    if not tools or ("<tool_call>" not in text and "</tool_call>" not in text):
        return None
    match = re.fullmatch(r"\s*<tool_call>(.*?)</tool_call>\s*", text, re.DOTALL)
    if match is None:
        raise ValueError("Expected one complete function call.")
    body = json.loads(match[1], object_pairs_hook=_unique)
    if not isinstance(body, dict) or set(body) != {"name", "arguments"}:
        raise ValueError("Expected a function name and arguments.")
    name, args = body["name"], body["arguments"]
    if name not in [t["function"]["name"] for t in tools] or not isinstance(args, dict):
        raise ValueError("Undeclared function or invalid arguments.")
    encode(args)  # Reject non-finite numbers before any response is published.
    return Proposal(name, args)
