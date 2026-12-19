"""Map client protocols to self-contained model inputs and completed responses."""

import json

from .functions import qualified_name

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
ROUTES = {
    "pi": CHAT,
    "hermes": CHAT,
    "opencode": CHAT,
    "codex": RESPONSES,
    "claude": MESSAGES,
}


def require(condition):
    if not condition:
        raise ValueError("unpairable generation")


def response_item(item):
    kind = item.get("type", "message")
    if kind == "message":
        return {"role": item["role"], "content": item["content"]}
    if kind in ("function_call", "custom_tool_call"):
        name = item["name"]
        if item.get("namespace") is not None:
            name = qualified_name(item["namespace"], name)
        typ, arg = (
            ("function", "arguments")
            if kind == "function_call"
            else ("custom", "input")
        )
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": typ,
                    "id": item["call_id"],
                    typ: {"name": name, arg: item[arg]},
                }
            ],
        }
    if kind in ("function_call_output", "custom_tool_call_output"):
        return {
            "role": "tool",
            "tool_call_id": item["call_id"],
            "content": item["output"],
        }
    if kind == "reasoning":
        return {"role": "assistant", "reasoning_details": [item], "content": ""}
    raise ValueError("unsupported response item")


def prefix_for(client, request):
    if ROUTES[client] == RESPONSES:
        require(
            not request.get("previous_response_id") and not request.get("conversation")
        )
        items = request["input"]
        prefix = (
            [{"role": "user", "content": items}]
            if isinstance(items, str)
            else [response_item(i) for i in items]
        )
        system = request.get("instructions")
    else:
        prefix = list(request["messages"])
        system = request.get("system")
    require(prefix)
    return ([{"role": "system", "content": system}] if system else []) + prefix


def reply_for(client, obj):
    if ROUTES[client] == RESPONSES:
        require(obj["status"] == "completed")
        parts = [response_item(i) for i in obj["output"]]
        reply = {"role": "assistant", "content": []}
        for p in parts:
            require(p["role"] == "assistant")
            if isinstance(p["content"], list):
                reply["content"].extend(p["content"])
            elif p["content"]:
                reply["content"].append({"type": "text", "text": p["content"]})
            for key in ("tool_calls", "reasoning_details"):
                if key in p:
                    reply.setdefault(key, []).extend(p[key])
        if not reply["content"]:
            reply["content"] = ""
        return reply
    if ROUTES[client] == MESSAGES:
        require(obj["stop_reason"] in ("end_turn", "stop_sequence", "tool_use"))
        return obj
    (choice,) = obj["choices"]
    require(choice["finish_reason"] in ("stop", "tool_calls"))
    return choice["message"]


class Stream:
    """Reduce provider events; a protocol terminal is required before publication."""

    def __init__(self, client):
        self.client = client
        self.message = {"role": "assistant", "content": ""}
        self.calls = {}
        self.finished = False
        self.started = False
        self.active_block = None
        self.fragments = 0
        self.evidence = {}
        self.items = {}

    def event(self, data):
        self.fragments += 1
        require(self.fragments <= 16384)
        if ROUTES[self.client] == CHAT and data == b"[DONE]":
            require(self.finished)
            if self.calls:
                self.message["tool_calls"] = list(self.calls.values())
            return self.message
        obj = json.loads(data)
        require("error" not in obj)
        for record in (obj, obj.get("response"), obj.get("message")):
            if isinstance(record, dict):
                for field in (
                    "original_input_ids",
                    "input_ids",
                    "chat_template_kwargs",
                    "template_kwargs",
                ):
                    if field in record:
                        self.evidence[field] = record[field]
        if ROUTES[self.client] == RESPONSES:
            return self._responses(obj, obj.get("type"))
        if ROUTES[self.client] == MESSAGES:
            return self._messages(obj, obj.get("type"))
        return self._chat(obj)

    def _responses(self, obj, kind):
        require(kind not in ("error", "response.failed", "response.incomplete"))
        if kind == "response.output_item.done":
            idx = obj["output_index"]
            require(idx not in self.items)
            self.items[idx] = obj["item"]
        if kind == "response.completed":
            final = obj["response"]
            if not final.get("output") and self.items:
                final["output"] = [self.items[i] for i in range(len(self.items))]
            return reply_for(self.client, final)

    def _messages(self, obj, kind):
        if kind == "message_start":
            require(not self.started)
            self.started = True
            self.message = obj["message"]
        elif kind == "content_block_start":
            require(
                self.started
                and self.active_block is None
                and obj["index"] == len(self.message["content"])
            )
            self.active_block = obj["index"]
            self.message["content"].append(obj["content_block"])
        elif kind == "content_block_delta":
            idx, delta = obj["index"], obj["delta"]
            require(idx == self.active_block)
            block = self.message["content"][idx]
            key = {
                "thinking_delta": "thinking",
                "text_delta": "text",
                "signature_delta": "signature",
                "input_json_delta": "partial_json",
            }[delta["type"]]
            if key == "partial_json":
                self.calls.setdefault(idx, []).append(delta[key])
            else:
                block[key] = block.get(key, "") + delta[key]
        elif kind == "content_block_stop":
            idx = obj["index"]
            require(self.active_block == idx)
            self.active_block = None
            if idx in self.calls:
                self.message["content"][idx]["input"] = json.loads(
                    "".join(self.calls.pop(idx))
                )
        elif kind == "message_delta":
            self.message.update(obj["delta"])
            self.finished = bool(self.message.get("stop_reason"))
        elif kind == "message_stop":
            require(self.started and self.active_block is None and not self.calls)
            return reply_for(self.client, self.message)
        else:
            require(kind == "ping")

    def _chat(self, obj):
        for choice in obj["choices"]:
            require(choice["index"] == 0 and not self.finished)
            delta = choice["delta"]
            for key in ("content", "reasoning_content"):
                if delta.get(key):
                    self.message[key] = self.message.get(key, "") + delta[key]
            for tc in delta.get("tool_calls") or []:
                call = self.calls.setdefault(
                    tc["index"],
                    {"type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    call["id"] = tc["id"]
                for k, v in tc.get("function", {}).items():
                    if v is not None:
                        call["function"][k] += v
            if choice["finish_reason"] is not None:
                require(choice["finish_reason"] in ("stop", "tool_calls"))
                self.finished = True
