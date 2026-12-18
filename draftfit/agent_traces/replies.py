"""Encode one committed greedy answer for the three supported client protocols."""

import json
from dataclasses import dataclass
from secrets import token_hex
from time import time

from .protocols import CHAT, MESSAGES, RESPONSES
from .spool import encode


@dataclass(frozen=True)
class Answer:
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    stopped: bool
    tool: dict | None = None

    @property
    def usage(self):
        return {
            "input_tokens": self.prompt_tokens,
            "output_tokens": self.completion_tokens,
        }

    def message(self):
        msg = {"role": "assistant", "content": self.text}
        if self.tool:
            msg.update(content="", tool_calls=[self.tool])
        return msg


def _chat(answer, stream):
    base = dict(id="chatcmpl-" + token_hex(12), model=answer.model, created=int(time()))
    msg = answer.message()
    stop = "stop" if answer.stopped else "length"
    if answer.tool:
        stop = "tool_calls"
        if stream:
            msg["tool_calls"] = [dict(index=0, **answer.tool)]
    if not stream:
        return dict(
            **base,
            object="chat.completion",
            choices=[dict(index=0, message=msg, finish_reason=stop)],
            usage=dict(
                prompt_tokens=answer.prompt_tokens,
                completion_tokens=answer.completion_tokens,
                total_tokens=answer.prompt_tokens + answer.completion_tokens,
            ),
        )
    return [
        (
            None,
            dict(
                **base,
                object="chat.completion.chunk",
                choices=[dict(index=0, delta=delta, finish_reason=reason)],
            ),
        )
        for delta, reason in [(msg, None), ({}, stop)]
    ] + [(None, "[DONE]")]


def _messages(answer, stream):
    msg = dict(
        id="msg_" + token_hex(12),
        type="message",
        role="assistant",
        model=answer.model,
        content=[],
        stop_reason=None,
        stop_sequence=None,
        usage=answer.usage,
    )
    if answer.tool:
        fn = answer.tool["function"]
        start = dict(type="tool_use", id=answer.tool["id"], name=fn["name"], input={})
        delta = dict(type="input_json_delta", partial_json=fn["arguments"])
        block = {**start, "input": json.loads(fn["arguments"])}
        stop = "tool_use"
    else:
        start = dict(type="text", text="")
        delta = dict(type="text_delta", text=answer.text)
        block = dict(type="text", text=answer.text)
        stop = "end_turn" if answer.stopped else "max_tokens"
    if not stream:
        return {**msg, "content": [block], "stop_reason": stop}
    return [
        (
            "message_start",
            {"message": {**msg, "usage": {**answer.usage, "output_tokens": 0}}},
        ),
        ("content_block_start", dict(index=0, content_block=start)),
        ("content_block_delta", dict(index=0, delta=delta)),
        ("content_block_stop", {"index": 0}),
        (
            "message_delta",
            dict(
                delta=dict(stop_reason=stop, stop_sequence=None),
                usage={"output_tokens": answer.completion_tokens},
            ),
        ),
        ("message_stop", {}),
    ]


def _response_item(answer, status):
    if answer.tool:
        function = dict(answer.tool["function"])
        if "." in function["name"]:
            function["namespace"], function["name"] = function["name"].split(".", 1)
        return dict(
            id="fc_" + token_hex(12),
            type="function_call",
            call_id=answer.tool["id"],
            status=status,
            **function,
        )
    part = dict(type="output_text", text=answer.text, annotations=[])
    return dict(
        id="msg_" + token_hex(12),
        type="message",
        role="assistant",
        phase="final_answer",
        status=status,
        content=[part],
    )


def _item_events(response, item):
    pos = dict(output_index=0, item_id=item["id"], response_id=response["id"])
    if item["type"] == "function_call":
        partial = {**item, "status": "in_progress", "arguments": ""}
        return [
            ("response.output_item.added", dict(output_index=0, item=partial)),
            (
                "response.function_call_arguments.delta",
                dict(**pos, delta=item["arguments"]),
            ),
            (
                "response.function_call_arguments.done",
                dict(**pos, name=item["name"], arguments=item["arguments"]),
            ),
        ]
    pos["content_index"] = 0
    part = item["content"][0]
    partial = {**item, "content": [], "status": "in_progress"}
    return [
        ("response.output_item.added", dict(output_index=0, item=partial)),
        ("response.content_part.added", dict(**pos, part={**part, "text": ""})),
        ("response.output_text.delta", dict(**pos, delta=part["text"])),
        ("response.output_text.done", dict(**pos, text=part["text"])),
        ("response.content_part.done", dict(**pos, part=part)),
    ]


def _responses(answer, stream):
    status = "completed" if answer.stopped else "incomplete"
    item = _response_item(answer, status)
    response = dict(
        id="resp_" + token_hex(12),
        object="response",
        created_at=int(time()),
        model=answer.model,
        status=status,
        output=[item],
        usage={**answer.usage, "total_tokens": sum(answer.usage.values())},
    )
    if not answer.stopped:
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    if not stream:
        return response
    start = {**response, "status": "in_progress", "output": [], "usage": None}
    events = [
        ("response.created", dict(response=start)),
        *_item_events(response, item),
        ("response.output_item.done", dict(output_index=0, item=item)),
        ("response." + status, dict(response=response)),
    ]
    return [
        (name, {**data, "sequence_number": n}) for n, (name, data) in enumerate(events)
    ]


def response_body(route, answer, stream):
    payload = {CHAT: _chat, MESSAGES: _messages, RESPONSES: _responses}[route](
        answer, stream
    )
    if not stream:
        return "application/json", encode(payload)
    frames = bytearray()
    for name, data in payload:
        if name:
            frames.extend(f"event: {name}\n".encode())
            data = dict(type=name, **data)
        frames.extend(
            b"data: "
            + (data.encode() if isinstance(data, str) else encode(data))
            + b"\n\n"
        )
    return "text/event-stream", bytes(frames)
