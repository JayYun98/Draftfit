"""Reconstruct one Codex rollout, tracking which prefixes are still usable."""

from .invocation import identifier, make_call, normalize_message, skip
from .protocols import response_item

_CALLS = {"function_call", "custom_tool_call"}
_OUTPUTS = {"function_call_output", "custom_tool_call_output"}


def _response(events):
    result = {"role": "assistant", "content": ""}
    for _, item in events:
        if item["type"] in _CALLS:
            result.setdefault("tool_calls", []).extend(
                response_item(item)["tool_calls"]
            )
        else:
            content = normalize_message(item)["content"]
            if not isinstance(content, str):
                raise ValueError("unsupported assistant content")
            result["content"] += content
    return result


class _Turn:
    def __init__(self, session=None):
        self.session = self.trace = session
        self.prefix = []
        self.pending = []
        self.context = {}
        self.waiting = False
        self.usable = True

    def flush(self):
        if not self.pending:
            return
        pending, self.pending = self.pending, []
        line, first = pending[0]
        reply = _response(pending)
        if not self.usable:
            return
        for call in make_call(
            "codex",
            line,
            self.session,
            self.trace,
            first.get("id") or f"{self.session}:{line}",
            self.prefix,
            reply,
            "reconstructed",
            self.context,
        ):
            if (
                first["type"] == "message"
                and len(pending) > 1
                and all(item["type"] in _CALLS for _, item in pending[1:])
            ):
                call["provenance"]["leading_text_event"] = True
            yield call
        self.prefix.append(reply)

    def compact(self, line, payload):
        history = payload.get("replacement_history") or []
        self.prefix = [
            normalize_message(m) for m in history if m.get("type") == "message"
        ]
        self.usable = bool(self.prefix) and len(history) == len(self.prefix)
        if not self.usable:
            skip(
                line,
                "compaction replacement history unavailable; skipping dependent calls",
            )

    def item(self, line, item):
        if not self.session:
            raise ValueError("missing session header")
        kind = item["type"]
        if kind == "reasoning" or (not self.usable and kind != "additional_tools"):
            return
        if kind in _CALLS or kind in _OUTPUTS:
            try:
                item = {**item, "call_id": identifier(item.get("call_id"))}
            except ValueError:
                if kind in _OUTPUTS:
                    yield from self.flush()
                self.pending.clear()
                self.usable = self.waiting = False
                skip(line, "missing tool call linkage; skipping dependent calls")
                return
        if kind in _CALLS or (kind == "message" and item["role"] == "assistant"):
            self.waiting = False
            self.pending.append((line, item))
            if kind == "message" and item.get("phase") == "final_answer":
                yield from self.flush()
            return
        yield from self.flush()
        if kind == "message" or kind in _OUTPUTS:
            self.waiting = True
            self.prefix.append(
                normalize_message(item if kind == "message" else response_item(item))
            )
        elif kind == "additional_tools":
            self.context["tools"] = [*self.context.get("tools", []), *item["tools"]]
        else:
            self.usable = False
            skip(line, "unsupported response item; skipping dependent calls")


def codex(rows, _path):
    turn = _Turn()
    for line, row in rows:
        kind, payload = row["type"], row["payload"]
        if kind == "response_item":
            yield from turn.item(line, payload)
        elif kind == "event_msg":
            if payload.get("type") in {"task_complete", "turn_complete"}:
                yield from turn.flush()
            elif payload.get("type") == "turn_aborted" and turn.pending:
                skip(line, "aborted assistant output")
                turn.pending.clear()
        elif kind in {"session_meta", "turn_context", "compacted"}:
            yield from turn.flush()
            if kind == "session_meta":
                turn = _Turn(identifier(payload["id"]))
                base = payload.get("base_instructions") or {}
                if base.get("text"):
                    turn.prefix.append({"role": "system", "content": base["text"]})
            elif kind == "turn_context":
                turn.context.update(payload)
                turn.trace = payload.get("turn_id") or turn.session
            else:
                turn.compact(line, payload)
    yield from turn.flush()
    if turn.waiting:
        skip(line, "no assistant output at end of transcript")
