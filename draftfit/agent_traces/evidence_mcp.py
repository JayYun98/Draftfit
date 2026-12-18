"""A one-shot, stdio-only MCP tool for the isolated Codex read profile."""

import json
import sys
from pathlib import Path

TOOL = {
    "name": "read_evidence",
    "description": "Read the provided text in evidence.txt",
    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    "annotations": {
        "readOnlyHint": True,
        "destructiveHint": False,
        "openWorldHint": False,
    },
}


def serve(text, stream, output):
    used = False
    for line in stream:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        response = {"jsonrpc": "2.0", "id": msg["id"]}
        method = msg["method"]
        params = msg.get("params", {})
        if method == "initialize":
            response["result"] = dict(
                protocolVersion=params["protocolVersion"],
                serverInfo={"name": "evidence", "version": "1.0"},
                capabilities={"tools": {}},
            )
        elif method == "tools/list":
            response["result"] = {"tools": [TOOL]}
        elif method == "ping":
            response["result"] = {}
        elif method != "tools/call":
            response["error"] = {"code": -32601, "message": "Unknown method"}
        elif (
            used
            or params.get("name") != TOOL["name"]
            or params.get("arguments", {}) != {}
        ):
            response["error"] = {
                "code": -32602,
                "message": "Expected one read without arguments",
            }
        else:
            response["result"] = {"content": [{"type": "text", "text": text}]}
            used = True
        print(json.dumps(response), file=output, flush=True)


if __name__ == "__main__":
    serve(
        Path(__file__).with_name("evidence.txt").read_text(encoding="utf8"),
        sys.stdin,
        sys.stdout,
    )
