"""HTTP requests accepted by the local agent gateway and the draft service."""

import json

from .protocols import require
from .spool import MAX_BATCH


def local_request(handler):
    hosts = handler.headers.get_all("Host", [])
    port = handler.server.server_port
    return (
        not handler.headers.get_all("Origin")
        and len(hosts) == 1
        and hosts[0] in (f"127.0.0.1:{port}", f"localhost:{port}")
    )


def read_request(handler):
    headers = handler.headers
    lengths = headers.get_all("Content-Length", [])
    if (
        len(lengths) != 1
        or not lengths[0].isascii()
        or not lengths[0].isdecimal()
        or headers.get_all("Transfer-Encoding")
        or len(headers.get_all("Content-Type", [])) != 1
        or headers.get_content_type() != "application/json"
        or headers.get_all("Content-Encoding", ["identity"]) != ["identity"]
    ):
        raise ValueError("Expected fixed-length uncompressed JSON.")
    length = int(lengths[0])
    if not 0 < length <= MAX_BATCH:
        raise ValueError("Request exceeds the supported size.")
    raw = handler.rfile.read(length)
    if len(raw) != length:
        raise ValueError("Incomplete request body.")
    request = json.loads(raw)
    if (
        not isinstance(request, dict)
        or not isinstance(request.get("model"), str)
        or not request["model"]
        or type(request.get("stream", False)) is not bool
    ):
        raise ValueError("Expected one model request.")
    return raw, request


def frames(response):
    total = 0
    frame = bytearray()
    while True:
        line = response.readline(MAX_BATCH - total + 1)
        total += len(line)
        require(total <= MAX_BATCH)
        if not line:
            require(not frame)
            return
        frame.extend(line)
        if line in (b"\r\n", b"\n"):
            data = [
                s[5:].removeprefix(b" ")
                for s in frame.splitlines()
                if s.startswith(b"data:")
            ]
            yield bytes(frame), b"\n".join(data)
            frame.clear()
