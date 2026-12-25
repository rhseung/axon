"""LSP messages: a Content-Length header, then JSON."""

import json
from typing import IO

type Message = dict[str, object]


def read(stream: IO[bytes]) -> Message | None:
    """None at the end of the stream."""
    length = 0
    while line := stream.readline():
        if not line.strip():
            return json.loads(stream.read(length))
        name, _, value = line.partition(b":")
        if name.lower() == b"content-length":
            length = int(value)
    return None


def write(stream: IO[bytes], message: Message) -> None:
    body = json.dumps(message, ensure_ascii=False).encode()
    stream.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    stream.flush()
