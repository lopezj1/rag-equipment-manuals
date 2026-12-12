"""Drive the two-step chat flow (POST /chat, then the SSE stream) from a TestClient."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class Exchange:
    fragment: str
    deltas: list[str] = field(default_factory=list)
    done: str | None = None
    failed: str | None = None

    @property
    def streamed(self) -> str:
        return "".join(self.deltas)


def parse_sse(body: str) -> list[tuple[str, object]]:
    events = []
    for block in body.strip().split("\n\n"):
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name:
            events.append((name, data))
    return events


def ask(client, question: str, **form) -> Exchange:
    r = client.post("/chat", data={"question": question, **form})
    assert r.status_code == 200, r.text
    ex = Exchange(fragment=r.text)
    m = re.search(r'data-stream="([^"]+)"', r.text)
    if m is None:
        return ex
    s = client.get(m.group(1))
    assert s.status_code == 200
    assert s.headers["content-type"].startswith("text/event-stream")
    for name, data in parse_sse(s.text):
        if name == "delta":
            ex.deltas.append(data)
        elif name == "done":
            ex.done = data
        elif name == "failed":
            ex.failed = data
    return ex
