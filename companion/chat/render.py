"""HTML for a final answer: escaped text with ``[n]`` markers turned into page links."""

from __future__ import annotations

import re

from markupsafe import Markup, escape

from companion.chat.service import Answer

_MARKER = re.compile(r"\[(\d{1,2})\]")


def answer_html(answer: Answer) -> Markup:
    refs = {s.number: s for s in answer.sources}

    def link(m: re.Match[str]) -> str:
        ref = refs.get(int(m.group(1)))
        if ref is None:
            return m.group(0)
        label = f"{ref.title}, page {ref.page}" if ref.page else ref.title
        return (
            f'<a class="cite" href="{escape(ref.url)}" target="_blank" rel="noopener" '
            f'title="{escape(label)}">[{ref.number}]</a>'
        )

    # Escape first; markers contain no characters that escaping changes.
    return Markup(_MARKER.sub(link, str(escape(answer.text))))
