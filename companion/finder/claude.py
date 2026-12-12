"""``SearchProvider`` backed by Claude's server-side web search tool.

No extra search API key: it uses the Anthropic key from ``LLMSettings``. Claude runs the
searches on Anthropic's side and answers with the links it judged most likely to be the
manual; the raw search results are kept as further candidates.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any

import anthropic

from companion.config import LLMSettings, SearchSettings
from companion.finder.base import Candidate, SearchError

log = logging.getLogger(__name__)

WEB_SEARCH_TOOL = "web_search_20260318"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Times a ``pause_turn`` (server-side loop hit its iteration limit) is resumed.
MAX_RESUMES = 3

SYSTEM = """\
You find official owner's or operator's manuals for equipment, as PDF files.
Search the web with the queries you are given (adjust them if they find nothing).
Prefer, in this order: a PDF on the manufacturer's own website, a PDF from an authorised
dealer, then other sources. Only list links you saw in search results. Skip parts catalogs,
brochures, spec sheets and pages that only sell manuals.

End your answer with a JSON array in a ```json code block, best match first, at most {limit}
entries, each: {{"title": str, "url": str, "snippet": str}}. "snippet" is one short sentence on
why it is the manual (model, language, document type). Use [] if you found nothing."""

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.DOTALL)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Field access that works on SDK models and on plain dicts."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class ClaudeWebSearchProvider:
    """Web search through Claude (``web_search`` server tool, native ``anthropic`` SDK)."""

    def __init__(
        self,
        llm: LLMSettings,
        search: SearchSettings,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self.llm = llm
        self.settings = search
        self._client = client

    @property
    def client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            key = self.llm.api_key.get_secret_value() if self.llm.api_key else None
            # With no key the SDK resolves ANTHROPIC_API_KEY / an `ant auth login` profile.
            self._client = anthropic.AsyncAnthropic(api_key=key or None)
        return self._client

    async def search(self, queries: Sequence[str], *, limit: int) -> list[Candidate]:
        if not queries:
            return []
        prompt = "Find the manual. Queries to try:\n" + "\n".join(f"- {q}" for q in queries)
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tools = [
            {"type": WEB_SEARCH_TOOL, "name": "web_search", "max_uses": self.settings.max_uses}
        ]
        responses = []
        container: str | None = None
        try:
            for _ in range(MAX_RESUMES + 1):
                kwargs: dict[str, Any] = {}
                if container:
                    kwargs["container"] = container
                response = await self.client.beta.messages.create(
                    model=self.llm.model,
                    max_tokens=16000,
                    system=SYSTEM.format(limit=limit),
                    messages=messages,
                    tools=tools,
                    output_config={"effort": self.settings.effort},
                    betas=[FALLBACK_BETA],
                    fallbacks="default",
                    **kwargs,
                )
                responses.append(response)
                if (c := _get(response, "container")) is not None:
                    container = _get(c, "id") or container
                if _get(response, "stop_reason") != "pause_turn":
                    break
                # Resume: send the paused turn back unchanged; the server continues it.
                messages.append({"role": "assistant", "content": _get(response, "content")})
            else:
                raise SearchError("web search did not finish (still paused after resuming)")
        except anthropic.AuthenticationError as exc:
            raise SearchError(
                "Anthropic API key missing or invalid (set ANTHROPIC_API_KEY)"
            ) from exc
        except anthropic.RateLimitError as exc:
            raise SearchError("Anthropic API rate limit reached; try again later") from exc
        except anthropic.APIStatusError as exc:
            raise SearchError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise SearchError("could not reach the Anthropic API") from exc
        except anthropic.AnthropicError as exc:
            raise SearchError(f"Anthropic client error: {exc}") from exc
        except TypeError as exc:  # no credentials at all: the SDK refuses to build headers
            raise SearchError(f"Anthropic client not configured: {exc}") from exc

        final = responses[-1]
        stop = _get(final, "stop_reason")
        if stop == "refusal":
            details = _get(final, "stop_details")
            raise SearchError(f"the model declined the search ({_get(details, 'category')})")
        if stop == "max_tokens":
            log.warning("web search answer hit max_tokens; using the raw search results")
        return parse_candidates(responses, limit=limit)


def parse_candidates(responses: Sequence[Any], *, limit: int) -> list[Candidate]:
    """Candidates from Claude's final JSON list, then from raw ``web_search_result`` blocks.

    Web search errors arrive as HTTP 200 with a ``web_search_tool_result`` whose ``content`` is
    an error object instead of a list. They are logged; ``SearchError`` is raised only when
    they left nothing to show.
    """
    errors: list[str] = []
    raw: list[Candidate] = []
    cited: dict[str, str] = {}
    for response in responses:
        for block in _get(response, "content") or []:
            kind = _get(block, "type")
            if kind == "web_search_tool_result":
                content = _get(block, "content")
                if isinstance(content, list):
                    for r in content:
                        url = _get(r, "url")
                        if url:
                            raw.append(Candidate(title=_get(r, "title") or url, url=url))
                else:
                    errors.append(str(_get(content, "error_code", "unknown_error")))
            elif kind == "text":
                for cit in _get(block, "citations") or []:
                    if _get(cit, "type") == "web_search_result_location" and _get(cit, "url"):
                        cited.setdefault(_get(cit, "url"), _get(cit, "cited_text") or "")

    picked = _parse_answer(responses[-1]) if responses else []
    out: dict[str, Candidate] = {}
    for c in [*picked, *raw]:
        if c.url not in out:
            snippet = c.snippet or cited.get(c.url, "")
            out[c.url] = c.model_copy(update={"snippet": snippet[:300]})
    if errors:
        log.warning("web search returned errors: %s", ", ".join(errors))
        if not out:
            raise SearchError(f"web search failed: {', '.join(sorted(set(errors)))}")
    return list(out.values())[:limit]


def _parse_answer(response: Any) -> list[Candidate]:
    text = "".join(
        _get(b, "text") or "" for b in _get(response, "content") or [] if _get(b, "type") == "text"
    )
    matches = _JSON_BLOCK.findall(text)
    if not matches:
        return []
    try:
        data = json.loads(matches[-1])
    except json.JSONDecodeError:
        log.warning("web search answer had an unparsable JSON block")
        return []
    out = []
    for entry in data if isinstance(data, list) else []:
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("url") or "")
        if not url.startswith(("http://", "https://")):
            continue
        out.append(
            Candidate(
                title=str(entry.get("title") or url),
                url=url,
                snippet=str(entry.get("snippet") or ""),
            )
        )
    return out
