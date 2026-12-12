"""LLM provider selection (``LLM_PROVIDER``).

Minimal version from #5; #4 owns this module and adds the ``openai_compat`` branch.
"""

from __future__ import annotations

from companion.config import LLMProvider, LLMSettings
from companion.llm.base import LLM


def build_llm(settings: LLMSettings) -> LLM:
    if settings.provider is LLMProvider.anthropic:
        from companion.llm.anthropic import AnthropicLLM

        return AnthropicLLM(settings)
    if settings.provider is LLMProvider.openai_compat:
        raise NotImplementedError("LLM_PROVIDER=openai_compat arrives with #4")
    raise ValueError(f"unknown LLM_PROVIDER: {settings.provider!r}")
