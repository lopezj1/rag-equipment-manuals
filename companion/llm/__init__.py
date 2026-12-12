"""LLM access behind the ``LLM`` protocol.

Implementations: ``AnthropicLLM`` (default, #5) and ``OpenAICompatLLM`` (later). Until then
the legacy pipeline brings its own OpenAI-backed implementation
(``companion.retrieval.legacy_raganything.LegacyOpenAILLM``). Tests use ``tests.fakes.FakeLLM``.
"""

from companion.llm.base import LLM, Message

__all__ = ["LLM", "Message"]
