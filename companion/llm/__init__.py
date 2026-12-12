"""LLM access behind the ``LLM`` protocol.

``companion.llm.factory.build_llm`` picks the implementation from ``LLM_PROVIDER``:
``AnthropicLLM`` (default, native SDK, #5) or ``OpenAICompatLLM`` (Ollama, vLLM, hosted
open-weight models). Tests use ``tests.fakes.FakeLLM``.
"""

from companion.llm.base import LLM, Message

__all__ = ["LLM", "Message"]
