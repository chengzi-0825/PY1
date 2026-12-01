# internal/provider/__init__.py
"""模型客户端。"""

from internal.provider.base import LLMProvider, LLMReply, ProviderError
from internal.provider.openai import OpenAICompatProvider, new_deepseek_provider

__all__ = [
    "LLMProvider",
    "LLMReply",
    "ProviderError",
    "OpenAICompatProvider",
    "new_deepseek_provider",
]
