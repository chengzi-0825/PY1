# internal/provider/base.py
"""模型客户端接口：引擎只依赖这里的两个东西。

1. LLMProvider.chat(messages, tools) -> LLMReply
2. ProviderError：网络 / 协议层错误。它和 ToolError 是两类错误——
   工具错误回灌给模型自己改；模型调用失败没法"自己改"，只能提示用户重试，
   所以由终端层捕获，不影响进程继续运行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from internal.schema import Message, ToolCall


class ProviderError(RuntimeError):
    """模型调用失败（网络断开、鉴权失败、服务端 5xx、响应格式异常……）。"""


@dataclass
class LLMReply:
    """一次模型调用的结果：文本 + 可能的工具调用 + 原始 message（回传历史时要用）。"""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: dict = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class LLMProvider(Protocol):
    """所有模型客户端都要满足的最小契约。"""

    model: str

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        ...
