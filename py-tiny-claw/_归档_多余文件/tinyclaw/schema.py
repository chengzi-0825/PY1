"""数据结构定义。

引擎、Provider、工具三方只通过这里的数据结构交互，因此它们彼此解耦：
Provider 只认 Message，Registry 只认 Tool / ToolResult。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    """一条对话消息，字段与 OpenAI Chat Completions 协议一一对应。"""

    role: str  # system / user / assistant / tool
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # assistant 发起工具调用时使用
    tool_call_id: str = ""  # role == "tool" 时，对应哪一次调用

    def to_api(self) -> dict:
        """转成 API 需要的字典（None / 空字段直接省略，避免部分服务端校验失败）。"""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        return data


@dataclass
class ToolCall:
    """模型请求的一次工具调用，由引擎解析后交给 Registry 执行。"""

    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    """工具执行结果。

    ok=False 时不抛异常，而是把 error 文本回灌给模型，让模型自己纠正参数后重试。
    """

    call_id: str
    name: str
    content: str
    ok: bool = True
    elapsed: float = 0.0  # 耗时（秒），用于日志中体现实测并发/串行

    def to_message(self) -> Message:
        body = self.content if self.ok else f"ERROR: {self.content}"
        return Message(role="tool", content=body, tool_call_id=self.call_id)


@dataclass
class Tool:
    """一个工具的完整描述：模型看的 schema + 引擎执行的函数 + 并发安全声明。"""

    name: str
    description: str
    parameters: dict  # JSON Schema
    func: Any
    read_only: bool  # True 表示可并发执行；False 表示涉及写，必须串行

    def to_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def parse_arguments(raw: str | None) -> dict:
    """把模型返回的 arguments 字符串解析成字典。

    线上模型常见两种异常：返回空串、返回带 markdown 代码块的 JSON。
    这里统一兜底，解析失败时抛 ValueError，由 Registry 捕获后回灌给模型。
    """
    if not raw or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"arguments 必须是 JSON 对象，收到 {type(data).__name__}")
    return data
