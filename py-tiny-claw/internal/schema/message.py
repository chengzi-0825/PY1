# internal/schema/message.py
"""引擎、模型客户端、工具三方共用的数据结构。

为什么单独抽一层 schema：
* Provider 只认 Message，不关心工具怎么执行；
* Registry 只认 Tool / ToolCall / ToolResult，不关心模型是哪家；
* 引擎站在中间，只做"消息进、工具调用出、结果回灌"的搬运。
数据结构统一放在这里，三方就不会互相 import，后面换模型或加工具都不用改别人。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Message:
    """一条对话消息，字段与 OpenAI Chat Completions 协议一一对应。

    role 取值：system / user / assistant / tool。
    assistant 发起工具调用时带 tool_calls；role == "tool" 时带 tool_call_id。
    """

    role: str
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    tool_call_id: str = ""

    def to_api(self) -> dict[str, Any]:
        """转成请求体里的字典。

        空字段一律省略：某些兼容服务（含部分国产模型网关）对多余的
        tool_calls: [] / tool_call_id: "" 会直接返回 400。
        """
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        return data


@dataclass
class ToolCall:
    """模型请求的一次工具调用（已把 arguments 从字符串解析成字典）。"""

    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    """工具执行结果。

    约定：工具失败不抛异常给引擎，而是 ok=False + 错误文本，
    由引擎以 "ERROR: ..." 的形式作为 tool 消息回灌给模型，让它自己改参数重试。
    """

    call_id: str
    name: str
    content: str
    ok: bool = True
    elapsed: float = 0.0

    def to_message(self) -> Message:
        body = self.content if self.ok else f"ERROR: {self.content}"
        return Message(role="tool", content=body, tool_call_id=self.call_id)


@dataclass
class Tool:
    """一个工具的完整描述：给模型看的 schema + 给引擎调用的函数 + 并发声明。"""

    name: str
    description: str
    parameters: dict
    func: Callable[..., str]
    read_only: bool = True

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
    """解析模型返回的 arguments 字符串。

    线上模型偶尔会返回带 ```json 代码块、或前后带空白的 JSON，
    这里统一清理；实在解析不了就抛 ValueError，由 Registry 捕获后回灌给模型。
    """
    if not raw or not str(raw).strip():
        return {}
    text = str(raw).strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
        text = text.strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"arguments 必须是 JSON 对象，实际收到 {type(data).__name__}")
    return data
