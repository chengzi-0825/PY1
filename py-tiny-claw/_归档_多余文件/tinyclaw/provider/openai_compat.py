"""LLM 提供方：兼容 OpenAI Chat Completions 协议的在线接口。

设计要点：
1. 引擎只依赖 `Provider.chat(messages, tools)` 这一个方法，换模型/换服务商只改这个文件；
2. 网络抖动、限流（429/5xx/超时）按指数退避重试，避免一次抖动就让整个智能体退出；
3. `extra_body` 允许把 DeepSeek 这类服务的推理开关透传过去，但默认关闭——
   因为本项目的"慢思考"是显式写在提示词里的规划阶段，不需要服务端隐式思维链。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests

from tinyclaw.schema import Message, ToolCall


class ProviderError(RuntimeError):
    """网络层或协议层错误（不是工具错误，不会被回灌给模型，而是由终端层提示用户重试）。"""


@dataclass
class LLMReply:
    """一次模型调用的结果：文本 + 可能的工具调用。"""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: dict = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class OpenAICompatProvider:
    """兼容 OpenAI 协议的最小客户端（不依赖 openai SDK，便于离线阅读与调试）。"""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        timeout: int = 120,
        max_retries: int = 4,
        extra_body: dict | None = None,
    ) -> None:
        self.model = model or os.getenv("TINYCLAW_MODEL", "deepseek-chat")
        self.api_key = api_key or os.getenv("TINYCLAW_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("TINYCLAW_BASE_URL", "https://api.deepseek.com/v1")
        ).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

# 代理 / VPN：配置 TINYCLAW_PROXY 后所有模型请求走该代理
        proxy = os.getenv("TINYCLAW_PROXY") or os.getenv("HTTPS_PROXY")
        self.proxies = {"http": proxy, "https": proxy} if proxy else None

        if not self.api_key:
            raise ProviderError(
                "缺少 API Key：请在 py-tiny-claw 目录下的 .env 中配置 TINYCLAW_API_KEY"
            )

    # ------------------------------------------------------------------ #
    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        """调用一次模型，返回 LLMReply；可重试错误在内部消化。"""
        payload: dict = {
            "model": self.model,
            "messages": [m.to_api() for m in messages],
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        payload.update(self.extra_body)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err = ""
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                    proxies=self.proxies,
                )
                if resp.status_code == 200:
                    return self._parse(resp.json())
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                # 4xx（除 429）属于请求本身有问题，重试没有意义
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    raise ProviderError(last_err)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            except ProviderError:
                raise

            wait = 2**attempt  # 1s, 2s, 4s, 8s
            print(f"  [provider] 第 {attempt + 1} 次调用失败（{last_err}），{wait}s 后重试", flush=True)
            time.sleep(wait)

        raise ProviderError(f"模型调用失败，已重试 {self.max_retries} 次：{last_err}")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse(data: dict) -> LLMReply:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise ProviderError(f"响应格式异常：{str(data)[:300]}") from exc

        calls: list[ToolCall] = []
        for item in message.get("tool_calls") or []:
            fn = item.get("function", {})
            calls.append(
                ToolCall(
                    id=item.get("id", f"call_{len(calls)}"),
                    name=fn.get("name", ""),
                    arguments=_safe_json(fn.get("arguments")),
                )
            )
        return LLMReply(
            content=(message.get("content") or "").strip(),
            tool_calls=calls,
            raw_message=message,
        )


def _safe_json(raw) -> dict:
    """arguments 解析失败时先给空字典，把"参数不合法"交给 Registry 统一报错回灌。"""
    import json

    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}
