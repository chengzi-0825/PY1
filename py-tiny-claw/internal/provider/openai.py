# internal/provider/openai.py
"""DeepSeek（OpenAI Chat Completions 兼容）模型客户端。

对应 Go 版 internal/provider/openai.go。本项目不依赖 openai SDK：
只需一个 POST，自己写清楚请求体、重试和错误分类，代码量不大却更容易讲明白。

设计要点：
1. 引擎只依赖 chat(messages, tools) 这一个方法，换服务商只改这个文件；
2. 429 / 5xx / 超时 / 连接中断按指数退避重试（1s、2s、4s、8s），
   一次网络抖动不该让整个智能体退出；
3. 4xx（除 429）是请求本身有问题（Key 错、模型名错），重试没有意义，直接失败；
4. tools 为空时不发 tools 字段——第一阶段"只规划不调工具"就是靠这个实现的。
"""

from __future__ import annotations

import json
import os
import time

import requests

from internal.provider.base import LLMReply, ProviderError
from internal.schema import Message, ToolCall

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"


class OpenAICompatProvider:
    """兼容 OpenAI 协议的最小客户端。"""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        timeout: int = 120,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        if not self.api_key:
            raise ProviderError(
                "缺少 API Key：请在 py-tiny-claw/.env 中配置 DEEPSEEK_API_KEY"
            )

    # ------------------------------------------------------------------ #
    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        """调用一次模型。可重试的错误在内部消化，最终仍失败才抛 ProviderError。"""
        payload: dict = {
            "model": self.model,
            "messages": [m.to_api() for m in messages],
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        last_err = ""
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
                if resp.status_code == 200:
                    return self._parse(resp.json())

                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    # 请求本身有问题，重试无用：把服务端原话交给用户
                    raise ProviderError(last_err)
            except ProviderError:
                raise
            except requests.Timeout as exc:
                last_err = f"请求超时（>{self.timeout}s）：{exc}"
            except requests.RequestException as exc:
                last_err = f"{type(exc).__name__}: {exc}"

            wait = 2**attempt  # 1s, 2s, 4s, 8s
            print(f"  [provider] 第 {attempt + 1} 次调用失败（{last_err}），{wait}s 后重试", flush=True)
            time.sleep(wait)

        raise ProviderError(f"模型调用失败，已重试 {self.max_retries} 次：{last_err}")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse(data: dict) -> LLMReply:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"响应格式异常：{str(data)[:300]}") from exc

        calls: list[ToolCall] = []
        for item in message.get("tool_calls") or []:
            fn = item.get("function") or {}
            calls.append(
                ToolCall(
                    id=item.get("id") or f"call_{len(calls)}",
                    name=fn.get("name") or "",
                    arguments=_safe_dict(fn.get("arguments")),
                )
            )
        return LLMReply(
            content=(message.get("content") or "").strip(),
            tool_calls=calls,
            raw_message=message,
        )


def _safe_dict(raw) -> dict:
    """arguments 解析失败先给空字典，把"参数不合法"留给 Registry 统一报错回灌。"""
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def new_deepseek_provider(
    model: str = DEFAULT_MODEL, api_key: str | None = None, base_url: str | None = None
) -> OpenAICompatProvider:
    """工厂函数，对应 Go 版的 NewDeepSeekProvider。"""
    return OpenAICompatProvider(model=model, api_key=api_key, base_url=base_url)
