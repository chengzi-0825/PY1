"""工具箱 Registry：登记、查找、统一执行。

核心职责有三个：
1. 登记：工具只声明自己的 schema 与函数，Registry 统一转成模型可见的 tools 列表；
2. 兜底：任何工具异常都在这里被捕获并转成 ToolResult(ok=False)，
   引擎因此永远拿到一个"结果对象"，不会因为工具报错而崩溃；
3. 调度：按工具的 read_only 声明，把一轮里的多个调用拆成"并发段 + 串行段"。
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from tinyclaw.schema import Tool, ToolCall, ToolResult
from tinyclaw.tools.builtin import ToolError


class Registry:
    def __init__(self, max_workers: int = 4) -> None:
        self._tools: dict[str, Tool] = {}
        self.max_workers = max_workers
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # 登记与查询
    # ------------------------------------------------------------------ #
    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重名：{tool.name}")
        self._tools[tool.name] = tool

    def register_all(self, tools: list[Tool]) -> None:
        for t in tools:
            self.register(t)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        """交给模型的工具描述，模型只能看到这里列出的工具。"""
        return [t.to_schema() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    # ------------------------------------------------------------------ #
    # 单个工具执行（所有异常在此收口）
    # ------------------------------------------------------------------ #
    def execute(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        tool = self.get(call.name)
        try:
            if tool is None:
                raise ToolError(
                    f"未知工具 {call.name!r}，可用工具：{', '.join(self.names())}"
                )
            result = tool.func(**call.arguments)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=str(result),
                ok=True,
                elapsed=time.perf_counter() - started,
            )
        except ToolError as exc:  # 可预期错误：参数、文件、路径、命令返回码
            return ToolResult(
                call_id=call.id, name=call.name, content=str(exc), ok=False,
                elapsed=time.perf_counter() - started,
            )
        except TypeError as exc:  # 模型把参数名写错 / 少传必填项
            return ToolResult(
                call_id=call.id, name=call.name,
                content=f"参数不匹配：{exc}；请对照工具 schema 重新调用",
                ok=False, elapsed=time.perf_counter() - started,
            )
        except Exception as exc:  # 兜底：任何未预料异常都不允许逃出 Registry
            return ToolResult(
                call_id=call.id, name=call.name,
                content=f"工具内部异常 {type(exc).__name__}: {exc}",
                ok=False, elapsed=time.perf_counter() - started,
            )

    # ------------------------------------------------------------------ #
    # 一轮多调用：只读并发、涉写串行
    # ------------------------------------------------------------------ #
    def is_read_only(self, call: ToolCall) -> bool:
        tool = self.get(call.name)
        return bool(tool and tool.read_only)

    def execute_batch(self, calls: list[ToolCall], on_done=None) -> list[ToolResult]:
        """执行同一轮的全部工具调用。

        策略：
        * 把调用序列切成若干"只读组"，相邻的只读调用合并成一组并发执行；
        * 任何写操作（write_file / edit_file）单独成段，且必须在前后只读组都完成之后才执行，
          这样既保证"写之后再读能读到新内容"，也保证"读旧内容不会和写交叉"；
        * 并发组内用线程池，结果按原始 call 顺序回填，保证消息顺序与模型给出的顺序一致
          （OpenAI 协议要求 tool 消息与 tool_calls 一一对应且顺序一致）。
        """
        if not calls:
            return []

        if all(self.is_read_only(c) for c in calls) and len(calls) > 1:
            return self._run_concurrent(calls, on_done)

        # 混合批次：results 用"调用在 calls 中的下标"作键，避免和并发路径的键混用
        results: dict[int, ToolResult] = {}
        idx = 0
        while idx < len(calls):
            if self.is_read_only(calls[idx]):
                # 收集连续的一段只读调用
                end = idx
                while end < len(calls) and self.is_read_only(calls[end]):
                    end += 1
                group = calls[idx:end]
                if len(group) > 1:
                    for offset, r in enumerate(self._run_concurrent(group, on_done)):
                        results[idx + offset] = r
                else:
                    results[idx] = self._notify(self.execute(calls[idx]), on_done)
                idx = end
            else:
                results[idx] = self._notify(self.execute(calls[idx]), on_done)
                idx += 1

        return [results[i] for i in range(len(calls))]

    def _run_concurrent(self, group: list[ToolCall], on_done) -> list[ToolResult]:
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(group))) as pool:
            futures = [pool.submit(self.execute, c) for c in group]
            return [self._notify(f.result(), on_done) for f in futures]

    @staticmethod
    def _notify(result: ToolResult, on_done) -> ToolResult:
        if on_done is not None:
            with _PRINT_LOCK:
                on_done(result)
        return result


# 并发线程下打印日志需要串行化，否则终端会串行错乱
_PRINT_LOCK = threading.Lock()
