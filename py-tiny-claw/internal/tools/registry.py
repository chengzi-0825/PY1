# internal/tools/registry.py
"""Registry：工具的登记、查找、统一执行与并发调度。

它解决三件事：
1. 登记：工具只声明自己的 schema 和函数，Registry 统一转成模型可见的 tools 列表；
2. 兜底：任何工具异常都在 execute() 里被捕获成 ToolResult(ok=False)，
   引擎永远拿到"结果对象"，不会因为某个工具报错而崩掉整个对话；
3. 调度：按工具的 read_only 声明，把一轮里的多个调用排成"并发段 + 串行段"。

调度策略（execute_batch）：
* 连续的只读调用合并成一段，用线程池并发执行；
* 任何涉写调用单独成段，且必须等前面的只读段全部完成才执行；
* 结果按原始调用顺序回填——OpenAI 协议要求 tool 消息与 tool_calls 一一对应且同序。
这样既快（3 个读 ≈ 1 个读的耗时），又稳（不会出现"边写边读，读到旧内容"）。
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from internal.schema import Tool, ToolCall, ToolResult
from internal.tools.base import BaseTool, ToolError


class Registry:
    def __init__(self, max_workers: int = 4) -> None:
        self._tools: dict[str, Tool] = {}
        self.max_workers = max_workers
        self._print_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # 登记与查询
    # ------------------------------------------------------------------ #
    def register(self, tool: Tool | BaseTool) -> None:
        item = tool.to_tool() if isinstance(tool, BaseTool) else tool
        if not item.name:
            raise ValueError("工具必须有名字")
        if item.name in self._tools:
            raise ValueError(f"工具重名：{item.name}")
        self._tools[item.name] = item

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        """交给模型的工具描述；模型只能看到这里登记过的工具。"""
        return [t.to_schema() for t in self._tools.values()]

    def is_read_only(self, call: ToolCall) -> bool:
        tool = self.get(call.name)
        return bool(tool and tool.read_only)

    def __len__(self) -> int:
        return len(self._tools)

    # ------------------------------------------------------------------ #
    # 单个工具执行：所有异常在此收口
    # ------------------------------------------------------------------ #
    def execute(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        elapsed = lambda: round(time.perf_counter() - started, 3)  # noqa: E731
        tool = self.get(call.name)
        try:
            if tool is None:
                raise ToolError(f"未知工具 {call.name!r}，可用工具：{', '.join(self.names())}")
            result = tool.func(**call.arguments)
            return ToolResult(call.id, call.name, str(result), True, elapsed())
        except ToolError as exc:
            # 可预期错误：参数不对、文件不存在、路径越界、命令非 0 返回码
            return ToolResult(call.id, call.name, str(exc), False, elapsed())
        except TypeError as exc:
            # 模型把参数名写错 / 少传必填项 / 多传了不存在的参数
            return ToolResult(
                call.id,
                call.name,
                f"参数不匹配：{exc}；请对照该工具的 JSON Schema 重新调用",
                False,
                elapsed(),
            )
        except Exception as exc:  # 兜底：任何未预料异常都不允许逃出 Registry
            return ToolResult(
                call.id,
                call.name,
                f"工具内部异常 {type(exc).__name__}: {exc}",
                False,
                elapsed(),
            )

    # ------------------------------------------------------------------ #
    # 一轮多调用：只读并发、涉写串行
    # ------------------------------------------------------------------ #
    def execute_batch(self, calls: list[ToolCall], on_done=None) -> list[ToolResult]:
        """执行同一轮的全部工具调用，返回与 calls 顺序一致的结果列表。"""
        if not calls:
            return []

        # 快路径：全是只读 → 整批并发
        if len(calls) > 1 and all(self.is_read_only(c) for c in calls):
            return self._run_concurrent(calls, on_done)

        results: dict[int, ToolResult] = {}
        idx = 0
        while idx < len(calls):
            if self.is_read_only(calls[idx]):
                end = idx
                while end < len(calls) and self.is_read_only(calls[end]):
                    end += 1
                group = calls[idx:end]
                if len(group) > 1:
                    for offset, res in enumerate(self._run_concurrent(group, on_done)):
                        results[idx + offset] = res
                else:
                    results[idx] = self._notify(self.execute(group[0]), on_done)
                idx = end
            else:
                # 写操作：单独一段，串行执行
                results[idx] = self._notify(self.execute(calls[idx]), on_done)
                idx += 1

        return [results[i] for i in range(len(calls))]

    def _run_concurrent(self, group: list[ToolCall], on_done) -> list[ToolResult]:
        workers = min(self.max_workers, len(group))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.execute, c) for c in group]
            return [self._notify(f.result(), on_done) for f in futures]

    def _notify(self, result: ToolResult, on_done) -> ToolResult:
        if on_done is not None:
            with self._print_lock:  # 并发打印必须串行化，否则终端会串行错乱
                on_done(result)
        return result


def new_registry(max_workers: int = 4) -> Registry:
    """工厂函数，对应 Go 版的 NewRegistry。"""
    return Registry(max_workers=max_workers)
