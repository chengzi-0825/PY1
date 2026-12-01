# internal/tools/base.py
"""工具的公共基类与路径沙箱。

四个工具的共同约定：
1. 只做业务，不做异常兜底——出错就抛 ToolError，由 Registry 统一包装成
   ToolResult(ok=False) 回灌给模型。异常处理只有一处，好排查也好扩展。
2. 所有文件路径都必须在 workspace 沙箱内，越界（../、绝对路径）一律拒绝，
   避免模型把整个磁盘当成自己的家目录。
3. 大文本统一截断，防止把几百 KB 的日志一次性塞进上下文把 token 烧光。
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from internal.schema import Tool

# 单次返回给模型的最大字符数
MAX_CHARS = 20000


class ToolError(Exception):
    """工具层面的可预期错误（参数缺失、文件不存在、路径越界、命令返回码非 0）。"""


# --------------------------------------------------------------------------- #
# 只读窗口：既统计并发峰值，也可以给"并发对照实验"人为放大读取耗时
# --------------------------------------------------------------------------- #
class _Probe:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.inflight = 0
        self.peak = 0

    def reset(self) -> None:
        with self.lock:
            self.inflight = 0
            self.peak = 0


PROBE = _Probe()

# 演示/答辩时可设置：让每次读文件多花多少毫秒，从而肉眼看出"3 个读 ≈ 1 个读的耗时"
READ_DELAY = float(os.getenv("TINYCLAW_READ_DELAY_MS", "0")) / 1000.0


@contextmanager
def read_guard():
    """标记"正在读文件"的时间窗口，仅用于观测，不改变业务语义。"""
    with PROBE.lock:
        PROBE.inflight += 1
        PROBE.peak = max(PROBE.peak, PROBE.inflight)
    try:
        if READ_DELAY:
            time.sleep(READ_DELAY)
        yield
    finally:
        with PROBE.lock:
            PROBE.inflight -= 1


# --------------------------------------------------------------------------- #
# 路径沙箱
# --------------------------------------------------------------------------- #
def resolve_in_sandbox(root: Path, raw_path: str) -> Path:
    """把模型给的相对路径解析成沙箱内的绝对路径；越界直接拒绝。"""
    if not raw_path or not str(raw_path).strip():
        raise ToolError("参数错误：path 不能为空")
    raw = Path(str(raw_path).strip()).expanduser()
    target = (raw if raw.is_absolute() else root / raw).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ToolError(f"拒绝访问：{raw_path} 超出 workspace 沙箱范围（{root_resolved}）")
    return target


def truncate(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS] + f"\n...[已截断，原文共 {len(text)} 字符]"


class BaseTool:
    """工具基类：子类只需要写 name / description / parameters / read_only / run()。"""

    name: str = ""
    description: str = ""
    parameters: dict = {}
    read_only: bool = True

    def __init__(self, work_dir: str) -> None:
        self.root = Path(work_dir).resolve()

    # 子类实现具体业务；出错请抛 ToolError
    def run(self, **kwargs) -> str:  # pragma: no cover - 抽象的
        raise NotImplementedError

    def __call__(self, **kwargs) -> str:
        return self.run(**kwargs)

    def to_tool(self) -> Tool:
        return Tool(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
            func=self.__call__,
            read_only=self.read_only,
        )
