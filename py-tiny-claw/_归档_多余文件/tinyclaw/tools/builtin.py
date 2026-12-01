"""四个内置工具：read_file / write_file / edit_file / bash。

统一约定：
* 所有文件操作都被限制在 workspace 沙箱内，越界路径（../、绝对路径）一律拒绝；
* 工具函数"只做业务、不做异常兜底"——出错就抛 ToolError，由 Registry 统一包装成
  ToolResult(ok=False) 回灌给模型。这样异常处理只有一处，好排查也好扩展。
"""

from __future__ import annotations

import os
import subprocess
import time
import threading
from contextlib import contextmanager
from pathlib import Path

from tinyclaw.schema import Tool

# 单次读取/命令输出的最大字符数，防止把超大日志一股脑塞进上下文
MAX_CHARS = 20000


class ToolError(Exception):
    """工具层面的可预期错误（参数缺失、文件不存在、路径越界……）。"""


# --------------------------------------------------------------------------- #
# 只读窗口（同时用于并发观测）
# --------------------------------------------------------------------------- #
PROBE = {"inflight": 0, "peak": 0, "lock": threading.Lock(), "delay": 0.0}


@contextmanager
def read_guard():
    """标记"正在读文件"的时间窗口。

    除了统计同一时刻的并发数（PROBE），它还是并发/串行对照实验的挂点：
    PROBE["delay"] > 0 时故意把读取耗时放大到 250ms，让"3 个读 = 3×250ms 还是 250ms"
    变得肉眼可测。业务代码不设置 delay，此窗口不引入任何额外等待。
    """
    PROBE["inflight"] += 1
    with PROBE["lock"]:
        PROBE["peak"] = max(PROBE["peak"], PROBE["inflight"])
    try:
        if PROBE["delay"]:
            time.sleep(PROBE["delay"])
        yield
    finally:
        PROBE["inflight"] -= 1


# --------------------------------------------------------------------------- #
# 路径沙箱
# --------------------------------------------------------------------------- #
def resolve_in_sandbox(root: Path, raw_path: str) -> Path:
    """把模型给的相对路径解析成沙箱内的绝对路径；越界直接拒绝。"""
    if not raw_path or not str(raw_path).strip():
        raise ToolError("参数错误：path 不能为空")
    raw = Path(str(raw_path).strip()).expanduser()
    target = (raw if raw.is_absolute() else root / raw).resolve()
    root_r = root.resolve()
    if root_r != target and root_r not in target.parents:
        raise ToolError(f"拒绝访问：{raw_path} 超出 workspace 沙箱范围（{root_r}）")
    return target


def _truncate(text: str) -> str:
    if len(text) <= MAX_CHARS:
        return text
    return text[:MAX_CHARS] + f"\n...[已截断，原文共 {len(text)} 字符]"


# --------------------------------------------------------------------------- #
# 工具实现
# --------------------------------------------------------------------------- #
def _read_file(root: Path, path: str, start_line: int = 1, max_lines: int = 0) -> str:
    target = resolve_in_sandbox(root, path)
    if not target.exists():
        raise ToolError(f"文件不存在：{path}")
    if target.is_dir():
        names = sorted(p.name for p in target.iterdir())
        return f"[目录] {path} 下的条目：\n" + "\n".join(names[:200])

    with read_guard():
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = max(1, int(start_line))
        end = len(lines) if not max_lines else start - 1 + int(max_lines)
        body = "\n".join(lines[start - 1 : end])
    header = f"[文件] {path}（共 {len(lines)} 行，当前显示第 {start}-{min(end, len(lines))} 行）\n"
    return header + _truncate(body)


def _write_file(root: Path, path: str, content: str) -> str:
    target = resolve_in_sandbox(root, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    old_len = len(target.read_text(encoding="utf-8", errors="replace")) if existed else 0
    target.write_text(content, encoding="utf-8", newline="\n")
    action = "覆盖" if existed else "新建"
    return f"已{action} {path}（{len(content)} 字符，原文件 {old_len} 字符）"


def _edit_file(root: Path, path: str, old_string: str, new_string: str) -> str:
    target = resolve_in_sandbox(root, path)
    if not target.exists():
        raise ToolError(f"文件不存在：{path}")
    text = target.read_text(encoding="utf-8", errors="replace")

    hits = text.count(old_string)
    if hits == 0:
        raise ToolError(f"在 {path} 中未找到待替换内容，请先 read_file 确认原文（注意空格与缩进）")
    if hits > 1:
        raise ToolError(f"待替换内容在 {path} 中出现 {hits} 次，请提供更多上下文以唯一定位")
    target.write_text(text.replace(old_string, new_string, 1), encoding="utf-8", newline="\n")
    return f"已修改 {path}：替换 1 处（{len(old_string)} → {len(new_string)} 字符）"


def _bash(root: Path, command: str, timeout: int = 60) -> str:
    if not command or not command.strip():
        raise ToolError("参数错误：command 不能为空")
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=min(int(timeout), 300),
        )
    except subprocess.TimeoutExpired:
        raise ToolError(f"命令超时（>{timeout}s）：{command}") from None

    elapsed = time.perf_counter() - started
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        # 非零退出码也要让模型看到 stderr，它才能据此改正命令
        raise ToolError(
            f"命令返回码 {proc.returncode}，耗时 {elapsed:.2f}s\nSTDOUT:\n{_truncate(out)}\nSTDERR:\n{_truncate(err)}"
        )
    return f"命令成功（返回码 0，耗时 {elapsed:.2f}s）\nSTDOUT:\n{_truncate(out)}"


# --------------------------------------------------------------------------- #
# 注册表构建
# --------------------------------------------------------------------------- #
def build_default_tools(root: Path) -> list[Tool]:
    """返回四个内置工具。

    read_only 是并发调度的唯一依据：read_file / bash 默认只读。
    注意 bash 属于"保守判定"——它其实可以写文件，因此这里把它标成 read_only=True
    仅在命令明显只读时才安全；工程上更稳妥的做法见 registry.py 注释，这里为了
    让示例场景（pytest / wc -l 等只读校验）能并发，明确声明并给出提示词约束。
    """
    return [
        Tool(
            name="read_file",
            description=(
                "读取 workspace 内某个文本文件的内容（带行号信息）。"
                "需要先了解文件内容时应优先使用它，不要凭空猜测。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对 workspace 的文件路径"},
                    "start_line": {"type": "integer", "description": "起始行号，默认 1"},
                    "max_lines": {"type": "integer", "description": "最多读取多少行，0 表示读到末尾"},
                },
                "required": ["path"],
            },
            func=lambda path, start_line=1, max_lines=0: _read_file(root, path, start_line, max_lines),
            read_only=True,
        ),
        Tool(
            name="write_file",
            description=(
                "把内容整体写入（覆盖）workspace 内的文件，文件不存在会自动创建，"
                "父目录也会自动创建。适合生成报告、汇总结果。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对 workspace 的文件路径"},
                    "content": {"type": "string", "description": "要写入的完整文本内容"},
                },
                "required": ["path", "content"],
            },
            func=lambda path, content: _write_file(root, path, content),
            read_only=False,
        ),
        Tool(
            name="edit_file",
            description=(
                "对已有文件做精确替换：old_string 必须在文件中唯一出现。"
                "适合修改配置文件中的个别字段，而不是重写整个文件。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "相对 workspace 的文件路径"},
                    "old_string": {"type": "string", "description": "要被替换的原文（需唯一）"},
                    "new_string": {"type": "string", "description": "替换后的新文本"},
                },
                "required": ["path", "old_string", "new_string"],
            },
            func=lambda path, old_string, new_string: _edit_file(root, path, old_string, new_string),
            read_only=False,
        ),
        Tool(
            name="bash",
            description=(
                "在 workspace 目录下执行一条 shell 命令并返回 stdout/stderr，用于统计、"
                "校验、跑脚本。只做查看类或校验类命令，不要用它改文件。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要执行的 shell 命令"},
                    "timeout": {"type": "integer", "description": "超时秒数，默认 60"},
                },
                "required": ["command"],
            },
            func=lambda command, timeout=60: _bash(root, command, timeout),
            read_only=True,
        ),
    ]
