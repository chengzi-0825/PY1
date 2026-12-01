# internal/tools/bash.py
"""bash：在 workspace 目录下执行一条命令并返回 stdout / stderr。

用途：统计行数、跑校验脚本、看目录结构。
约定：
* 非 0 返回码不抛"程序崩溃"，而是带着 stderr 抛 ToolError，
  这样模型能看到真实报错并改正命令（这正是"出错不崩溃"的关键）；
* 输出统一截断，防止刷屏；
* 子进程统一按 UTF-8 输出，避免 Windows 上 cmd 的中文乱码。
"""

from __future__ import annotations

import os
import subprocess
import time

from internal.tools.base import BaseTool, ToolError, truncate


class BashTool(BaseTool):
    name = "bash"
    read_only = True  # 见下方说明：仅用于"查看/校验"类命令，见 description 的约束
    description = (
        "在 workspace 目录下执行一条命令并返回 stdout/stderr，用于统计、校验、跑脚本。"
        "只用于查看类或校验类命令，不要用它改文件（改文件请用 write_file / edit_file）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要执行的命令，如 python check_hw.py"},
            "timeout": {"type": "integer", "description": "超时秒数，默认 60"},
        },
        "required": ["command"],
    }

    def run(self, command: str, timeout: int = 60) -> str:
        if not command or not command.strip():
            raise ToolError("参数错误：command 不能为空")

        env = dict(os.environ)
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")

        started = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=min(int(timeout), 300),
                env=env,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"命令超时（>{timeout}s）：{command}") from None

        elapsed = time.perf_counter() - started
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            raise ToolError(
                f"命令返回码 {proc.returncode}，耗时 {elapsed:.2f}s\n"
                f"STDOUT:\n{truncate(out)}\nSTDERR:\n{truncate(err)}"
            )
        return f"命令成功（返回码 0，耗时 {elapsed:.2f}s）\nSTDOUT:\n{truncate(out)}"
