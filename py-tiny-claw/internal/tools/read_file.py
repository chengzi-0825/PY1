# internal/tools/read_file.py
"""read_file：读取 workspace 内的文本文件（只读，可并发）。"""

from __future__ import annotations

from internal.tools.base import BaseTool, ToolError, read_guard, resolve_in_sandbox, truncate


class ReadFileTool(BaseTool):
    name = "read_file"
    read_only = True
    description = (
        "读取 workspace 内某个文本文件的内容（会告诉模型总行号和当前显示范围）。"
        "凡是要基于文件内容作答，都必须先调用它，不要凭空猜测。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对 workspace 的文件路径，如 logs/run_101.log"},
            "start_line": {"type": "integer", "description": "从第几行开始读，默认 1"},
            "max_lines": {"type": "integer", "description": "最多读多少行，0 表示读到末尾"},
        },
        "required": ["path"],
    }

    def run(self, path: str, start_line: int = 1, max_lines: int = 0) -> str:
        target = resolve_in_sandbox(self.root, path)
        if not target.exists():
            raise ToolError(
                f"文件不存在：{path}（可用 bash 执行 ls 查看 workspace 里到底有什么）"
            )
        if target.is_dir():
            names = sorted(p.name for p in target.iterdir())
            return f"[目录] {path} 下的条目：\n" + "\n".join(names[:200])

        with read_guard():
            text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = max(1, int(start_line))
        end = len(lines) if not max_lines else min(len(lines), start - 1 + int(max_lines))
        body = "\n".join(lines[start - 1 : end])
        header = (
            f"[文件] {path}（共 {len(lines)} 行，当前显示第 {start}-{end} 行）\n"
        )
        return header + truncate(body)
