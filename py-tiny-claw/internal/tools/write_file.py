# internal/tools/write_file.py
"""write_file：整体写入（覆盖）workspace 内的文件（涉写，必须串行）。"""

from __future__ import annotations

from internal.tools.base import BaseTool, resolve_in_sandbox


class WriteFileTool(BaseTool):
    name = "write_file"
    read_only = False
    description = (
        "把内容整体写入（覆盖）workspace 内的文件，文件或父目录不存在会自动创建。"
        "适合生成汇总报告、导出结果；只想改个别字段请用 edit_file。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对 workspace 的文件路径，如 reports/summary.md"},
            "content": {"type": "string", "description": "要写入的完整文本内容"},
        },
        "required": ["path", "content"],
    }

    def run(self, path: str, content: str) -> str:
        target = resolve_in_sandbox(self.root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        old_len = len(target.read_text(encoding="utf-8", errors="replace")) if existed else 0
        target.write_text(content, encoding="utf-8", newline="\n")
        action = "覆盖" if existed else "新建"
        return f"已{action} {path}（写入 {len(content)} 字符，原文件 {old_len} 字符）"
