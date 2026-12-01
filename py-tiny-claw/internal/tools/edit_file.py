# internal/tools/edit_file.py
"""edit_file：对已有文件做精确替换（涉写，必须串行）。

为什么需要它：改一个配置项（比如 random_seed: 42 → 2026）时，
如果让模型用 write_file 重写整个文件，很容易在无关位置改错、丢内容。
精确替换要求 old_string 唯一命中，改不动就报错让模型先 read_file 看原文。
"""

from __future__ import annotations

from internal.tools.base import BaseTool, ToolError, resolve_in_sandbox


class EditFileTool(BaseTool):
    name = "edit_file"
    read_only = False
    description = (
        "在已有文件中做精确替换：old_string 必须在文件中唯一出现。"
        "适合修改配置文件的个别字段；替换失败会报错，请先 read_file 确认原文再改。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对 workspace 的文件路径"},
            "old_string": {"type": "string", "description": "要被替换的原文，必须与文件内容完全一致"},
            "new_string": {"type": "string", "description": "替换后的新文本"},
        },
        "required": ["path", "old_string", "new_string"],
    }

    def run(self, path: str, old_string: str, new_string: str) -> str:
        target = resolve_in_sandbox(self.root, path)
        if not target.exists():
            raise ToolError(f"文件不存在：{path}")
        text = target.read_text(encoding="utf-8", errors="replace")

        hits = text.count(old_string)
        if hits == 0:
            raise ToolError(
                f"在 {path} 中未找到待替换内容，请先 read_file 确认原文（注意空格与缩进）"
            )
        if hits > 1:
            raise ToolError(
                f"待替换内容在 {path} 中出现 {hits} 次，请提供更多上下文使其唯一"
            )
        target.write_text(text.replace(old_string, new_string, 1), encoding="utf-8", newline="\n")
        return f"已修改 {path}：替换 1 处（{len(old_string)} → {len(new_string)} 字符）"
