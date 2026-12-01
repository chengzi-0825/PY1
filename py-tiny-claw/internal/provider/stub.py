# internal/provider/stub.py
"""离线演示桩（答辩断网 / 自测用，正式运行不要用）。

它不是聊天模型，而是"把一次固定的工具调用剧本演一遍"：
第 1 轮并发读三份日志 → 第 2 轮写汇总报告 → 第 3 轮给出结论。
用来在没有网络/没有 Key 的情况下验证引擎、Registry、并发调度是否正常，
以及答辩现场断网时的保底演示。
"""

from __future__ import annotations

import re

from internal.provider.base import LLMReply
from internal.schema import Message, ToolCall

_DEFAULT_PLAN = (
    "目标：汇总 workspace/logs 下三份运行日志，写出 reports/weekly_summary.md。\n"
    "步骤：1) 并发 read_file 读取 logs/run_101.log、run_102.log、run_103.log；"
    "2) 依据真实内容归纳每份日志的结论；3) write_file 写入汇总报告。\n"
    "风险：准确率必须来自原文，不能编造；必须先拿到三份读取结果再写。"
)


class StubProvider:
    """按剧本返回工具调用的假模型。"""

    model = "stub"

    def __init__(self, log_paths: tuple[str, ...] = ("logs/run_101.log", "logs/run_102.log", "logs/run_103.log"),
                 report_path: str = "reports/stub_demo_summary.md") -> None:
        self.log_paths = log_paths
        self.report_path = report_path

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        # 第一阶段：只要没挂工具，就当作"慢思考"的规划请求
        if not tools:
            return LLMReply(content=_DEFAULT_PLAN, raw_message={"role": "assistant", "content": _DEFAULT_PLAN})

        # 统计本轮任务里已经执行完几轮工具调用
        last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
        tool_msgs = [m for m in messages[last_user:] if m.role == "tool"]

        if not tool_msgs:  # 第 1 轮：三个只读调用一起发
            calls = [
                ToolCall(id=f"call_read_{i}", name="read_file", arguments={"path": p})
                for i, p in enumerate(self.log_paths, 1)
            ]
            return self._with_calls(calls)

        if len(tool_msgs) == len(self.log_paths):  # 第 2 轮：写汇总
            body = self._summarize(tool_msgs)
            return self._with_calls(
                [
                    ToolCall(
                        id="call_write_1",
                        name="write_file",
                        arguments={"path": self.report_path, "content": body},
                    )
                ]
            )

        answer = (
            f"已完成本周日志汇总，报告写入 {self.report_path}。"
            "共 3 份日志：2 份运行成功、1 份因显存不足中断，建议把 batch_size 调小后重跑。"
        )
        return LLMReply(content=answer, raw_message={"role": "assistant", "content": answer})

    # ------------------------------------------------------------------ #
    @staticmethod
    def _with_calls(calls: list[ToolCall]) -> LLMReply:
        raw = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": __import__("json").dumps(c.arguments, ensure_ascii=False)},
                }
                for c in calls
            ],
        }
        content = "我先并发读取这三份日志，拿到真实数据后再写汇总。"
        return LLMReply(content=content, tool_calls=calls, raw_message=raw)

    def _summarize(self, tool_msgs: list[Message]) -> str:
        lines = ["# 本周运行日志汇总（离线演示桩生成）", ""]
        for msg in tool_msgs:
            text = msg.content
            m = re.match(r"\[文件\]\s*(\S+)", text)
            title = m.group(1) if m else "未知文件"
            key = [ln.strip() for ln in text.splitlines() if re.search(r"acc=|ERROR|done", ln)]
            lines.append(f"## {title}")
            lines.extend(f"- {ln}" for ln in key[:5])
            lines.append("")
        return "\n".join(lines)
