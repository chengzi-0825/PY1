"""两阶段 ReAct 引擎：先慢思考（规划），再行动（思考 → 行动 → 观察循环）。

第一阶段 Plan：只把任务交给模型做分析和规划，不传工具，输出可核查的计划；
第二阶段 Act ：挂上工具进入 ReAct 循环，每一轮 思考→行动→观察，直到模型不再请求工具。

两阶段共用同一份消息历史（plan 的内容以 assistant 消息写入），因此第二阶段"记得"自己
第一阶段想清楚了什么——这正是"谋"与"动"分离又不脱节的关键。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from tinyclaw.provider import LLMReply, OpenAICompatProvider
from tinyclaw.schema import Message, ToolCall, ToolResult
from tinyclaw.tools import Registry

PLAN_PROMPT = """你是 TinyClaw 的"规划器"。现在只做思考，不能调用任何工具。

请针对用户的任务输出一份简短规划（不超过 250 字），严格包含三行小标题：
目标：用一句话复述用户到底要什么产物。
步骤：用 1) 2) 3) 编号列出要做的事，写清楚每一步用哪个工具、读或写哪个文件。
风险：指出容易出错的地方（例如文件不存在、路径写错、需要先读后写）。

注意：只输出规划本身，不要编造任何文件内容——文件内容必须留到行动阶段用 read_file 读取。"""

ACT_PROMPT = """你是 TinyClaw，一个在终端里工作的微型编程智能体，工作目录是 workspace。

行为准则：
1. 说到做到：凡涉及文件内容，必须先 read_file 读，再依据真实内容作答，严禁凭空编造。
2. 遵守上面的规划：按步骤执行；若实际情况与规划不符，可以在思考中说明并调整。
3. 一轮可以同时发起多个 read_file（它们会并发执行）；但只要涉及 write_file / edit_file，
   就要等读取结果都回来以后再写，避免读到旧内容。
4. 工具报错时（结果以 ERROR: 开头），读懂错误信息，修正参数后重试，不要假装成功。
5. 全部完成后，用中文给出简明结论：做了哪些操作、结果写到了哪个文件、关键数据是什么。"""


@dataclass
class TurnRecord:
    """一轮工具调用的记录，供终端打印和日志复盘使用。"""

    turn: int
    thought: str
    calls: list[ToolCall]
    results: list[ToolResult]
    mode: str  # concurrent / serial / mixed
    wall_time: float

    def summary(self) -> str:
        ok = sum(1 for r in self.results if r.ok)
        return f"Turn {self.turn} [{self.mode}] {len(self.calls)} 个工具调用，成功 {ok}，用时 {self.wall_time:.2f}s"


@dataclass
class AgentRun:
    """一次完整任务运行的结果。"""

    plan: str = ""
    answer: str = ""
    turns: list[TurnRecord] = field(default_factory=list)

    @property
    def total_time(self) -> float:
        return sum(t.wall_time for t in self.turns)


class AgentEngine:
    def __init__(
        self,
        provider: OpenAICompatProvider,
        registry: Registry,
        max_turns: int = 12,
        verbose: bool = True,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.max_turns = max_turns
        self.verbose = verbose
        self.history: list[Message] = []  # 跨任务保留的对话历史，支持多轮追问

    # ------------------------------------------------------------------ #
    def run(self, user_input: str) -> AgentRun:
        run = AgentRun()
        self._log_user(user_input)

        # ---------------- 第一阶段：慢思考（规划，不挂工具） ---------------- #
        plan_msgs = self.history + [
            Message(role="system", content=PLAN_PROMPT),
            Message(role="user", content=user_input),
        ]
        plan_reply = self.provider.chat(plan_msgs, tools=None)
        run.plan = plan_reply.content or "（规划为空，直接进入行动阶段）"
        self._print_section("🧠 第一阶段 · 慢思考（规划）", run.plan)

        # 规划与用户输入一起写入历史，第二阶段据此行动
        msgs: list[Message] = self.history + [
            Message(role="user", content=user_input),
            Message(role="assistant", content=f"【我的规划】\n{run.plan}"),
        ]

        # ---------------- 第二阶段：ReAct 行动循环 ---------------- #
        msgs.append(Message(role="system", content=ACT_PROMPT))
        for turn in range(1, self.max_turns + 1):
            reply: LLMReply = self.provider.chat(msgs, tools=self.registry.schemas())
            msgs.append(_assistant_message(reply))

            if not reply.has_tool_calls:
                run.answer = reply.content
                self._print_section(f"✅ 最终回答（第 {turn} 轮，无工具调用）", run.answer)
                break

            self._print_section(f"🔧 第 {turn} 轮 · 行动", _format_calls(reply.tool_calls))
            started = time.perf_counter()
            results = self.registry.execute_batch(
                reply.tool_calls, on_done=self._print_result if self.verbose else None
            )
            wall = time.perf_counter() - started

            msgs.extend(r.to_message() for r in results)
            mode = _mode_of(reply.tool_calls, self.registry)
            record = TurnRecord(turn, reply.content, reply.tool_calls, results, mode, wall)
            run.turns.append(record)
            if self.verbose:
                print(f"     ⏱  {record.summary()}", flush=True)
        else:
            run.answer = f"已达到最大轮数 {self.max_turns}，任务未完成。"
            self._print_section("⚠️  轮数上限", run.answer)

        # 只把"用户输入 + 规划 + 最终回答"写回长期历史，避免历史无限膨胀
        msgs.append(Message(role="assistant", content=run.answer))
        self.history = msgs[-8:]
        return run

    # ------------------------------------------------------------------ #
    # 终端输出
    # ------------------------------------------------------------------ #
    @staticmethod
    def _log_user(text: str) -> None:
        print(f"\n👤 你: {text}", flush=True)

    @staticmethod
    def _print_section(title: str, body: str) -> None:
        print(f"\n{'─' * 60}\n{title}\n{'─' * 60}", flush=True)
        for line in (body or "").splitlines():
            print(f"   {line}", flush=True)

    @staticmethod
    def _print_result(result: ToolResult) -> None:
        flag = "✔" if result.ok else "✘"
        first_lines = result.content.splitlines()[:6]
        preview = "\n        ".join(first_lines)
        print(
            f"     {flag} [{result.name}] {result.elapsed:.2f}s\n        {preview}",
            flush=True,
        )


# ---------------------------------------------------------------------- #
def _assistant_message(reply: LLMReply) -> Message:
    """把模型回复转成可回传的消息；tool_calls 保持原样（含 id/type/function）。"""
    raw_calls = reply.raw_message.get("tool_calls") or []
    return Message(
        role="assistant",
        content=reply.content or "",
        tool_calls=raw_calls if raw_calls else [],
    )


def _format_calls(calls: list[ToolCall]) -> str:
    lines = []
    for i, c in enumerate(calls, 1):
        args = json.dumps(c.arguments, ensure_ascii=False)
        if len(args) > 160:
            args = args[:160] + "…"
        lines.append(f"{i}. {c.name} {args}")
    return "\n".join(lines)


def _mode_of(calls: list[ToolCall], registry: Registry) -> str:
    reads = [c for c in calls if registry.is_read_only(c)]
    writes = [c for c in calls if not registry.is_read_only(c)]
    if reads and writes:
        return "mixed"
    if len(reads) > 1:
        return "concurrent"
    if writes:
        return "serial"
    return "single"
