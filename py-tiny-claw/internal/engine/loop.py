# internal/engine/loop.py
"""AgentEngine：两阶段 ReAct 主循环。

对应 Go 版 internal/engine/loop.go。

第一阶段（慢思考 / 规划）：只把任务交给模型，**不传 tools**。
    模型没法调工具，就只能先把任务想清楚，输出"目标 / 步骤 / 风险"。
第二阶段（行动 / ReAct）：挂上 tools，循环执行"思考 → 行动 → 观察"：
    模型每一轮要么给出工具调用（行动），要么给出最终回答（结束）；
    工具结果以 role=tool 的消息回灌，模型据此决定下一步。

两阶段共用同一份消息历史：规划以 assistant 消息写进历史，
所以第二阶段"记得"自己第一阶段想清楚了什么——"谋"与"动"分开但不脱节。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from internal.provider.base import LLMProvider, LLMReply
from internal.schema import Message, ToolCall, ToolResult
from internal.tools.registry import Registry

PLAN_PROMPT = """你是 TinyClaw 的"规划器"。现在只做思考，不能调用任何工具。

请针对用户的任务输出一份简短规划（不超过 250 字），严格包含三行小标题：
目标：用一句话复述用户到底要什么产物。
步骤：用 1) 2) 3) 编号列出要做的事，写清楚每一步用哪个工具、读或写哪个文件。
风险：指出容易出错的地方（例如文件不存在、路径写错、需要先读后写、命令有副作用）。

注意：只输出规划正文，不要写"我是规划器/我不能调用工具"之类的说明或免责声明——这个说明由系统负责；
也不要在规划里编造任何文件内容，文件内容必须留到行动阶段用 read_file 读取。"""

ACT_PROMPT = """你是 TinyClaw，一个在终端里工作的微型编程智能体，当前工作目录是 workspace。

行为准则：
1. 说到做到：凡涉及文件内容，必须先 read_file 读，再依据真实内容作答，严禁凭空编造。
2. 遵守上面的规划：按步骤执行；若实际情况与规划不符，可以在思考中说明并调整。
3. 一轮可以同时发起多个 read_file（它们会并发执行）；但只要涉及 write_file / edit_file，
   就要等读取结果都回来以后再写，避免"边写边读"读到旧内容。
4. 工具结果以 ERROR: 开头表示失败，请读懂错误信息、修正参数后重试，不要假装成功。
5. 全部完成后，用中文给出简明结论：做了哪些操作、结果写到了哪个文件、关键数据是什么。"""


@dataclass
class TurnRecord:
    """一轮工具调用的记录，供终端打印和报告复盘使用。"""

    turn: int
    thought: str
    calls: list[ToolCall]
    results: list[ToolResult]
    mode: str  # concurrent / serial / mixed / single
    wall_time: float

    def summary(self) -> str:
        ok = sum(1 for r in self.results if r.ok)
        return (
            f"第 {self.turn} 轮 [{self.mode}] {len(self.calls)} 个工具调用，"
            f"成功 {ok}，用时 {self.wall_time:.2f}s"
        )


@dataclass
class AgentRun:
    """一次完整任务运行的结果。"""

    plan: str = ""
    answer: str = ""
    turns: list[TurnRecord] = field(default_factory=list)

    @property
    def tool_time(self) -> float:
        return sum(t.wall_time for t in self.turns)


class AgentEngine:
    def __init__(
        self,
        llm_provider: LLMProvider,
        registry: Registry,
        work_dir: str = "workspace",
        slow_thinking: bool = True,
        max_turns: int = 12,
        verbose: bool = True,
    ) -> None:
        self.provider = llm_provider
        self.registry = registry
        self.work_dir = work_dir
        self.slow_thinking = slow_thinking
        self.max_turns = max_turns
        self.verbose = verbose
        # 跨任务的对话历史（只保留"用户输入 + 最终回答"，保证 tool 消息不会残缺）
        self.history: list[Message] = []

    # ------------------------------------------------------------------ #
    def run(self, user_input: str) -> AgentRun:
        run = AgentRun()
        print(f"\n👤 你: {user_input}", flush=True)

        # ---------------- 第一阶段：慢思考（规划，不挂工具） ---------------- #
        plan = ""
        if self.slow_thinking:
            plan_msgs = [
                Message(role="system", content=PLAN_PROMPT),
                *self.history,
                Message(role="user", content=user_input),
            ]
            plan_reply = self.provider.chat(plan_msgs, tools=None)
            plan = (plan_reply.content or "").strip() or "（规划为空，直接进入行动阶段）"
            run.plan = plan
            self._section("🧠 第一阶段 · 慢思考（规划，不调用工具）", plan)

        # ---------------- 第二阶段：ReAct 行动循环 ---------------- #
        # 规划放进 system 提示词而不是再追加一条 assistant 消息：
        # 直接把"规划原话"当成上一句 assistant 回复，模型容易接着"演规划器"、
        # 只复述计划不调工具（实测踩过这个坑，见报告的"遇到的问题"）。
        system_prompt = ACT_PROMPT
        if plan:
            system_prompt += f"\n\n【第一阶段你已经写好的规划（现在进入行动阶段，按它执行）】\n{plan}"

        msgs: list[Message] = [Message(role="system", content=system_prompt)]
        msgs.extend(self.history)
        msgs.append(Message(role="user", content=user_input))

        nudged = False
        turn = 0
        while turn < self.max_turns:
            turn += 1
            reply: LLMReply = self.provider.chat(msgs, tools=self.registry.schemas())
            msgs.append(self._assistant_message(reply))

            if not reply.has_tool_calls:
                text = (reply.content or "").strip()
                # 兜底：模型只"说"不"做"（常见于把规划又复述一遍），提醒它一次再继续
                if plan and not nudged and not run.turns:
                    nudged = True
                    self._section("⚠️  模型只给了文字、没有调用工具，提醒它开始执行", text)
                    msgs.append(
                        Message(
                            role="user",
                            content=(
                                "请直接开始执行上面的规划：需要读文件就调用 read_file，"
                                "需要改/写文件就调用 edit_file 或 write_file，"
                                "需要跑命令就调用 bash。不要只复述计划，也不要说自己不能调用工具。"
                            ),
                        )
                    )
                    continue
                run.answer = text
                self._section("✅ 最终回答", run.answer)
                break

            self._section(f"🔧 第 {turn} 轮 · 行动（{len(reply.tool_calls)} 个工具调用）",
                          _format_calls(reply.tool_calls))
            started = time.perf_counter()
            results = self.registry.execute_batch(
                reply.tool_calls, on_done=self._print_result if self.verbose else None
            )
            wall = time.perf_counter() - started

            msgs.extend(r.to_message() for r in results)
            record = TurnRecord(turn, reply.content, reply.tool_calls, results,
                                _mode_of(reply.tool_calls, self.registry), wall)
            run.turns.append(record)
            if self.verbose:
                print(f"     ⏱  {record.summary()}", flush=True)
        else:
            run.answer = f"已达到最大轮数 {self.max_turns}，任务未完成。"
            self._section("⚠️  轮数上限", run.answer)

        # 只把"用户输入 + 最终回答"写回长期历史，避免历史无限膨胀、也避免残留 tool 消息
        self.history.extend([Message(role="user", content=user_input),
                             Message(role="assistant", content=run.answer)])
        self.history = self.history[-6:]
        return run

    # ------------------------------------------------------------------ #
    # 终端输出
    # ------------------------------------------------------------------ #
    @staticmethod
    def _section(title: str, body: str) -> None:
        print(f"\n{'─' * 64}\n{title}\n{'─' * 64}", flush=True)
        for line in (body or "").splitlines():
            print(f"   {line}", flush=True)

    @staticmethod
    def _print_result(result: ToolResult) -> None:
        flag = "✔" if result.ok else "✘"
        preview = "\n        ".join(result.content.splitlines()[:6])
        print(f"     {flag} [{result.name}] {result.elapsed:.3f}s\n        {preview}", flush=True)

    @staticmethod
    def _assistant_message(reply: LLMReply) -> Message:
        """把模型回复转成可回传的消息：tool_calls 必须原样保留（含 id / type / function）。"""
        raw_calls = (reply.raw_message or {}).get("tool_calls") or []
        return Message(
            role="assistant",
            content=reply.content or "",
            tool_calls=raw_calls if raw_calls else [],
        )


# ---------------------------------------------------------------------- #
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
