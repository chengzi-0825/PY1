# tests/test_tinyclaw.py
"""验收测试：不联网，直接验证四个验收点。

运行方式（在 py-tiny-claw 目录下）：
    python -m unittest tests.test_tinyclaw -v
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from internal.engine.loop import AgentEngine
from internal.provider.base import LLMReply, ProviderError
from internal.schema import Message, ToolCall, Tool
from internal.tools.bash import BashTool
from internal.tools.base import PROBE
from internal.tools.edit_file import EditFileTool
from internal.tools.read_file import ReadFileTool
from internal.tools.registry import new_registry
from internal.tools.write_file import WriteFileTool


def build_registry(root: Path):
    reg = new_registry(max_workers=8)
    reg.register(ReadFileTool(str(root)))
    reg.register(WriteFileTool(str(root)))
    reg.register(EditFileTool(str(root)))
    reg.register(BashTool(str(root)))
    return reg


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.txt").write_text("AAA\n", encoding="utf-8")
        (self.root / "b.txt").write_text("BBB\n", encoding="utf-8")
        (self.root / "c.txt").write_text("CCC\n", encoding="utf-8")
        self.reg = build_registry(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_four_tools_registered(self):
        self.assertEqual(
            sorted(self.reg.names()), ["bash", "edit_file", "read_file", "write_file"]
        )

    def test_read_only_concurrent(self):
        """3 个只读调用应当并发：总耗时 ≈ 单个调用的耗时。"""
        PROBE.reset()
        PROBE_DELAY = 0.2
        import internal.tools.base as base

        old = base.READ_DELAY
        base.READ_DELAY = PROBE_DELAY
        try:
            calls = [ToolCall(f"c{i}", "read_file", {"path": f"{n}.txt"}) for i, n in enumerate("abc")]
            started = time.perf_counter()
            results = self.reg.execute_batch(calls)
            elapsed = time.perf_counter() - started
        finally:
            base.READ_DELAY = old

        self.assertTrue(all(r.ok for r in results))
        self.assertEqual([r.call_id for r in results], ["c0", "c1", "c2"])  # 顺序必须与调用一致
        self.assertLess(elapsed, PROBE_DELAY * 3 * 0.8, f"并发未生效，耗时 {elapsed:.2f}s")
        self.assertGreaterEqual(PROBE.peak, 3, "同一时刻应至少有 3 个读操作在飞行")

    def test_write_is_serial_and_ordered(self):
        """写操作必须串行，且不能在它之前的读操作完成前执行。"""
        calls = [
            ToolCall("c1", "write_file", {"path": "d.txt", "content": "DDD"}),
            ToolCall("c2", "read_file", {"path": "d.txt"}),
        ]
        results = self.reg.execute_batch(calls)
        self.assertTrue(results[0].ok)
        self.assertIn("DDD", results[1].content)  # 读到的必须是刚写完的新内容
        self.assertEqual(results[0].call_id, "c1")

    def test_bad_arguments_do_not_crash(self):
        """参数不匹配 / 文件不存在 / 路径越界：都返回 ok=False，由引擎回灌给模型。"""
        bad = [
            ToolCall("x1", "read_file", {"nope": 1}),
            ToolCall("x2", "read_file", {"path": "missing.txt"}),
            ToolCall("x3", "read_file", {"path": "../../etc/passwd"}),
            ToolCall("x4", "no_such_tool", {}),
        ]
        for call in bad:
            res = self.reg.execute(call)
            self.assertFalse(res.ok, f"{call.name} 应该失败")
            self.assertTrue(res.content, "失败结果必须带错误信息")
            self.assertTrue(res.to_message().content.startswith("ERROR: "))

    def test_bash_nonzero_returncode_is_reported(self):
        res = self.reg.execute(ToolCall("b1", "bash", {"command": "python -c \"import sys; sys.exit(3)\""}))
        self.assertFalse(res.ok)
        self.assertIn("3", res.content)

    def test_edit_file_requires_unique_match(self):
        (self.root / "cfg.yaml").write_text("seed: 42\nseed: 42\n", encoding="utf-8")
        res = self.reg.execute(ToolCall("e1", "edit_file",
                                        {"path": "cfg.yaml", "old_string": "seed: 42", "new_string": "seed: 2026"}))
        self.assertFalse(res.ok)
        self.assertIn("2 次", res.content)


class FakeProvider:
    """按剧本返回：第 1 轮 3 个读 → 第 2 轮 1 个写 → 第 3 轮最终回答。"""

    model = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        if not tools:  # 第一阶段规划
            return LLMReply(content="目标：读三份文件并写汇总。\n步骤：1) 并发读 2) 写 3) 汇报。\n风险：不能编造。")
        tool_msgs = [m for m in messages if m.role == "tool"]
        if not tool_msgs:
            return LLMReply(
                content="先并发读三个文件。",
                tool_calls=[ToolCall(f"r{i}", "read_file", {"path": f"{n}.txt"}) for i, n in enumerate("abc")],
                raw_message={"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"r{i}", "type": "function",
                     "function": {"name": "read_file", "arguments": '{"path": "%s.txt"}' % n}}
                    for i, n in enumerate("abc")]},
            )
        if len(tool_msgs) == 3:
            return LLMReply(
                content="汇总后写入 summary.txt。",
                tool_calls=[ToolCall("w1", "write_file", {"path": "summary.txt", "content": "AAA BBB CCC"})],
                raw_message={"role": "assistant", "content": "", "tool_calls": [
                    {"id": "w1", "type": "function",
                     "function": {"name": "write_file",
                                  "arguments": '{"path": "summary.txt", "content": "AAA BBB CCC"}'}}]},
            )
        return LLMReply(content="已完成，summary.txt 内容是 AAA BBB CCC。")


class EngineTest(unittest.TestCase):
    def test_two_phase_react_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in "abc":
                (root / f"{n}.txt").write_text(n.upper() * 3 + "\n", encoding="utf-8")
            reg = build_registry(root)
            engine = AgentEngine(FakeProvider(), reg, str(root), slow_thinking=True, verbose=False)
            run = engine.run("读 abc 三个文件并写 summary.txt")

            self.assertIn("目标", run.plan)                    # 第一阶段确实做了规划
            self.assertEqual(len(run.turns), 2)                # 两轮工具调用
            self.assertEqual(run.turns[0].mode, "concurrent")  # 第 1 轮并发
            self.assertEqual(run.turns[1].mode, "serial")      # 第 2 轮串行写
            self.assertIn("AAA", (root / "summary.txt").read_text(encoding="utf-8"))
            self.assertIn("已完成", run.answer)

    def test_fast_mode_skips_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in "abc":
                (root / f"{n}.txt").write_text("x", encoding="utf-8")
            reg = build_registry(root)
            engine = AgentEngine(FakeProvider(), reg, str(root), slow_thinking=False, verbose=False)
            run = engine.run("读 abc 写 summary.txt")
            self.assertEqual(run.plan, "")
            self.assertEqual(len(run.turns), 2)

    def test_provider_error_is_not_swallowed_by_registry(self):
        class BrokenProvider:
            model = "broken"

            def chat(self, messages, tools=None):
                raise ProviderError("网络断了")

        with tempfile.TemporaryDirectory() as tmp:
            engine = AgentEngine(BrokenProvider(), build_registry(Path(tmp)), tmp, verbose=False)
            with self.assertRaises(ProviderError):  # 该错误交给终端层处理，而不是当成工具错误
                engine.run("随便说点什么")


if __name__ == "__main__":
    unittest.main(verbosity=2)
