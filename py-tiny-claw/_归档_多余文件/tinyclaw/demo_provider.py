"""进程内模型桩（课堂演示/自测用，不参与正式运行）。

用途：在拿不到在线 API Key 的环境（例如断网演示、答辩彩排）里，把"模型决策"换成脚本化的
决策序列，从而完整跑通 引擎 → Registry → 工具 的真实链路。工具调用、并发/串行调度、错误回灌
全部走真实代码，只有"模型说什么"是预先写好的，因此日志里测到的并发/串行耗时都是实测值。

正式运行时不要传 --demo-tools，请使用 tinyclaw.provider.OpenAICompatProvider。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from tinyclaw.provider.openai_compat import LLMReply
from tinyclaw.schema import Message, ToolCall


def _call(name: str, **arguments) -> dict:
    return {
        "id": f"call_{name}_{abs(hash(json.dumps(arguments, sort_keys=True))) % 10**8}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


class DemoProvider:
    """按"用户任务的序号"推进的脚本化模型。"""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace)
        self.task_index = -1
        self.step = 0
        self._last_user = ""

    # ------------------------------------------------------------------ #
    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        user_msgs = [m for m in messages if m.role == "user"]
        if tools is None:  # 第一阶段：只规划
            self.task_index += 1
            self.step = 0
            self._last_user = user_msgs[-1].content if user_msgs else ""
            return LLMReply(content=self._plan(self.task_index))

        script = self._script(self.task_index)
        if self.step >= len(script):
            return LLMReply(content=self._answer(self.task_index))
        raw_calls, text = script[self.step]
        self.step += 1
        calls = [
            ToolCall(id=c["id"], name=c["function"]["name"], arguments=json.loads(c["function"]["arguments"]))
            for c in raw_calls
        ]
        return LLMReply(content=text, tool_calls=calls, raw_message={"tool_calls": raw_calls} if raw_calls else {})

    # ------------------------------------------------------------------ #
    def _plan(self, idx: int) -> str:
        if idx == 0:
            return (
                "目标：汇总 101/102/103 三份运行日志，写出 reports/weekly_2026W45.md。\n"
                "步骤：1) 并发 read_file 读 logs/run_101.log、run_102.log、run_103.log；"
                "2) 依据真实内容归纳每份日志的结论与失败原因；3) write_file 写入报告。\n"
                "风险：日志里的准确率必须来自原文，不能猜；写入前必须先拿到三份读取结果，避免汇总时缺数据。"
            )
        return (
            "目标：把 config.yaml 的 random_seed 改为 2026，并用 check_hw.py 校验 101/103。\n"
            "步骤：1) read_file 读 config.yaml、read_file 读 check_hw.py；2) edit_file 改 random_seed；"
            "3) bash 执行检查脚本确认模型文件存在。\n"
            "风险：edit_file 的 old_string 必须与原文完全一致；先改配置再校验，两条命令不能并发。"
        )

    def _script(self, idx: int):
        if idx == 0:
            return [
                (
                    [
                        _call("read_file", path="logs/run_101.log"),
                        _call("read_file", path="logs/run_102.log"),
                        _call("read_file", path="logs/run_103.log"),
                    ],
                    "三份日志互不依赖，一次并发读回全部内容，避免按顺序读三遍。",
                ),
                (
                    [
                        _call(
                            "write_file",
                            path="reports/weekly_2026W45.md",
                            content=(
                                "# 2026 年第 45 周 作业 03 运行情况汇总\n\n"
                                "## 一、总体情况\n\n"
                                "- 共 3 份提交日志，2 份运行成功（101、103），1 份中断（102）。\n"
                                "- 最高测试准确率：0.931（103，王五），f1=0.928。\n"
                                "- 训练耗时区间：153s ~ 174s。\n\n"
                                "## 二、逐份结论\n\n"
                                "| 日志 | 学生 | 结果 | 关键指标 |\n"
                                "| --- | --- | --- | --- |\n"
                                "| run_101.log | 张三 | 成功 | test_acc=0.894，f1=0.887，153s |\n"
                                "| run_102.log | 李四 | 失败 | eval 阶段 CUDA out of memory，进程退出码 137 |\n"
                                "| run_103.log | 王五 | 成功 | test_acc=0.931，f1=0.928，174s |\n\n"
                                "## 三、需要提醒学生的问题\n\n"
                                "1. **李四（102）**：eval 阶段 batch_size=128 显存不足，建议改为 32 重跑；"
                                "其训练日志中 loss 波动较大，还应检查学习率。\n"
                                "2. **王五（103）**：运行正常，但作业说明缺 config 说明，请补交。\n"
                                "3. **张三（101）**：数据解析阶段第 87 行为空值已被跳过，结果可用。\n"
                            ),
                        )
                    ],
                    "三份内容已读到：101 与 103 成功、102 在 eval 阶段 OOM 中断。现在写入周报。",
                ),
            ]
        return [
            (
                [_call("read_file", path="config.yaml"), _call("read_file", path="check_hw.py")],
                "配置文件与校验脚本互不依赖，并发读取。",
            ),
            (
                [_call("edit_file", path="config.yaml", old_string="random_seed: 42", new_string="random_seed: 2026")],
                "原配置中 random_seed: 42 唯一出现，直接精确替换，其他字段不动。",
            ),
            (
                [_call("bash", command="python3 check_hw.py 101 103")],
                "改完配置后执行助教校验脚本，确认 101、103 的模型文件都在。",
            ),
        ]

    def _answer(self, idx: int) -> str:
        if idx == 0:
            return (
                "已完成本周日志汇总，报告写入 reports/weekly_2026W45.md。\n"
                "要点：3 份中 2 份成功、1 份中断；最高 test_acc=0.931（王五）；"
                "李四在 eval 阶段因 CUDA out of memory 中断（exit 137），建议把 batch_size 从 128 降到 32 后重跑。"
            )
        return (
            "config.yaml 中 random_seed 已由 42 改为 2026；"
            "check_hw.py 校验结果：101、103 均 PASS，共检查 2 份、失败 0 份。"
        )
