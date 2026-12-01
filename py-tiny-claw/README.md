# TinyClaw —— 微型编程智能体（终端版）

《AI 智能体开发基础》期中考试大作业：在终端里用一句话下达任务，TinyClaw 自主完成
读文件、写文件、执行命令，并把结论汇报给助教。

## 快速开始

1. 安装依赖（只有一个第三方库）：

   ```bash
   pip install requests
   ```

2. 配置 Key：把 `.env.example` 复制成 `.env`，填入自己的 DeepSeek Key：

   ```
   DEEPSEEK_API_KEY=sk-你的Key
   DEEPSEEK_MODEL=deepseek-chat
   DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
   ```

3. 运行（在 py-tiny-claw 目录下）：

   ```bash
   python -m cmd.claw.main          # 联网运行
   python -m cmd.claw.main --fast   # 关闭慢思考（单阶段 ReAct）
   python -m cmd.claw.main --demo   # 断网演示（内置桩模型，不联网）
   ```

4. 示例输入（输入 `exit` 退出）：

   ```
   读取 logs/run_101.log、logs/run_102.log、logs/run_103.log 三份日志，归纳每份的运行结论，汇总后写进 reports/weekly_summary.md
   把 config.yaml 里的 batch_size 从 128 改成 32，然后用 check_hw.py 校验 101 和 103 的模型文件是否存在
   ```

## 四项任务的实现位置

| 任务 | 位置 | 说明 |
| --- | --- | --- |
| 终端对话模式 | `cmd/claw/main.py` | `input()` 循环，`exit` 退出；模型调用失败只提示不退出；会话自动存到 `workspace/logs/` |
| 两阶段 ReAct（慢思考） | `internal/engine/loop.py` | 第一阶段不传 tools 只做规划；第二阶段"思考→行动→观察"循环，`max_turns=12` |
| 工具与 Registry | `internal/tools/` | 四工具登记/查找/统一执行；所有异常在 `Registry.execute` 收口回灌模型；路径沙箱 |
| 只读并发、涉写串行 | `internal/tools/registry.py` | `execute_batch`：连续只读调用线程池并发，涉写调用单独串行；结果按调用顺序回填 |

## 目录结构

```
py-tiny-claw/
├── cmd/claw/main.py          # 终端入口
├── internal/
│   ├── schema/message.py     # Message / ToolCall / ToolResult / Tool
│   ├── engine/loop.py        # 两阶段 ReAct 引擎
│   ├── provider/
│   │   ├── base.py           # Provider 接口 + LLMReply + ProviderError
│   │   ├── openai.py         # DeepSeek（OpenAI 兼容）客户端，带重试退避
│   │   └── stub.py           # 断网演示桩（正式运行不用）
│   └── tools/
│       ├── base.py           # 工具基类、路径沙箱、输出截断、并发观测窗口
│       ├── registry.py       # Registry：登记、兜底、并发/串行调度
│       ├── read_file.py      # 只读
│       ├── write_file.py     # 涉写
│       ├── edit_file.py      # 涉写（精确替换）
│       └── bash.py           # 只读（查看/校验类命令）
├── workspace/                # 任务场景文件（日志、配置、校验脚本、成绩记录）
├── tests/test_tinyclaw.py    # 验收测试
└── .env.example
```

## 测试

```bash
python -m unittest tests.test_tinyclaw -v
```

覆盖：四工具注册、只读并发（3 个 200ms 读 < 0.8×3×200ms）、写后读必须读到新内容、
参数错误/文件不存在/路径越界/未知工具都不崩溃、bash 非 0 返回码、edit_file 唯一性、
两阶段 ReAct 端到端、`--fast` 跳过规划、ProviderError 不被 Registry 吞掉。

> 提交前请删除 `.env`，不要把 API Key 发出去。
