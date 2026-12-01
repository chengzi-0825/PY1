# cmd/claw/main.py
# 对应 Go 版: cmd/claw/main.go
# 第 8 章 + 期中大作业：把前八章的内容组合成一个可在终端里对话的 TinyClaw。
#
# 运行方式（在 py-tiny-claw 目录下）:
#     python -m cmd.claw.main              # 正常联网运行（读取 .env 里的 DEEPSEEK_API_KEY）
#     python -m cmd.claw.main --fast       # 关闭慢思考（单阶段 ReAct）
#     python -m cmd.claw.main --demo       # 断网演示：用内置桩模型，不联网
"""终端入口：解析参数 → 组装 Provider / Registry / Engine → 进入对话循环。

这一层很薄，只干三件事：
1. 读 .env、建好四个工具和 Registry；
2. 循环读入用户输入，每输入一句话跑一次智能体，输入 exit 退出；
3. 兜底：模型调用失败只提示、不退出；工具报错已经在 Registry 里兜住，回灌给模型。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from internal.engine.loop import AgentEngine
from internal.provider.base import ProviderError
from internal.provider.openai import DEFAULT_MODEL, new_deepseek_provider
from internal.tools.bash import BashTool
from internal.tools.edit_file import EditFileTool
from internal.tools.read_file import ReadFileTool
from internal.tools.registry import new_registry
from internal.tools.write_file import WriteFileTool

BANNER = "💻 终端模式已启动，输入你的问题（输入 exit 退出）"


# --------------------------------------------------------------------------- #
# .env 读取（不额外引入第三方依赖）
# --------------------------------------------------------------------------- #
def load_dotenv(path: Path) -> None:
    """极简 .env 读取，避免为一行配置引入第三方依赖。

    注意用 encoding="utf-8-sig"：Windows 上用 PowerShell 的 Set-Content 写出来的
    .env 带 BOM，用普通 utf-8 读会在第一个键名前多出一个 \\ufeff，
    导致 DEEPSEEK_API_KEY 读不到、程序一启动就报"缺少 API Key"。
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip().lstrip("\ufeff"), value.strip().strip("'\""))


class Tee:
    """把终端输出同时写进日志文件，方便直接拿会话记录当作业证据。"""

    def __init__(self, stream, file) -> None:
        self._stream = stream
        self._file = file

    def write(self, data: str) -> int:
        self._file.write(data)
        self._file.flush()
        return self._stream.write(data)

    def flush(self) -> None:
        self._stream.flush()
        self._file.flush()

    def isatty(self) -> bool:  # 有些库会检查
        return False


def build_engine(work_dir: Path, slow_thinking: bool, verbose: bool, demo: bool) -> AgentEngine:
    registry = new_registry(max_workers=8)
    registry.register(ReadFileTool(str(work_dir)))
    registry.register(WriteFileTool(str(work_dir)))
    registry.register(EditFileTool(str(work_dir)))
    registry.register(BashTool(str(work_dir)))

    if demo:
        from internal.provider.stub import StubProvider

        provider = StubProvider()
    else:
        provider = new_deepseek_provider(os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL))

    return AgentEngine(provider, registry, str(work_dir), slow_thinking, verbose=verbose)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinyclaw", description="微型编程智能体 TinyClaw（终端版）")
    parser.add_argument("--workspace", default="", help="工作目录，默认 py-tiny-claw/workspace")
    parser.add_argument("--fast", action="store_true", help="关闭慢思考，只跑单阶段 ReAct")
    parser.add_argument("--quiet", action="store_true", help="只打印最终回答")
    parser.add_argument("--demo", action="store_true", help="断网演示：使用内置桩模型，不联网")
    parser.add_argument("--no-log", action="store_true", help="不把会话写入 workspace/logs")
    args = parser.parse_args(argv)

    load_dotenv(PROJECT_ROOT / ".env")
    work_dir = Path(args.workspace).resolve() if args.workspace else PROJECT_ROOT / "workspace"
    work_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s",
                        datefmt="%Y/%m/%d %H:%M:%S")

    try:
        engine = build_engine(work_dir, not args.fast, not args.quiet, args.demo)
    except ProviderError as exc:
        print(f"❌ 启动失败：{exc}", file=sys.stderr)
        return 1

    # 会话日志：workspace/logs/session_YYYYmmdd_HHMMSS.log
    log_file = None
    real_stdout = sys.stdout
    if not args.no_log:
        log_dir = work_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.log",
                        "w", encoding="utf-8")
        sys.stdout = Tee(real_stdout, log_file)

    try:
        print(BANNER, flush=True)
        print(f"   工作目录：{work_dir}", flush=True)
        print(f"   模型：{'内置演示桩（离线）' if args.demo else engine.provider.model}"
              f"　慢思考：{'开' if engine.slow_thinking else '关'}"
              f"　工具：{', '.join(engine.registry.names())}\n", flush=True)

        while True:  # 任务 1：终端对话循环
            try:
                user_input = input("👤 你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 再见")
                break

            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                print("👋 再见")
                break

            try:
                engine.run(user_input)
            except ProviderError as exc:
                # 网络/服务错误不属于工具错误：提示用户后可继续输入，而不是让进程退出
                print(f"\n⚠️  模型调用失败：{exc}\n请检查网络或 .env 配置后重新输入。", flush=True)
            except KeyboardInterrupt:
                print("\n（已中断当前任务，可继续输入）", flush=True)
    finally:
        if log_file is not None:
            sys.stdout = real_stdout
            log_file.close()
            print(f"\n📝 本次会话已保存：{log_file.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
