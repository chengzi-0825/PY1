"""check_hw.py —— 助教用来检查学生模型文件是否交齐的小脚本。

用法：python check_hw.py 101 103
退出码 0 表示全部存在，1 表示有缺失。
"""

import sys
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def main(ids: list[str]) -> int:
    missing = []
    for sid in ids:
        target = OUTPUT_DIR / f"model_{sid}.pt"
        if target.exists():
            print(f"[OK]   {target.name} 存在，{target.stat().st_size} 字节")
        else:
            print(f"[MISS] {target.name} 缺失")
            missing.append(sid)
    if missing:
        print(f"结论：缺失 {len(missing)} 个模型文件：{', '.join(missing)}")
        return 1
    print(f"结论：{len(ids)} 个模型文件齐全")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["101", "102", "103"]))
