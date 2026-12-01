# internal/__init__.py
"""TinyClaw 的核心实现包。

分层与依赖方向（上层依赖下层，下层不认识上层）：

    cmd/claw/main.py          终端入口：输入输出、组装、异常兜底
        └── internal/engine       引擎：两阶段 ReAct 循环
                ├── internal/provider  模型客户端（OpenAI 兼容协议）
                └── internal/tools     Registry + 四个工具
                        └── internal/schema  三方共用的数据结构
"""
