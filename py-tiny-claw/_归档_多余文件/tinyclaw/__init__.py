"""TinyClaw —— 微型编程智能体（终端版）。

包内按职责分层：
    tinyclaw/schema   消息、工具定义、工具结果等数据结构
    tinyclaw/provider LLM 提供方（本实验使用兼容 OpenAI Chat Completions 协议的在线接口）
    tinyclaw/tools    四个内置工具 + 注册中心 Registry
    tinyclaw/engine   两阶段 ReAct 引擎（慢思考 + 行动循环）
"""

__version__ = "1.0.0"
