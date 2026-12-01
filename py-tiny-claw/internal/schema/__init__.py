# internal/schema/__init__.py
"""三方共用的数据结构。"""

from internal.schema.message import (
    Message,
    Tool,
    ToolCall,
    ToolResult,
    parse_arguments,
)

__all__ = ["Message", "Tool", "ToolCall", "ToolResult", "parse_arguments"]
