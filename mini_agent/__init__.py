"""一个手写工具调用循环。"""


class AgentError(Exception):
    """可以直接展示给用户的运行时错误。"""


class ToolRejected(ValueError):
    """工具确认未执行请求的变更，且错误说明可安全回传给模型。"""
