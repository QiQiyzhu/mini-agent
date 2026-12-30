"""组装模型输入时只丢弃完整的旧问答，当前工具调用与结果必须一一对应。"""

from dataclasses import dataclass

from . import AgentError
from .protocol import encode


@dataclass
class Context:
    system: str
    history: list[dict]
    current: list[dict]
    schemas: list[dict]
    budget: int
    dropped_pairs: int = 0

    def prepare(self) -> tuple[list[dict], int]:
        """用与适配器相同的编码估算 messages 和 tools 的字节数。"""
        while True:
            messages = [
                {"role": "system", "content": self.system},
                *self.history,
                *self.current,
            ]
            size = len(encode({"messages": messages, "tools": self.schemas}))
            if size <= self.budget:
                return messages, size
            if not self.history:
                raise AgentError(
                    "当前问题和工具记录已超出上下文预算，请缩短问题或分步处理"
                )
            del self.history[:2]
            self.dropped_pairs += 1
