from collections import deque
from dataclasses import dataclass
from typing import Deque, List

from config.settings import require_positive_int, settings


@dataclass
class Message:
    role: str    # "user" | "assistant"
    content: str


class ConversationMemory:
    """スライディングウィンドウ方式の会話履歴。

    max_window ターン分 (user + assistant のペア) だけ保持し、
    古い履歴は破棄する。これによりトークン数を制御しつつ
    直近の文脈は維持できる。
    """

    def __init__(self, max_window: int | None = None) -> None:
        window = require_positive_int(
            "max_window", settings.memory_window if max_window is None else max_window
        )
        # 1 ターン = 2 メッセージ。上限を超えると、追加のたびに古いものから捨てられる
        self._history: Deque[Message] = deque(maxlen=window * 2)

    def add(self, role: str, content: str) -> None:
        self._history.append(Message(role=role, content=content))

    def get_messages(self) -> List[dict]:
        """Anthropic API 形式 (role / content 辞書のリスト) で返す。"""
        return [{"role": m.role, "content": m.content} for m in self._history]

    def clear(self) -> None:
        self._history.clear()

    @property
    def turn_count(self) -> int:
        """保持しているターン数(捨てた分は含まない)。"""
        return sum(1 for m in self._history if m.role == "user")
