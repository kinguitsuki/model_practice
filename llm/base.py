from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


class LLMResponseError(RuntimeError):
    """LLM から使える本文が返らなかった(拒否・本文なしなど)。"""


@dataclass
class LLMResponse:
    content: str
    input_tokens: int
    output_tokens: int
    model: str
    stop_reason: Optional[str] = None  # "end_turn" | "max_tokens" | "stop_sequence" など

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class BaseLLM(ABC):
    """LLMプロバイダーの抽象インターフェース。
    Claude以外のモデル (OpenAI, Gemini等) に切り替えるときは
    このクラスを継承して generate() / chat() を実装するだけでよい。
    """

    @abstractmethod
    def generate(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        """シングルターンの生成。"""

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        stop_sequences: Optional[list[str]] = None,
    ) -> LLMResponse:
        """マルチターン対話。messages は [{"role": "user"|"assistant", "content": "..."}] 形式。
        stop_sequences の文字列が出力されたら、そこで生成を打ち切る(その文字列は含まれない)。"""
