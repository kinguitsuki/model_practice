import logging
from typing import Optional

from config.settings import settings
from .base import BaseLLM, LLMResponse, LLMResponseError

logger = logging.getLogger(__name__)


class ClaudeLLM(BaseLLM):
    """Anthropic Claude API のラッパー。
    プロンプトキャッシュ (cache_control) を使うと
    長い system プロンプトの再利用コストを削減できる。
    """

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY が設定されていません。"
                " .env ファイルに ANTHROPIC_API_KEY=sk-ant-... を記述してください。"
            )
        import anthropic  # 使う時に読み込む(未導入・読込不可の環境でもテストが動くように)
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.claude_model

    def generate(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        return self.chat(
            messages=[{"role": "user", "content": prompt}],
            system=system,
        )

    def chat(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        stop_sequences: Optional[list[str]] = None,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self._model,
            "max_tokens": settings.max_tokens,
            "messages": messages,
        }
        if system:
            # system プロンプトにキャッシュを付与してコスト削減
            kwargs["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        if stop_sequences:
            kwargs["stop_sequences"] = stop_sequences

        response = self._client.messages.create(**kwargs)
        stop_reason = response.stop_reason
        if stop_reason == "refusal":
            raise LLMResponseError("モデルが回答を拒否しました (stop_reason=refusal)")
        # content には thinking など text 以外のブロックも入るため、text だけをつなぐ
        text = "".join(b.text for b in response.content if b.type == "text")
        if not text.strip():
            raise LLMResponseError(f"応答に本文がありません (stop_reason={stop_reason})")
        if stop_reason == "max_tokens":
            logger.warning("出力が MAX_TOKENS=%d に達し、途中で切れています", settings.max_tokens)

        return LLMResponse(
            content=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=self._model,
            stop_reason=stop_reason,
        )
