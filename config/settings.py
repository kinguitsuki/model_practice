from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # ── LLM ──────────────────────────────────────────────────
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5-6"
    max_tokens: int = 4096

    # ── RAG ──────────────────────────────────────────────────
    # 日本語・多言語対応の軽量 E5 埋め込みモデル
    embedding_model: str = "intfloat/multilingual-e5-base"
    chunk_size: int = Field(default=512, gt=0)
    chunk_overlap: int = Field(default=64, ge=0)
    top_k: int = 5
    # 検索対象の文書フォルダ。API の /index/build はこの配下だけを受け付ける
    knowledge_base_path: str = "knowledge_base"

    # ── ベクトルストア ──────────────────────────────────────
    vector_store_path: str = "vector_store"

    # ── エージェント ────────────────────────────────────────
    max_iterations: int = 10
    memory_window: int = 10       # 保持する直近ターン数

    # ── REST API ────────────────────────────────────────────
    max_sessions: int = Field(default=100, gt=0)  # 超えたら最も古く使われたものを破棄

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP は CHUNK_SIZE 未満にしてください: "
                f"CHUNK_OVERLAP={self.chunk_overlap}, CHUNK_SIZE={self.chunk_size}"
            )
        return self


def resolve_path(path: str | Path) -> Path:
    """相対パスを、実行場所ではなくプロジェクトルート基準の絶対パスにする。"""
    return PROJECT_ROOT / path


settings = Settings()
