"""RAG パッケージ。

RAGPipeline は使う時に読み込む(PEP 562)。rag.chunker や rag.keyword だけを使う labs/ が、
設定管理(pydantic-settings)や埋め込みモデルに依存しないようにするため。
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline import RAGPipeline

__all__ = ["RAGPipeline"]


def __getattr__(name: str):
    if name == "RAGPipeline":
        from .pipeline import RAGPipeline

        return RAGPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
