from dataclasses import dataclass, field
from typing import List

from .document_loader import Document


@dataclass
class Chunk:
    """Document を分割した小単位。埋め込みの入力になる。"""

    content: str
    metadata: dict = field(default_factory=dict)
    chunk_id: int = 0


class RecursiveTextChunker:
    """再帰的テキスト分割。

    LangChain の RecursiveCharacterTextSplitter と同等のロジックを
    スクラッチ実装。段落 → 文 → 単語の順に分割点を探し、
    意味のある単位でチャンクを作る。

    chunk_size    : 1 チャンクの最大文字数
    chunk_overlap : 前チャンクとの重複文字数の上限（文脈の連続性を保つ）。
                    chunk_size を超える場合は、重複のほうを短くする
    """

    _SEPARATORS = ["\n\n", "\n", "。", ".", "、", ",", " ", ""]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size は 1 以上にしてください: {chunk_size}")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                "chunk_overlap は 0 以上 chunk_size 未満にしてください: "
                f"chunk_overlap={chunk_overlap}, chunk_size={chunk_size}"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, documents: List[Document]) -> List[Chunk]:
        chunks: List[Chunk] = []
        chunk_id = 0
        for doc in documents:
            for text in self._split_text(doc.content):
                if text.strip():
                    chunks.append(
                        Chunk(
                            content=text.strip(),
                            metadata=doc.metadata.copy(),
                            chunk_id=chunk_id,
                        )
                    )
                    chunk_id += 1
        return chunks

    # ── プライベート ──────────────────────────────────────────

    def _split_text(self, text: str) -> List[str]:
        return self._recursive_split(text, self._SEPARATORS)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # 有効な区切り文字を探す
        separator = ""
        remaining_seps = list(separators)
        for sep in separators:
            if sep == "" or sep in text:
                separator = sep
                remaining_seps = separators[separators.index(sep) + 1:]
                break

        if not separator:
            return self._split_fixed_width(text)

        chunks: List[str] = []
        current = ""

        for part in text.split(separator):
            candidate = (current + separator + part) if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue
            if not part.strip():
                continue  # 重複部分だけのチャンクを作らない

            tail = self._overlap_tail(current)
            if current:
                chunks.append(current)

            if len(part) <= self.chunk_size:
                current = self._prepend_tail(tail, separator, part)
            else:
                # 1 つの部分がチャンクサイズを超えるなら、次の区切り文字で再帰分割する
                pieces = self._recursive_split(part, remaining_seps)
                pieces[0] = self._prepend_tail(tail, separator, pieces[0])
                chunks.extend(pieces[:-1])
                current = pieces[-1]  # 最後の断片は、続く部分とまとめられる

        if current:
            chunks.append(current)

        return chunks

    def _split_fixed_width(self, text: str) -> List[str]:
        """最終手段: 固定幅で分割する。"""
        step = self.chunk_size - self.chunk_overlap
        chunks: List[str] = []
        for i in range(0, len(text), step):
            chunks.append(text[i : i + self.chunk_size])
            if i + self.chunk_size >= len(text):
                break
        return chunks

    def _overlap_tail(self, text: str) -> str:
        # text[-0:] は全文になるため、0 は別扱いにする
        return text[-self.chunk_overlap:] if self.chunk_overlap else ""

    def _prepend_tail(self, tail: str, separator: str, text: str) -> str:
        """前チャンクの末尾を先頭に付ける。上限を超える分は重複のほうを削る。"""
        room = self.chunk_size - len(separator) - len(text)
        tail = tail[-room:].lstrip(separator) if room > 0 else ""
        return tail + separator + text if tail else text
