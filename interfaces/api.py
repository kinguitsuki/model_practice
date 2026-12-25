"""FastAPI による REST API インターフェース。
python main.py --mode api で起動する (デフォルト: 127.0.0.1:8000)。

認証は無いので、既定では自分の PC からしか接続できない。

エンドポイント一覧:
    POST   /chat                 : エージェントとのチャット
    POST   /index/build          : RAG インデックスの再構築 (ナレッジベース配下のみ)
    DELETE /session/{session_id} : セッションの破棄
    GET    /health               : ヘルスチェック
    GET    /docs                 : Swagger UI (自動生成)

LLM 呼び出しや埋め込みは同期処理で時間がかかる。async def の中で呼ぶとサーバー全体が
止まるため、これらのエンドポイントは def にして FastAPI のスレッドプールで動かす。
複数スレッドから触る状態(セッション・RAG)はロックで守る。
"""
from __future__ import annotations

import logging
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Annotated, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from agent.core.agent import ReActAgent
from config.settings import resolve_path, settings
from interfaces.cli import build_agent, setup_rag
from rag.pipeline import EmptyCorpusError, RAGPipeline

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Agent API",
    description="RAG + ReAct 搭載 AI エージェント REST API",
    version="1.0.0",
)

# ── 共有の RAG (埋め込みモデルは重いので 1 つだけ持つ) ───────────────────
_rag: Optional[RAGPipeline] = None
_rag_lock = Lock()


def _get_rag() -> RAGPipeline:
    global _rag
    with _rag_lock:
        if _rag is None:
            _rag = setup_rag()
        return _rag


# ── セッション管理 (簡易インメモリ・LRU) ─────────────────────────────────
@dataclass
class _Session:
    agent: ReActAgent
    # 同じセッションの会話履歴を、同時リクエストで壊さないためのロック
    lock: Lock = field(default_factory=Lock)


_sessions: OrderedDict[str, _Session] = OrderedDict()  # 末尾ほど最近使われた
_sessions_lock = Lock()


def _get_session(session_id: str) -> _Session:
    with _sessions_lock:
        if session_id in _sessions:
            _sessions.move_to_end(session_id)
            return _sessions[session_id]

    rag = _get_rag()  # 初回は遅いので、_sessions_lock の外で読み込む
    with _sessions_lock:
        if session_id not in _sessions:
            _sessions[session_id] = _Session(build_agent(verbose=False, rag=rag))
            while len(_sessions) > settings.max_sessions:
                _sessions.popitem(last=False)
        _sessions.move_to_end(session_id)
        return _sessions[session_id]


# ── 入力の検証 ────────────────────────────────────────────────────────────
def _resolve_docs_path(docs_path: Optional[str]) -> Path:
    """docs_path をナレッジベース配下の実在パスに解決する。外を指すものは 400。

    任意のパスを許すと、サーバー上のファイルを索引に入れて /chat で読み出せてしまう。
    """
    base = resolve_path(settings.knowledge_base_path)
    if docs_path is None:
        return base
    denied = HTTPException(status_code=400, detail="docs_path はナレッジベース配下を指定してください。")
    try:
        # 先に文字列だけで判定する。resolve() はネットワークパス(\\host\share)に接続しうるため
        path = Path(os.path.abspath(resolve_path(docs_path)))
        if not path.is_relative_to(os.path.abspath(base)):
            raise denied
        # 次に、シンボリックリンクをたどった先も配下にあるか確かめる
        path = path.resolve()
        if not path.is_relative_to(base.resolve()):
            raise denied
        exists = path.exists()
    except (OSError, ValueError) as exc:
        raise denied from exc
    if not exists:
        raise HTTPException(status_code=404, detail="docs_path が見つかりません。")
    return path


# ── スキーマ ──────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    session_id: str = "default"
    verbose: bool = False  # True ならサーバーの標準出力に思考ログを出す


class ChatResponse(BaseModel):
    response: str
    session_id: str


class BuildIndexRequest(BaseModel):
    # プロジェクトルートからの相対パス(例: "knowledge_base/ml")。省略時はナレッジベース全体
    docs_path: Optional[str] = None


# ── エンドポイント ────────────────────────────────────────────────────────
# 例外の中身(パスや設定値を含みうる)はログにだけ残し、クライアントには固定の文言を返す。

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        session = _get_session(request.session_id)
        with session.lock:
            session.agent.verbose = request.verbose
            response = session.agent.run(request.message)
    except Exception as exc:
        logger.exception("/chat の処理に失敗しました")
        raise HTTPException(status_code=500, detail="回答の生成に失敗しました。") from exc
    return ChatResponse(response=response, session_id=request.session_id)


@app.post("/index/build")
def build_index(request: BuildIndexRequest) -> dict:
    global _rag
    path = _resolve_docs_path(request.docs_path)
    try:
        with _rag_lock:
            pipeline = _rag or RAGPipeline()
            count = pipeline.build_index(path)
            skipped = len(pipeline.skipped_files)
            _rag = pipeline
    except EmptyCorpusError as exc:
        logger.warning("/index/build: %s", exc)
        raise HTTPException(
            status_code=400, detail="インデックス化できるテキストがありませんでした。"
        ) from exc
    except Exception as exc:
        logger.exception("/index/build の処理に失敗しました")
        raise HTTPException(status_code=500, detail="インデックスの構築に失敗しました。") from exc
    # インデックス更新後は全セッションをリセット
    with _sessions_lock:
        _sessions.clear()
    return {"status": "success", "chunks_indexed": count, "files_skipped": skipped}


@app.delete("/session/{session_id}")
def delete_session(session_id: str) -> dict:
    with _sessions_lock:
        _sessions.pop(session_id, None)
    return {"status": "deleted", "session_id": session_id}


@app.get("/health")
async def health() -> dict:
    # スレッドプールが埋まっていても答えられるよう async のまま(待つ処理は無い)
    return {"status": "healthy", "active_sessions": len(_sessions)}
