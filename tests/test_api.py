"""REST API と起動オプションのテスト。エージェントと RAG は代役を使う(API キー不要)。"""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from config.settings import settings
from interfaces import api, cli
from rag.pipeline import EmptyCorpusError

SECRET = "C:/secret/path sk-ant-xxxx"


class FakeAgent:
    def __init__(self):
        self.verbose = False
        self.seen = []

    def run(self, message):
        if message == "boom":
            raise RuntimeError(SECRET)
        self.seen.append((message, self.verbose))
        return f"echo {message}"


class FakeRAG:
    skipped_files = []

    def __init__(self):
        self.built = []

    def build_index(self, path):
        self.built.append(Path(path))
        return 3


@pytest.fixture
def env(monkeypatch, tmp_path):
    kb = tmp_path / "kb"
    (kb / "sub").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    (tmp_path / "kb_evil").mkdir()  # 文字列の前方一致だけの判定だと通ってしまう名前
    monkeypatch.setattr(settings, "knowledge_base_path", str(kb))
    monkeypatch.setattr(settings, "max_sessions", 2)
    monkeypatch.setattr(api, "_rag", None)
    api._sessions.clear()
    created = SimpleNamespace(rags=[], agent_rags=[], kb=kb, tmp=tmp_path)

    def setup_rag():
        created.rags.append(FakeRAG())
        return created.rags[-1]

    def build_agent(verbose=True, rag=None):
        created.agent_rags.append(rag)
        return FakeAgent()

    monkeypatch.setattr(api, "setup_rag", setup_rag)
    monkeypatch.setattr(api, "build_agent", build_agent)
    monkeypatch.setattr(api, "RAGPipeline", FakeRAG)
    created.client = TestClient(api.app)
    yield created
    api._sessions.clear()


def chat(env, message="hi", **kw):
    return env.client.post("/chat", json={"message": message, **kw})


def test_chat_and_verbose_flag(env):
    assert chat(env).json() == {"response": "echo hi", "session_id": "default"}
    chat(env, "x", verbose=True)
    assert api._sessions["default"].agent.seen == [("hi", False), ("x", True)]


@pytest.mark.parametrize("message", ["", "  \n"])
def test_empty_message_is_422(env, message):
    assert chat(env, message).status_code == 422
    assert not env.rags


def test_exception_text_is_not_leaked(env, monkeypatch, caplog):
    r = chat(env, "boom")
    assert r.status_code == 500
    assert "secret" not in r.text and "sk-ant" not in r.text
    assert SECRET in caplog.text  # ログには残る

    def fail(self, path):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(FakeRAG, "build_index", fail)
    r = env.client.post("/index/build", json={})
    assert r.status_code == 500 and "secret" not in r.text


def test_index_build_accepts_knowledge_base_only(env):
    def build(path):
        return env.client.post("/index/build", json={"docs_path": str(path)}).status_code

    assert env.client.post("/index/build", json={}).json()["chunks_indexed"] == 3
    assert build(env.kb / "sub") == 200
    for bad in (env.tmp / "outside", env.tmp / "kb_evil", env.kb / ".." / "outside",
                "..", "/", "C:/Windows", "//host/share", "\x00"):
        assert build(bad) == 400, bad
    assert build(env.kb / "missing") == 404
    assert api._rag.built == [env.kb, (env.kb / "sub").resolve()]


def test_index_build_without_text_is_400(env, monkeypatch):
    def fail(self, path):
        raise EmptyCorpusError("空")

    monkeypatch.setattr(FakeRAG, "build_index", fail)
    assert env.client.post("/index/build", json={}).status_code == 400


def test_rag_is_shared_between_sessions(env):
    for sid in ("a", "b"):
        chat(env, session_id=sid)
    assert len(env.rags) == 1
    assert env.agent_rags == [env.rags[0]] * 2


def test_least_recently_used_session_is_dropped(env):
    for sid in ("a", "b", "a", "c"):
        chat(env, session_id=sid)
    assert list(api._sessions) == ["a", "c"]


def _in_thread(fn):
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


def test_slow_chat_does_not_block_others_but_serializes_same_session(env):
    entered, release = threading.Event(), threading.Event()
    running, overlaps = [], []

    def slow_run(message):
        if running:
            overlaps.append(message)
        running.append(message)
        entered.set()
        assert release.wait(10)
        running.pop()
        return "done"

    with env.client:  # 全リクエストを同じイベントループで動かす
        chat(env, session_id="slow")
        api._sessions["slow"].agent.run = slow_run
        threads = [_in_thread(lambda: chat(env, session_id="slow"))]
        assert entered.wait(10)
        threads.append(_in_thread(lambda: chat(env, session_id="slow")))

        done = threading.Event()

        def others():
            assert env.client.get("/health").status_code == 200
            assert chat(env, session_id="other").status_code == 200
            done.set()

        threads.append(_in_thread(others))
        finished_while_slow = done.wait(5)
        release.set()
        for t in threads:
            t.join(10)
    assert finished_while_slow
    assert overlaps == []


# ── main.py / cli.py ──

def _main(monkeypatch, *argv):
    import main

    monkeypatch.setattr(sys, "argv", ["main.py", *argv])
    main.main()


def test_server_listens_on_localhost_by_default(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **k: calls.append(k)))
    _main(monkeypatch, "--mode", "api")
    _main(monkeypatch, "--mode", "api", "--host", "0.0.0.0")
    assert [c["host"] for c in calls] == ["127.0.0.1", "0.0.0.0"]


@pytest.mark.parametrize("argv, verbose", [([], True), (["--quiet"], False)])
def test_quiet_reaches_the_agent(monkeypatch, argv, verbose):
    seen = []

    def build_agent(verbose=True, rag=None):
        seen.append(verbose)
        return FakeAgent()

    monkeypatch.setattr(cli, "build_agent", build_agent)
    monkeypatch.setattr("builtins.input", lambda _: "quit")
    _main(monkeypatch, *argv)
    assert seen == [verbose]
