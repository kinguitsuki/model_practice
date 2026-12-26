"""ReActエージェントのユニットテスト。

LLM をモックして ReAct ループのロジックだけをテストする。
実行方法: python -m pytest tests/test_agent.py -v
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from agent.core.memory import ConversationMemory
from agent.tools.base import BaseTool, ToolResult
from llm.base import LLMResponse


# ── テスト用ダミーツール ───────────────────────────────────────────────────

class EchoTool(BaseTool):
    """入力をそのまま返すダミーツール。"""
    name = "echo"
    description = "入力をそのまま返します。"

    def run(self, tool_input: str) -> ToolResult:
        return ToolResult(success=True, output=f"ECHO: {tool_input}")


class FailingTool(BaseTool):
    """常に失敗するダミーツール。"""
    name = "failing_tool"
    description = "必ず失敗するツール。"

    def run(self, tool_input: str) -> ToolResult:
        raise RuntimeError("意図的なエラー")


def _make_llm_response(content: str) -> LLMResponse:
    return LLMResponse(content=content, input_tokens=10, output_tokens=20, model="test")


# ── ConversationMemory テスト ──────────────────────────────────────────────

class TestConversationMemory:
    def test_add_and_retrieve(self):
        mem = ConversationMemory(max_window=5)
        mem.add("user", "こんにちは")
        mem.add("assistant", "こんにちは！")
        messages = mem.get_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "user"

    def test_sliding_window(self):
        mem = ConversationMemory(max_window=2)
        for i in range(5):
            mem.add("user", f"メッセージ {i}")
            mem.add("assistant", f"回答 {i}")

        # max_window=2 → 直近 2 ターン = 4 メッセージだけ保持
        messages = mem.get_messages()
        assert len(messages) == 4
        assert "メッセージ 3" in messages[0]["content"]

    def test_turn_count(self):
        mem = ConversationMemory()
        mem.add("user", "Q1")
        mem.add("assistant", "A1")
        mem.add("user", "Q2")
        assert mem.turn_count == 2

    def test_clear(self):
        mem = ConversationMemory()
        mem.add("user", "テスト")
        mem.clear()
        assert len(mem.get_messages()) == 0

    def test_storage_never_exceeds_window(self):
        """送る分だけでなく、保持する分も上限を守ること(長い会話でメモリが増え続けない)。"""
        mem = ConversationMemory(max_window=2)
        for i in range(500):
            mem.add("user", f"q{i}")
            mem.add("assistant", f"a{i}")
            assert len(mem._history) <= 4
        assert [m["content"] for m in mem.get_messages()] == ["q498", "a498", "q499", "a499"]
        assert mem.turn_count == 2

    @pytest.mark.parametrize("bad", [0, -1, 2.5, "3", True])
    def test_invalid_window_is_rejected(self, bad):
        with pytest.raises(ValueError, match="max_window"):
            ConversationMemory(max_window=bad)

    def test_default_window_comes_from_settings(self, monkeypatch):
        from config.settings import settings

        monkeypatch.setattr(settings, "memory_window", 1)
        mem = ConversationMemory()
        for text in ("q0", "a0", "q1", "a1"):
            mem.add("user" if text[0] == "q" else "assistant", text)
        assert [m["content"] for m in mem.get_messages()] == ["q1", "a1"]


# ── ReActAgent テスト ──────────────────────────────────────────────────────

class TestReActAgent:
    def _make_agent(self, llm_responses: list[str], tools=None):
        """モック LLM を持つエージェントを生成するヘルパー。"""
        from agent.core.agent import ReActAgent

        mock_llm = MagicMock()
        mock_llm.chat.side_effect = [
            _make_llm_response(r) for r in llm_responses
        ]

        return ReActAgent(
            llm=mock_llm,
            tools=tools or [EchoTool()],
            verbose=False,
        )

    def test_direct_final_answer(self):
        """ツール不要でいきなり Final Answer を返すケース。"""
        agent = self._make_agent([
            "Thought: 計算不要です。\nFinal Answer: 答えは42です。"
        ])
        result = agent.run("42とは何ですか？")
        assert result == "答えは42です。"

    def test_tool_use_then_final_answer(self):
        """ツールを 1 回使ってから Final Answer を返すケース。"""
        agent = self._make_agent([
            "Thought: echo ツールを使います。\nAction: echo\nAction Input: テスト",
            "Thought: 結果を確認しました。\nFinal Answer: ECHO 結果を受け取りました。",
        ])
        result = agent.run("echo ツールを試して")
        assert "ECHO 結果を受け取りました" in result

    def test_unknown_tool_handled_gracefully(self):
        """存在しないツールを呼んでもループが壊れないこと。"""
        agent = self._make_agent([
            "Thought: 存在しないツール。\nAction: nonexistent_tool\nAction Input: 何か",
            "Thought: ツールが見つかりませんでした。\nFinal Answer: ツールがありません。",
        ])
        result = agent.run("存在しないツールを使って")
        assert result  # クラッシュせず文字列が返ること

    def test_tool_error_handled_gracefully(self):
        """ツールが例外を投げても ReAct ループが継続すること。"""
        agent = self._make_agent(
            llm_responses=[
                "Thought: failing_tool を使います。\nAction: failing_tool\nAction Input: 何か",
                "Thought: エラーが出ました。\nFinal Answer: エラーが発生しました。",
            ],
            tools=[FailingTool()],
        )
        result = agent.run("失敗するツールを使って")
        assert "エラーが発生しました" in result

    def test_max_iterations_respected(self):
        """max_iterations を超えたらフォールバックを返すこと。"""
        from agent.core.agent import ReActAgent

        mock_llm = MagicMock()
        # Action だけ返し続けて Final Answer を返さないケース
        mock_llm.chat.return_value = _make_llm_response(
            "Thought: ずっと考え中。\nAction: echo\nAction Input: ループ"
        )

        agent = ReActAgent(
            llm=mock_llm,
            tools=[EchoTool()],
            verbose=False,
        )
        agent._max_iter = 3
        result = agent.run("無限ループテスト")

        assert "最大試行回数" in result
        assert mock_llm.chat.call_count == 3

    @pytest.mark.parametrize("bad", [0, -1, 2.5])
    def test_invalid_max_iterations_is_rejected(self, monkeypatch, bad):
        """0 回だと LLM を一度も呼ばずに定型文を返してしまうため、作る時点で止める。"""
        from config.settings import settings

        monkeypatch.setattr(settings, "max_iterations", bad)
        with pytest.raises(ValueError, match="max_iterations"):
            self._make_agent(["Final Answer: x"])


class ScriptedLLM:
    """決めた応答を順に返し、渡された引数を記録する LLM。"""

    def __init__(self, *responses, stop_reason="end_turn"):
        self._responses = iter(responses)
        self._stop_reason = stop_reason
        self.calls = []

    def chat(self, messages, system=None, stop_sequences=None):
        self.calls.append({"messages": messages, "stop_sequences": stop_sequences})
        text = next(self._responses)
        if isinstance(text, Exception):
            raise text
        response = _make_llm_response(text)
        response.stop_reason = self._stop_reason
        return response


class TestReActContext:
    """LLM に渡す内容(元の質問・過去の観察・会話履歴)のテスト。"""

    def _agent(self, llm, **kw):
        from agent.core.agent import ReActAgent

        return ReActAgent(llm=llm, tools=[EchoTool()], verbose=False, **kw)

    def test_question_and_all_observations_are_kept(self):
        llm = ScriptedLLM(
            "Thought: a\nAction: echo\nAction Input: 一回目",
            "Thought: b\nAction: echo\nAction Input: 二回目",
            "Final Answer: 完了",
        )
        assert self._agent(llm).run("元の質問") == "完了"

        third = llm.calls[2]["messages"][-1]
        assert third["role"] == "user"  # 末尾が assistant だと API に拒否される
        text = third["content"]
        order = [text.index(s) for s in ("元の質問", "ECHO: 一回目", "ECHO: 二回目")]
        assert order == sorted(order)

    def test_history_is_kept_on_every_iteration(self):
        llm = ScriptedLLM(
            "Final Answer: 前の回答",
            "Thought: a\nAction: echo\nAction Input: x",
            "Final Answer: 次の回答",
        )
        agent = self._agent(llm)
        agent.run("前の質問")
        agent.run("次の質問")
        for call in llm.calls[1:]:
            assert [m["content"] for m in call["messages"][:-1]] == ["前の質問", "前の回答"]

    def test_history_starts_with_user_after_window_slides(self):
        llm = ScriptedLLM(*["Final Answer: r"] * 5)
        agent = self._agent(llm, memory=ConversationMemory(max_window=2))
        for i in range(5):
            agent.run(f"q{i}")
        assert all(c["messages"][0]["role"] == "user" for c in llm.calls)

    def test_failed_call_leaves_no_orphan_question(self):
        llm = ScriptedLLM(RuntimeError("API down"), "Final Answer: ok")
        agent = self._agent(llm)
        with pytest.raises(RuntimeError):
            agent.run("失敗する質問")
        agent.run("次の質問")
        assert [m["content"] for m in llm.calls[1]["messages"]] == ["次の質問"]


class TestFabricatedObservation:
    def _run(self, *responses, **kw):
        from agent.core.agent import ReActAgent

        llm = ScriptedLLM(*responses, **kw)
        return ReActAgent(llm=llm, tools=[EchoTool()], verbose=False).run("質問"), llm

    def test_stop_sequence_is_requested(self):
        _, llm = self._run("Final Answer: x")
        assert llm.calls[0]["stop_sequences"] == ["\nObservation:"]

    def test_tool_runs_even_if_llm_fabricates_the_rest(self):
        answer, llm = self._run(
            "Thought: a\nAction: echo\nAction Input: 本物\nObservation: 捏造\nFinal Answer: 捏造の回答",
            "Final Answer: 正しい回答",
        )
        assert answer == "正しい回答"
        second = llm.calls[1]["messages"][-1]["content"]
        assert "ECHO: 本物" in second
        assert "捏造" not in second

    def test_final_answer_may_mention_action(self):
        text = "Final Answer: ReAct は次の形で書きます。\nAction: echo\nAction Input: 例"
        answer, llm = self._run(text)
        assert answer.startswith("ReAct は") and "Action Input: 例" in answer
        assert len(llm.calls) == 1

    def test_mention_in_thought_is_not_an_action(self):
        answer, _ = self._run("Thought: Action: は不要です。\nFinal Answer: 42")
        assert answer == "42"

    def test_multiline_input(self):
        _, llm = self._run("Action: echo\nAction Input: 1行目\n2行目", "Final Answer: x")
        assert "ECHO: 1行目\n2行目" in llm.calls[1]["messages"][-1]["content"]

    def test_truncated_output(self):
        """出力上限で切れたら、道具は実行せず、回答には断りを付ける。"""
        answer, llm = self._run(
            "Action: echo\nAction Input: 途中ま", "Final Answer: 途中ま", stop_reason="max_tokens"
        )
        assert "ECHO" not in llm.calls[1]["messages"][-1]["content"]
        assert "途中で切れています" in answer


class TestClaudeLLM:
    def _llm(self, blocks, stop_reason="end_turn"):
        from llm.claude import ClaudeLLM

        llm = ClaudeLLM.__new__(ClaudeLLM)  # API キーと anthropic パッケージなしで試す
        llm._model = "test-model"
        llm._client = MagicMock()
        llm._client.messages.create.return_value = SimpleNamespace(
            content=blocks,
            stop_reason=stop_reason,
            usage=SimpleNamespace(input_tokens=1, output_tokens=2),
        )
        return llm

    TEXT = staticmethod(lambda t: SimpleNamespace(type="text", text=t))
    THINKING = SimpleNamespace(type="thinking", thinking="")

    def test_joins_text_blocks_and_skips_others(self):
        llm = self._llm([self.THINKING, self.TEXT("前半"), self.TEXT("後半")], "stop_sequence")
        response = llm.chat([{"role": "user", "content": "q"}], stop_sequences=["\nObservation:"])
        assert response.content == "前半後半"
        assert response.stop_reason == "stop_sequence"
        kwargs = llm._client.messages.create.call_args.kwargs
        assert kwargs["stop_sequences"] == ["\nObservation:"]

    @pytest.mark.parametrize(
        "blocks, reason", [([], "end_turn"), ([THINKING], "max_tokens"), ([], "refusal")]
    )
    def test_no_usable_text_is_an_explicit_error(self, blocks, reason):
        from llm.base import LLMResponseError

        with pytest.raises(LLMResponseError, match=reason):
            self._llm(blocks, reason).chat([{"role": "user", "content": "q"}])
