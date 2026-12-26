"""ReAct (Reasoning + Acting) エージェントの実装。

論文: "ReAct: Synergizing Reasoning and Acting in Language Models"
     Yao et al., 2022  https://arxiv.org/abs/2210.03629

ループ構造:
    ┌─────────────────────────────────────────┐
    │  Thought: (LLMが状況を分析)              │
    │  Action: ツール名                        │
    │  Action Input: ツールへの入力            │
    │  Observation: (ツール実行結果)            │
    │  → 上記を繰り返す                        │
    │  Final Answer: ユーザーへの最終回答       │
    └─────────────────────────────────────────┘
"""
from __future__ import annotations

import re
from typing import List, Optional

from config.settings import require_positive_int, settings
from llm.base import BaseLLM
from .memory import ConversationMemory
from agent.tools.base import BaseTool

# ── ReAct プロンプト ──────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
あなたは高性能な AI アシスタントです。ユーザーの質問に対して、
以下の「Thought / Action / Action Input / Observation / Final Answer」形式に
厳密に従って回答してください。

## 利用可能なツール
{tools}

## 出力フォーマット（必ず守ること）

```
Thought: [現在の状況の分析と、次に何をすべきかの計画]
Action: [ツール名 — 上のリストから正確に選ぶ]
Action Input: [ツールに渡す入力テキスト]
```

ツール結果を見たあとは:

```
Thought: [観察結果の解釈と、次の行動の計画]
Action: [ツール名]
Action Input: [入力]
```

十分な情報が集まったら:

```
Thought: [最終的な判断]
Final Answer: [ユーザーへの回答（日本語で丁寧に）]
```

## ルール
- ツールが必要ないと判断した場合は即座に Final Answer を出す
- ツール名は完全一致。存在しないツール名は使わない
- Action と Action Input は必ずセットで記述する
- Observation はシステムが自動挿入する。自分で書かない
- 日本語で回答する
"""


_STOP_SEQUENCES = ["\nObservation:"]


# 行頭のラベルを優先する。行の途中の "Action:" は、思考の中の単なる言及と区別するため、
# 次の行に "Action Input:" が続くときだけ認める。
_ACTION_RE = (
    re.compile(r"^[ \t]*Action:", re.MULTILINE),
    re.compile(r"Action:(?=[^\n]*\n[ \t]*Action Input:)"),
)
_FINAL_RE = (re.compile(r"^[ \t]*Final Answer:", re.MULTILINE), re.compile(r"Final Answer:"))
# 入力は複数行もありうるので、次のラベルが行頭に来るまでを取り込む
_INPUT_RE = re.compile(
    r"Action Input:[ \t]*([\s\S]*?)(?=\n[ \t]*(?:Thought|Action|Final Answer|Observation):|$)"
)


def _find(patterns: tuple[re.Pattern, ...], text: str) -> Optional[re.Match]:
    return next((m for p in patterns if (m := p.search(text))), None)


class ReActAgent:
    """ReAct フレームワークを実装した AI エージェント。

    LLM の出力をパースして Action を検出 → ツール実行 → 結果を
    Observation として追記 → LLM に再度渡す、というループを
    max_iterations 回まで繰り返す。

    verbose=True なら思考ログを標準出力に表示する(後から変更可)。
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: List[BaseTool],
        memory: Optional[ConversationMemory] = None,
        verbose: bool = True,
    ) -> None:
        self._llm = llm
        self._tools: dict[str, BaseTool] = {t.name: t for t in tools}
        self._memory = memory or ConversationMemory()
        self.verbose = verbose
        self._max_iter = require_positive_int("max_iterations", settings.max_iterations)

    # ── パブリック API ─────────────────────────────────────────────────────

    def run(self, user_input: str) -> str:
        """ユーザー入力を受け取り、最終回答を返す。"""
        system = _SYSTEM_PROMPT.format(tools=self._format_tools())

        # ReAct のスクラッチパッド: 元の質問に「今までの思考と観察」を追記していく
        scratchpad = user_input
        history = self._memory.get_messages()

        for iteration in range(1, self._max_iter + 1):
            self._log(f"\n{'─'*50}")
            self._log(f"[ReAct ループ {iteration}/{self._max_iter}]")

            # LLM に思考させる。Observation は実際のツール結果だけを使うので、
            # LLM が自分で書き始めたらそこで生成を止める
            response = self._llm.chat(
                messages=history + [{"role": "user", "content": scratchpad}],
                system=system,
                stop_sequences=_STOP_SEQUENCES,
            )
            llm_text = response.content.strip()
            truncated = response.stop_reason == "max_tokens"
            self._log(f"[LLM 出力]\n{llm_text}")

            # ── Action を検出(Final Answer より先に書かれている場合) ─────
            step = self._parse_action(llm_text)

            if step is None:
                # Final Answer、またはフォーマット違反(そのままテキストを返す)
                answer = self._extract_answer(llm_text)
                if truncated:
                    answer += "\n\n（出力の上限に達したため、回答が途中で切れています）"
                return self._remember(user_input, answer)

            # ── ツール実行 ───────────────────────────────────────────────
            action, action_input, step_text = step
            if truncated:
                # 入力が途中で切れている恐れがあるため実行しない
                observation = "ツールエラー: 出力が上限で途切れたため実行していません。短く書き直してください。"
            else:
                observation = self._execute_tool(action, action_input)
            self._log(f"[Observation] {observation}")

            # 元の質問と過去の観察を残したまま追記して次ループへ
            scratchpad += f"\n\n{step_text}\nObservation: {observation}"

        # 最大反復回数超過
        fallback = (
            "申し訳ありません、最大試行回数に達しました。"
            "より具体的な質問をお試しください。"
        )
        return self._remember(user_input, fallback)

    def reset(self) -> None:
        self._memory.clear()

    # ── プライベート ──────────────────────────────────────────────────────

    def _format_tools(self) -> str:
        lines = [f"- {t.name}: {t.description}" for t in self._tools.values()]
        return "\n".join(lines)

    def _remember(self, user_input: str, answer: str) -> str:
        """1 ターン分を組で記憶する。

        回答が出てから追加するので、LLM 呼び出しが失敗しても質問だけが残らず、
        ウィンドウで切っても履歴は必ず user から始まる(Anthropic API の要件)。
        """
        self._memory.add("user", user_input)
        self._memory.add("assistant", answer)
        return answer

    def _parse_action(self, text: str) -> Optional[tuple[str, str, str]]:
        """LLM 出力から最初の Action を (ツール名, 入力, そこまでの本文) で返す。

        Final Answer が先に書かれているとき、または Action が無いときは None。
        Action より後ろの Observation / Final Answer は、ツール結果を見ずに
        書かれた捏造なので、本文に含めず捨てる。
        """
        action_match = _find(_ACTION_RE, text)
        if not action_match:
            return None
        final_match = _find(_FINAL_RE, text)
        if final_match and final_match.start() < action_match.start():
            return None

        action = text[action_match.end():].split("\n", 1)[0].strip()
        input_match = _INPUT_RE.search(text, action_match.end())
        if not input_match:
            return action, "", text[: action_match.end()] + f" {action}"
        return action, input_match.group(1).strip(), text[: input_match.end()].rstrip()

    def _extract_answer(self, text: str) -> str:
        final_match = _find(_FINAL_RE, text)
        return text[final_match.end():].strip() if final_match else text

    def _execute_tool(self, tool_name: str, tool_input: str) -> str:
        self._log(f"[ツール実行] {tool_name}({tool_input!r})")

        tool = self._tools.get(tool_name)
        if tool is None:
            available = list(self._tools.keys())
            return f"ツール '{tool_name}' は存在しません。利用可能: {available}"

        result = tool.safe_run(tool_input)
        if result.success:
            return result.output
        return f"ツールエラー: {result.error}"

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)
