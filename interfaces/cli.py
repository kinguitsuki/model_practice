"""CLIインターフェース。python main.py --mode chat で起動する。"""
from agent.core.agent import ReActAgent
from agent.core.memory import ConversationMemory
from agent.tools.calculator import CalculatorTool
from agent.tools.ml_inference import MLInferenceTool
from agent.tools.rag_search import RAGSearchTool
from config.settings import resolve_path, settings
from llm.claude import ClaudeLLM
from rag.pipeline import RAGPipeline
from rag.vector_store import FAISSVectorStore


def build_agent(verbose: bool = True, rag: RAGPipeline | None = None) -> ReActAgent:
    """エージェントを初期化して返す。

    rag を渡すと、それを共有する(埋め込みモデルとインデックスを読み直さない)。
    """
    rag = rag or setup_rag()

    tools = [
        RAGSearchTool(rag),
        CalculatorTool(),
        MLInferenceTool(),
    ]
    llm = ClaudeLLM()
    memory = ConversationMemory()
    return ReActAgent(llm=llm, tools=tools, memory=memory, verbose=verbose)


def run_cli(verbose: bool = True) -> None:
    print("=" * 60)
    print("  AI Agent (RAG + ReAct)  起動")
    print("=" * 60)
    print("コマンド: 'quit' で終了 / 'reset' で会話リセット")
    print("-" * 60)

    agent = build_agent(verbose=verbose)

    while True:
        try:
            user_input = input("\nあなた: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n終了します。")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "終了"):
            print("終了します。")
            break

        if user_input.lower() in ("reset", "リセット"):
            agent.reset()
            print("会話をリセットしました。")
            continue

        print("\nエージェント思考中...\n")
        response = agent.run(user_input)
        print(f"\n{'='*60}")
        print(f"最終回答:\n{response}")
        print("=" * 60)


# ── ユーティリティ ────────────────────────────────────────────────────────

def setup_rag() -> RAGPipeline:
    """保存済みインデックスがあれば読み込み、無ければナレッジベースから作る。"""
    rag = RAGPipeline()
    if FAISSVectorStore.exists(resolve_path(settings.vector_store_path)):
        print("📚 既存のインデックスを読み込み中...")
        rag.load_index()
    else:
        print("📚 ナレッジベースをインデックス化中...")
        rag.build_index(resolve_path(settings.knowledge_base_path))
    return rag
