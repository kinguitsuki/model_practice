"""キーワード一致の計算。外部ライブラリなしで動く(labs/ とも共有する)。"""
import re

_ASCII = re.compile(r"[A-Za-z0-9_]+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")

# 一致率 100% のときに類似度へ足す点数。bigram は 1 文から多数できるため、
# 「1 語につき +0.02」のように個数で足すと、加点が類似度の差を簡単に上回ってしまう。
MAX_KEYWORD_BONUS = 0.1


def tokenize(text: str) -> list[str]:
    """英数字は単語、日本語は文字 bigram(形態素解析器なしで日本語に対応する定番の簡易法)。"""
    toks = [w.lower() for w in _ASCII.findall(text)]
    for seg in _CJK.findall(text):
        toks += [seg] if len(seg) == 1 else [seg[i : i + 2] for i in range(len(seg) - 1)]
    return toks


def keyword_bonus(query: str, text: str) -> float:
    """クエリの語のうち text に含まれる割合 × MAX_KEYWORD_BONUS (0〜0.1)。"""
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    return MAX_KEYWORD_BONUS * len(query_tokens & set(tokenize(text))) / len(query_tokens)
