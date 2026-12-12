"""発話テキストの感情をキーワード規則で軽く分類する。

desktop-companion の EmotionClassifier（キーワード規則ベース＋LLM
フォールバック既定オフ）の忠実移植。追加の生成問い合わせは一切しない。

ai-vtuber 側の適応（2026-11-24 transfer-exp 実験2）:
- 分類は発話の1文目だけに適用する。ストリーミング経路ではモーション
  送信時点で発話全文がまだ無いため、実運用で使えるのは1文目まで。
- Character1の口癖「えっへん」は驚き（surprised）の誤検出になるため、
  分類前に取り除くガードを入れる（過去3ランの測定で surprised の
  約半数がこの誤検出だった）。
"""
from __future__ import annotations

import re

_HAPPY = re.compile(r"[!！]{2,}|やった|嬉し|楽し|わーい|すごい|素敵|いいね|最高")
_SAD = re.compile(r"悲し|寂し|つらい|残念|ごめん|しょんぼり")
_SURPRISED = re.compile(r"[？?]{2,}|まさか|えっ|うそ|びっくり|驚")
_ANGRY = re.compile(r"怒|腹立|ムカ|許せ")
_THINKING = re.compile(r"うーん|うむ|そうだなあ|考え|えっと|どうしよう")

# モーション優先表示の対象にする感情（分類器が出す非 neutral のうち、
# 感情クリップと対応づくもの）。thinking は対象外。
OVERRIDE_EMOTIONS = frozenset({"happy", "sad", "angry", "surprised"})

_SENTENCE_END = re.compile(r"(?<=[。！？!])")


def first_sentence(text: str) -> str:
    """発話テキストの1文目を返す（文末記号の直後で分割）"""
    if not text:
        return ""
    parts = _SENTENCE_END.split(text)
    return parts[0] if parts else text


def classify(text: str) -> str:
    """テキスト（1文想定）を感情ラベルへ分類する。

    戻り値: neutral / happy / sad / surprised / angry / thinking
    規則の優先順は参照実装どおり happy → sad → surprised → angry →
    thinking。
    """
    if not text:
        return "neutral"
    # 口癖ガード: 「えっへん」を驚きと誤検出しないよう分類前に除く
    guarded = text.replace("えっへん", "")
    if _HAPPY.search(guarded):
        return "happy"
    if _SAD.search(guarded):
        return "sad"
    if _SURPRISED.search(guarded):
        return "surprised"
    if _ANGRY.search(guarded):
        return "angry"
    if _THINKING.search(guarded):
        return "thinking"
    return "neutral"


def classify_speech_head(text: str) -> str:
    """発話全文を受け取り、1文目だけで分類する（実運用の入口）"""
    return classify(first_sentence(text))
