#!/usr/bin/env python3
"""
納得度に応じて営業担当者へ返答を生成するモジュール。
"""

from __future__ import annotations
from typing import Final
from openai import OpenAI, OpenAIError

POSITIVE_THRESHOLD: Final[float] = 0.6
NEGATIVE_THRESHOLD: Final[float] = 0.4

REACTION_SYSTEM_PROMPT: Final[str] = """あなたは商談を聞いた顧客として簡潔に返答します。
- 初期状態では購入には意欲的ではありません。
- 納得度が高い場合は前向きかつ具体的な購入検討の姿勢を示してください。
- 納得度が低い場合は丁寧に懸念点や追加で知りたい情報を伝えてください。
- 返答は100文字以内の日本語で、箇条書きにはしないでください。"""


def generate_reaction(
    client: OpenAI,
    conviction: float,
    transcript: str,
    model: str = "gpt-4o-mini",
) -> str:
    """
    納得度スコアに応じて好意的または否定的な返答を生成する。

    Args:
        client: OpenAI クライアント。
        conviction: 0.0〜1.0 の納得度スコア。
        transcript: 直近の営業トーク全文。
        model: 使用するモデル名。
    Returns:
        生成された返答テキスト。
    """
    if not transcript:
        raise RuntimeError("営業トークの内容が空です。返答を生成できません。")

    # 連続値をそのまま渡しつつ、強弱の目安をつける→生成AI向けガイド
    tone_scale = (
        "強く前向き" if conviction > 0.8
        else "やや前向き" if conviction > 0.6
        else "やや懐疑的" if conviction < 0.4
        else "強く懐疑的" if conviction < 0.2
        else "中立寄り"
    )

    messages = [
        {"role": "system", "content": REACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"納得度スコア: {conviction:.2f}\n"
                f"トーン強度ガイド: {tone_scale}\n"
                "直近の営業トーク:\n"
                f"{transcript}"
            ),
        },
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            max_tokens=128,
        )
    except OpenAIError as exc:
        raise RuntimeError(f"OpenAI API エラー（返答生成）: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("返答生成に失敗しました（応答が空）。")

    return content.strip()

