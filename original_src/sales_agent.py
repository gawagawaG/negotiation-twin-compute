#!/usr/bin/env python3
"""
営業担当者のトークを生成するモジュール。
"""

from __future__ import annotations
from typing import Final
from openai import OpenAI, OpenAIError

SALES_SYSTEM_PROMPT: Final[str] = """あなたは営業担当者として顧客との商談を行います。
- 顧客の反応に応じて適切な営業トークを行ってください。
- 顧客が懸念を示している場合は懸念点を解消するような説明を、前向きな反応を示している場合は購入を促すトークをしてください。
- 返答は150文字以内の日本語で、自然な会話調にしてください。
- 会話履歴を踏まえて、重複しない内容で話してください。"""


def generate_sales_talk(
    client: OpenAI,
    conversation_history: list[tuple[str, str]],  # [(営業トーク, 顧客返答), ...]
    model: str = "gpt-4o-mini",
) -> str:
    """
    会話履歴に基づいて営業トークを生成する。

    Args:
        client: OpenAI クライアント。
        conversation_history: これまでの会話履歴（営業トーク、顧客返答）のリスト。
        model: 使用するモデル名。
    Returns:
        生成された営業トークテキスト。
    """
    # 会話履歴をテキストに変換
    history_text = ""
    if conversation_history:
        history_text = "\n\n【これまでの会話履歴】\n"
        for i, (sales, customer) in enumerate(conversation_history, 1):
            history_text += f"\n[会話 {i}]\n営業: {sales}\n顧客: {customer}\n"
    else:
        history_text = "\n【会話開始】\n"

    messages = [
        {"role": "system", "content": SALES_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{history_text}\n"
                "上記の会話履歴を踏まえて、次の営業トークを生成してください。"
            ),
        },
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            max_tokens=200,
        )
    except OpenAIError as exc:
        raise RuntimeError(f"OpenAI API エラー（営業トーク生成）: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("営業トーク生成に失敗しました（応答が空）。")

    return content.strip()

