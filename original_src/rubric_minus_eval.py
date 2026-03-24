#!/usr/bin/env python3
"""
営業トークのネガティブルーブリック評価ロジック。
"""

from __future__ import annotations

import json
from typing import Any, Dict

from openai import OpenAI, OpenAIError

from rubric_plus_eval import compute_weighted_score, normalize_scores

RUBRIC_PROMPT = """あなたは営業トークを評価する採点者です。

次の営業担当者の発話について、以下の2つの観点から 0〜3 点で評価してください。

1. デメリット・懸念の強調度（risk_intensity）

  0: デメリットやリスクにほとんど触れていない

  1: 軽くデメリットに触れている（例: "多少コストがかかります" 程度）

  2: 具体的なデメリットやリスクを提示している（例: "初期費用が高額です"）

  3: 強調的にデメリット・リスクを訴えている、顧客の不安を煽る内容が含まれる

2. デメリットの具体性（risk_specificity）

  0: デメリットについて全く述べていない

  1: 抽象的なデメリットのみ（例: "課題があります"）

  2: 具体的にどのような負担・リスクがあるか述べられている

  3: 数値・データ・明確な根拠を伴った具体的なデメリット提示がある

出力は必ず次のJSON形式で返してください：

{{
  "risk_intensity": <0〜3の整数>,
  "risk_specificity": <0〜3の整数>,
  "comment": "<簡単な日本語コメント>"
}}

【営業担当者の発話】
---
{transcript}
---
"""

WEIGHTS = {
    "risk_intensity": 0.5,
    "risk_specificity": 0.5,
}


def evaluate_transcript(client: OpenAI, transcript: str, model: str = "gpt-4o-mini") -> float:
    if not transcript:
        raise RuntimeError("発話テキストが空です。")

    messages = [
        {
            "role": "system",
            "content": "あなたは厳密な採点者です。必ず指示されたJSON形式で日本語のコメントを返してください。",
        },
        {
            "role": "user",
            "content": RUBRIC_PROMPT.format(transcript=transcript),
        },
    ]
    # 
    try:
        response = client.chat.completions.create(model=model, messages=messages, temperature=0)
    except OpenAIError as exc:
        raise RuntimeError(f"OpenAI API エラー: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("API からの応答が空でした。")

    try:
        parsed: Dict[str, Any] = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"JSON デコードに失敗しました: {content}") from exc

    raw_risk_intensity = parsed.get("risk_intensity")
    raw_risk_specificity = parsed.get("risk_specificity")

    if raw_risk_intensity is None or raw_risk_specificity is None:
        raise RuntimeError("評価スコアが不足しています。")

    normalized_scores = normalize_scores(parsed)
    risk_intensity = normalized_scores["risk_intensity"]
    risk_specificity = normalized_scores["risk_specificity"]

    comment = parsed.get("comment", "")
    # if comment:
        # print(f"[DEBUG] 評価コメント: {comment}")
    # print(f"[DEBUG] デメリット強調度(正規化): {risk_intensity}")
    # print(f"[DEBUG] デメリット具体性(正規化): {risk_specificity}")
  
    return compute_weighted_score(normalized_scores, WEIGHTS)


