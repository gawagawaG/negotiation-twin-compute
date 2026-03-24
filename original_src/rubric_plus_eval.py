#!/usr/bin/env python3
"""
営業トークのルーブリック評価ロジック。

外部から OpenAI クライアントと発話テキストを受け取り、JSON 形式の評価結果を返します。
"""

from __future__ import annotations
import json
import math
from typing import Any, Dict

from openai import OpenAI, OpenAIError

# メリット評価のルーブリック
RUBRIC_PROMPT = """あなたは営業トークを評価する採点者です。

次の営業担当者の発話について、以下の2つの観点から 0〜3 点で評価してください。

1. メリットの具体性（benefit_specificity）

  0: メリットに触れていない

  1: 抽象的なメリットを述べている（例: "便利になります"）

  2: 具体的なメリットが1つ示されている（例: "作業時間が20%削減されます"）

  3: 具体的なメリットが複数示されている、または数値・根拠を伴った強い訴求がある

2. 顧客ニーズとの適合度（benefit_fit）

  0: 顧客ニーズと無関係なメリットを述べている

  1: 関係はあるが、ややズレがある

  2: 概ね顧客ニーズに合致している

  3: 顧客ニーズに非常にフィットした、的確なメリット提案になっている

出力は必ず次のJSON形式で返してください：

{{
  "benefit_specificity": <0〜3の整数>,
  "benefit_fit": <0〜3の整数>,
  "comment": "<簡単な日本語コメント>"
}}

【営業担当者の発話】
---
{transcript}
---
"""

# メリット評価の重み
WEIGHTS = {
    "benefit_specificity": 0.5,
    "benefit_fit": 0.5,
}

# メリット評価を行う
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

    try:
        # OpenAI API を呼び出す 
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

    raw_benefit_specificity = parsed.get("benefit_specificity")
    raw_benefit_fit = parsed.get("benefit_fit")

    if raw_benefit_specificity is None or raw_benefit_fit is None:
        raise RuntimeError("評価スコアが不足しています。")
    
    normalized_scores = normalize_scores(parsed)
    benefit_specificity = normalized_scores["benefit_specificity"]
    benefit_fit = normalized_scores["benefit_fit"]

    # 評価デバッグ用
    comment = parsed.get("comment", "")
    # if comment:
    #     print(f"[DEBUG] 評価コメント: {comment}")
    # print(f"[DEBUG] メリット具体性(正規化): {benefit_specificity}")
    # print(f"[DEBUG] 顧客ニーズ適合度(正規化): {benefit_fit}")

    return compute_weighted_score(normalized_scores, WEIGHTS)

# delta(説得/懸念の増加値)を計算する
def compute_weighted_score(
    scores: Dict[str, Any], weights: Dict[str, float] | None = None
) -> float:
    if weights is None:
        # 重みが指定されていない場合は、スコアの数で均等に重みを割り当てる
        numeric_keys = [
            key for key, value in scores.items() if isinstance(value, (int, float)) 
        ]
        if not numeric_keys:
            raise RuntimeError("評価スコアが不足しています。")
        uniform_weight = 1 / len(numeric_keys)
        weights = {key: uniform_weight for key in numeric_keys}
    # 評価スコアに不足がないかチェック
    missing_keys = [key for key in weights if scores.get(key) is None]
    if missing_keys:
        raise RuntimeError(f"評価スコアが不足しています: {', '.join(missing_keys)}")
    # デルタ値の計算
    delta = math.exp(sum(scores[key] * weight for key, weight in weights.items())) - 1
    
    return delta

# スコアを正規化する
def normalize_scores(
    scores: Dict[str, Any], max_score: float = 3.0
) -> Dict[str, Any]:
    if max_score <= 0:
        raise ValueError("max_score は正の値である必要があります。")
 
    normalized: Dict[str, Any] = {}
    for key, value in scores.items():
        if isinstance(value, (int, float)):
            normalized[key] = max(0.0, min(1.0, value / max_score))
        else:
            normalized[key] = value
    return normalized

