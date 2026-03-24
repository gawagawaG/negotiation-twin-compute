from __future__ import annotations

import json
import math
import os
import re
import statistics
from typing import Any

POSITIVE_META = {
    "benefit_specificity": "メリットの具体性",
    "benefit_fit": "顧客ニーズ適合度",
}
NEGATIVE_META = {
    "risk_intensity": "デメリット・懸念の強調度",
    "risk_specificity": "デメリットの具体性",
}
PLUS_WEIGHTS = {
    "benefit_specificity": 0.5,
    "benefit_fit": 0.5,
}
MINUS_WEIGHTS = {
    "risk_intensity": 0.5,
    "risk_specificity": 0.5,
}
PLUS_PROMPT = """あなたは営業トークを評価する採点者です。

次の営業担当者の発話について、以下の2つの観点から 0〜3 点で評価してください。

1. メリットの具体性（benefit_specificity）
  0: メリットに触れていない
  1: 抽象的なメリットを述べている
  2: 具体的なメリットが1つ示されている
  3: 具体的なメリットが複数示されている、または数値・根拠を伴う

2. 顧客ニーズとの適合度（benefit_fit）
  0: 顧客ニーズと無関係
  1: 関係はあるがズレがある
  2: 概ね顧客ニーズに合致
  3: 顧客ニーズに非常にフィット

出力は必ず次の JSON 形式で返してください：
{
  "benefit_specificity": <0〜3の整数>,
  "benefit_fit": <0〜3の整数>,
  "comment": "<簡単な日本語コメント>"
}

【営業担当者の発話】
---
{transcript}
---
"""
MINUS_PROMPT = """あなたは営業トークを評価する採点者です。

次の営業担当者の発話について、以下の2つの観点から 0〜3 点で評価してください。

1. デメリット・懸念の強調度（risk_intensity）
  0: デメリットやリスクにほとんど触れていない
  1: 軽く触れている
  2: 具体的なデメリットやリスクを提示している
  3: 強調的に訴えている

2. デメリットの具体性（risk_specificity）
  0: 全く述べていない
  1: 抽象的なデメリットのみ
  2: 具体的な負担・リスクが述べられている
  3: 数値・根拠を伴う

出力は必ず次の JSON 形式で返してください：
{
  "risk_intensity": <0〜3の整数>,
  "risk_specificity": <0〜3の整数>,
  "comment": "<簡単な日本語コメント>"
}

【営業担当者の発話】
---
{transcript}
---
"""


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def normalize_scores(scores: dict[str, Any], max_score: float = 3.0) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in scores.items():
        if isinstance(value, (int, float)):
            normalized[key] = clamp(float(value) / max_score)
        else:
            normalized[key] = value
    return normalized


def compute_weighted_score(scores: dict[str, float], weights: dict[str, float]) -> float:
    missing = [key for key in weights if key not in scores]
    if missing:
        raise RuntimeError(f"評価スコアが不足しています: {', '.join(missing)}")
    return math.exp(sum(float(scores[key]) * weight for key, weight in weights.items())) - 1.0


def use_mock_mode() -> bool:
    flag = os.getenv("MOCK_MODE", "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    return not bool(os.getenv("OPENAI_API_KEY"))


def median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _call_json_prompt(client: Any, model: str, prompt: str) -> dict[str, Any]:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "あなたは厳密な採点者です。必ず指示された JSON だけを返してください。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        raise RuntimeError(f"OpenAI API エラー（Judge）: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Judge 応答が空でした。")
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Judge JSON デコードに失敗しました: {content}") from exc


def _aggregate_factor_rounds(rounds: list[dict[str, Any]], keys: list[str], labels: dict[str, str]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for key in keys:
        values = [clamp(float(item.get(key, 0.0))) for item in rounds]
        comments = [str(item.get("comment", "")).strip() for item in rounds if str(item.get("comment", "")).strip()]
        result.append(
            {
                "key": key,
                "label": labels[key],
                "score": round(median(values), 4),
                "comment": comments[0] if comments else "",
            }
        )
    return result


def _compute_strength(factors: list[dict[str, Any]], weights: dict[str, float]) -> tuple[float, float]:
    score_map = {item["key"]: item["score"] for item in factors}
    delta = float(compute_weighted_score(score_map, weights))
    mass = delta + 1.0
    return delta, mass


def evaluate_with_llm(client: Any, transcript: str, model: str, judge_k: int = 5) -> dict[str, Any]:
    plus_rounds: list[dict[str, Any]] = []
    minus_rounds: list[dict[str, Any]] = []

    for _ in range(max(1, judge_k)):
        plus_raw = _call_json_prompt(client, model, PLUS_PROMPT.format(transcript=transcript))
        minus_raw = _call_json_prompt(client, model, MINUS_PROMPT.format(transcript=transcript))
        plus_rounds.append(normalize_scores(plus_raw))
        minus_rounds.append(normalize_scores(minus_raw))

    positive_factors = _aggregate_factor_rounds(
        plus_rounds,
        ["benefit_specificity", "benefit_fit"],
        POSITIVE_META,
    )
    negative_factors = _aggregate_factor_rounds(
        minus_rounds,
        ["risk_intensity", "risk_specificity"],
        NEGATIVE_META,
    )

    plus_delta, plus_mass = _compute_strength(positive_factors, PLUS_WEIGHTS)
    minus_delta, minus_mass = _compute_strength(negative_factors, MINUS_WEIGHTS)

    return {
        "positive_factors": positive_factors,
        "negative_factors": negative_factors,
        "plus_delta": round(plus_delta, 4),
        "minus_delta": round(minus_delta, 4),
        "plus_mass": round(plus_mass, 4),
        "minus_mass": round(minus_mass, 4),
    }


def evaluate_with_mock(transcript: str) -> dict[str, Any]:
    text = transcript or ""
    has_number = bool(re.search(r"\d", text))
    mentions_security = ("セキュリ" in text) or ("監査" in text) or ("SLA" in text.upper())
    mentions_cost = ("費用" in text) or ("コスト" in text) or ("総額" in text)
    asks_question = ("？" in text) or ("?" in text) or ("教えて" in text)
    mentions_case = ("事例" in text) or ("第三者" in text) or ("評価" in text)
    mentions_migration = ("移行" in text) or ("ロックイン" in text)

    benefit_specificity = clamp(0.45 + (0.18 if mentions_security else 0) + (0.12 if mentions_cost else 0) + (0.12 if has_number else 0))
    benefit_fit = clamp(0.42 + (0.20 if asks_question else 0) + (0.16 if mentions_security or mentions_cost else 0) + (0.10 if mentions_migration else 0))
    risk_intensity = clamp(0.18 + (0.12 if not has_number else 0) + (0.10 if not mentions_case else 0) + (0.08 if not mentions_cost else 0))
    risk_specificity = clamp(0.16 + (0.14 if not has_number else 0) + (0.12 if not mentions_case else 0) + (0.08 if not mentions_migration else 0))

    positive_factors = [
        {
            "key": "benefit_specificity",
            "label": POSITIVE_META["benefit_specificity"],
            "score": round(benefit_specificity, 4),
            "comment": "監査・費用・SLA など、提案の具体度を確認。" if mentions_security or mentions_cost else "話題化はできているが、定量根拠はまだ弱い。",
        },
        {
            "key": "benefit_fit",
            "label": POSITIVE_META["benefit_fit"],
            "score": round(benefit_fit, 4),
            "comment": "顧客の優先順位や懸念に直接触れている。" if asks_question or mentions_security or mentions_cost else "顧客ニーズとの接続がまだ弱い。",
        },
    ]
    negative_factors = [
        {
            "key": "risk_intensity",
            "label": NEGATIVE_META["risk_intensity"],
            "score": round(risk_intensity, 4),
            "comment": "定量比較や第三者根拠がまだ不足している。" if not mentions_case else "不安を強める表現は少ない。",
        },
        {
            "key": "risk_specificity",
            "label": NEGATIVE_META["risk_specificity"],
            "score": round(risk_specificity, 4),
            "comment": "移行・事例・評価の具体が残課題。" if not mentions_case or not mentions_migration else "負の具体化は限定的。",
        },
    ]

    plus_delta, plus_mass = _compute_strength(positive_factors, PLUS_WEIGHTS)
    minus_delta, minus_mass = _compute_strength(negative_factors, MINUS_WEIGHTS)
    return {
        "positive_factors": positive_factors,
        "negative_factors": negative_factors,
        "plus_delta": round(plus_delta, 4),
        "minus_delta": round(minus_delta, 4),
        "plus_mass": round(plus_mass, 4),
        "minus_mass": round(minus_mass, 4),
    }


def evaluate_judge(
    *,
    client: Any | None,
    transcript: str,
    model: str,
    judge_k: int = 5,
) -> tuple[dict[str, Any], str]:
    if use_mock_mode() or client is None:
        return evaluate_with_mock(transcript), "mock"
    return evaluate_with_llm(client, transcript, model=model, judge_k=judge_k), "llm"
