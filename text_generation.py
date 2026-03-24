from __future__ import annotations

import os
from typing import Any, Sequence


def use_mock_mode() -> bool:
    flag = os.getenv("MOCK_MODE", "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    return not bool(os.getenv("OPENAI_API_KEY"))


def build_client() -> Any | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency in mock mode
        raise RuntimeError(
            "OPENAI_API_KEY は設定されていますが、openai パッケージの OpenAI クライアントを import できません。pip install -r requirements.txt を確認してください。"
        ) from exc
    return OpenAI(api_key=api_key)


def _product_name(scenario: dict[str, Any] | None) -> str:
    if not scenario:
        return "提案製品"
    return (
        scenario.get("product_info", {}).get("name")
        or scenario.get("scenario_name")
        or "提案製品"
    )


def generate_sales_text(
    *,
    client: Any | None,
    model: str,
    history_pairs: list[tuple[str, str]],
    history: Sequence[dict[str, Any]],
    state: dict[str, Any],
    scenario: dict[str, Any] | None,
    turn: int,
) -> tuple[str, str]:
    if not use_mock_mode() and client is not None:
        from original_src.sales_agent import generate_sales_talk  # type: ignore
        return generate_sales_talk(client, history_pairs, model=model), "llm"

    last_customer = ""
    for msg in reversed(history):
        if msg.get("role") == "customer":
            last_customer = str(msg.get("text", ""))
            break

    product_name = _product_name(scenario)
    if turn <= 1 or not last_customer:
        text = "まず前提を揃えたいのですが、優先順位は「セキュリティ」「コスト」「移行期間」のどれが最重要でしょうか？"
    else:
        parts: list[str] = ["承知しました。"]
        if "セキュリ" in last_customer or "監査" in last_customer:
            parts.append(f"{product_name} では監査ログと権限管理を標準で提供できます。")
        if "コスト" in last_customer or "費用" in last_customer:
            parts.append("費用は月額と初期移行支援まで総額を分解して提示します。")
        if "SLA" in last_customer or "ロックイン" in last_customer or "移行" in last_customer:
            parts.append("SLA 条件とロックイン回避策、移行ステップも明示します。")
        parts.append("まず監査要件と必要な証跡レベルを教えてください。")
        text = "".join(parts)
    return text[:150], "mock"


def generate_customer_text(
    *,
    client: Any | None,
    model: str,
    conviction: float,
    sales_text: str,
    scenario: dict[str, Any] | None,
    turn: int,
) -> tuple[str, str]:
    if not use_mock_mode() and client is not None:
        from original_src.response_agent import generate_reaction  # type: ignore
        return generate_reaction(client, conviction, sales_text, model=model), "llm"

    if turn <= 1 or conviction < 0.30:
        text = "最優先はセキュリティと監査です。コストは総額が見えない提案は避けたい。まずSLAやロックインを明確にしてほしいです。"
    elif conviction < 0.45:
        text = "監査ログが標準で取れるのは良いですね。費用の分解とSLA条件も確認したいです。第三者の評価や導入事例も出せますか？"
    else:
        text = "方向性は理解できました。概算費用と同規模の導入事例、第三者評価があれば社内説明を進めやすそうです。"
    return text[:100], "mock"
