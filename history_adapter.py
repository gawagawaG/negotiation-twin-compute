from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple


def trim_history(history: Sequence[dict], max_messages: int | None) -> list[dict]:
    if max_messages is None or max_messages <= 0:
        return list(history)
    return list(history[-max_messages:])


def to_conversation_pairs(history: Iterable[dict]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    pending_sales: str | None = None

    for msg in history:
        role = msg.get("role")
        text = str(msg.get("text", ""))
        if role == "sales":
            if pending_sales is not None:
                pairs.append((pending_sales, ""))
            pending_sales = text
        elif role == "customer":
            if pending_sales is None:
                pairs.append(("", text))
            else:
                pairs.append((pending_sales, text))
                pending_sales = None

    if pending_sales is not None:
        pairs.append((pending_sales, ""))
    return pairs


def latest_text(history: Sequence[dict], role: str) -> str:
    for msg in reversed(history):
        if msg.get("role") == role:
            return str(msg.get("text", ""))
    return ""
