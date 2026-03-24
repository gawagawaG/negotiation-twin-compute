#!/usr/bin/env python3
"""
顧客の納得度（賛成・反対寄与）を算出するモデル。

メリット評価（plusエージェント）とデメリット評価（minusエージェント）を順に実行し、
結果を累積スコアへ加算した上で最終的な納得度 a / (a + b) を返します。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from openai import OpenAI

from rubric_plus_eval import evaluate_transcript as evaluate_plus_transcript
from rubric_minus_eval import evaluate_transcript as evaluate_minus_transcript


@dataclass
class ConvictionState:
    """賛成・反対寄与を保持する状態クラス。"""
    # 初期値の設定
    # support_contribution → α，
    # oppose_contribution → β
    support_contribution: float = 0.01
    oppose_contribution: float = 20.0
    lambda_value: float = 0.8
    conviction: float = 0.01

    def __post_init__(self) -> None:
        """初期化後にconvictionを計算する。"""
        if self.support_contribution + self.oppose_contribution > 0:
            self.conviction = self.support_contribution / (self.support_contribution + self.oppose_contribution)
        else:
            self.conviction = 0.01

    # パラメータの更新
    def update(self, plus_delta: float, minus_delta: float) -> None:
        # 顧客エージェントの数理モデルに従って、パラメータを更新
        self.support_contribution += self.lambda_value * plus_delta* (1 - self.conviction)
        self.oppose_contribution += self.lambda_value * minus_delta * self.conviction
        # print(self.support_contribution)
        # print(self.oppose_contribution)
        self.conviction = self.support_contribution / (self.support_contribution + self.oppose_contribution)

    # 結果の出力
    def to_dict(self, last_plus: float, last_minus: float) -> Dict[str, Any]:
        """
        結果の出力
        last_plus: 直近のメリット寄与
        last_minus: 直近のデメリット寄与
        戻り値: 評価結果（メリット・デメリットの場合は辞書、納得度モデルの場合は納得度）
        """
        return {
            "plus_delta": last_plus,
            "minus_delta": last_minus,
            "support_contribution": self.support_contribution,
            "oppose_contribution": self.oppose_contribution,
            "conviction": self.conviction,
        }


def evaluate_conviction(
    client: OpenAI,
    transcript: str,
    model: str = "gpt-4o-mini",
    state: Optional[ConvictionState] = None,
) -> Dict[str, Any]:
    """
    メリット・デメリット評価を順に実行し、納得度を算出する。
    Args:
        client: OpenAI クライアント。
        transcript: 評価対象テキスト。
        model: 利用するモデル名。
        state: 賛成/反対寄与を保持する状態（未指定なら新規に初期化）。
    Returns:
        plus/minusの直近スコアと、累積寄与・納得度を含む辞書。
    """
    if state is None:
        state = ConvictionState()

    plus_score = evaluate_plus_transcript(client, transcript, model)
    minus_score = evaluate_minus_transcript(client, transcript, model)

    state.update(plus_score, minus_score)
    return state.to_dict(plus_score, minus_score)

