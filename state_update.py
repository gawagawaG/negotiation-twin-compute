from __future__ import annotations

from typing import Literal

StateUpdateMode = Literal["spec", "research_cli"]


def mu(alpha: float, beta: float) -> float:
    total = alpha + beta
    if total <= 0:
        return 0.0
    return alpha / total


def update_state(
    *,
    alpha: float,
    beta: float,
    plus_delta: float,
    minus_delta: float,
    plus_mass: float,
    minus_mass: float,
    mode: StateUpdateMode = "spec",
    lambda_value: float = 0.8,
) -> dict:
    mu_prev = mu(alpha, beta)

    if mode == "research_cli":
        alpha_new = alpha + lambda_value * plus_delta * (1 - mu_prev)
        beta_new = beta + lambda_value * minus_delta * mu_prev
        model_id = "research_cli_conviction_v1"
    else:
        alpha_new = alpha + plus_mass * (1 - mu_prev)
        beta_new = beta + minus_mass * mu_prev
        model_id = "beta_update_eq2_v1"

    mu_new = mu(alpha_new, beta_new)
    return {
        "alpha_prev": round(alpha, 4),
        "beta_prev": round(beta, 4),
        "mu_prev": round(mu_prev, 4),
        "alpha_new": round(alpha_new, 4),
        "beta_new": round(beta_new, 4),
        "mu_new": round(mu_new, 4),
        "delta_mu": round(mu_new - mu_prev, 4),
        "model_id": model_id,
    }
