from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Negotiation Twin Compute API")


class TurnRequest(BaseModel):
    schema_version: str
    request_id: str
    session_id: str
    turn: int
    history: List[Dict[str, str]] = Field(default_factory=list)
    state: Dict[str, float]
    scenario_id: Optional[str] = None
    config: Optional[Dict[str, Any]] = None


def mu(alpha: float, beta: float) -> float:
    return alpha / (alpha + beta)


@app.get('/health')
def health() -> Dict[str, Any]:
    return {"ok": True}


@app.post('/v1/turn')
def turn(req: TurnRequest) -> Dict[str, Any]:
    alpha = float(req.state.get('alpha', 2.0))
    beta = float(req.state.get('beta', 8.0))
    mu_prev = mu(alpha, beta)

    alpha_new = alpha + 1.0
    beta_new = beta + 0.2
    mu_new = mu(alpha_new, beta_new)

    return {
        "schema_version": "compute-turn-v0.1",
        "request_id": req.request_id,
        "session_id": req.session_id,
        "turn": req.turn,
        "sales": {"text": "（ダミー）まず条件整理から始めます。優先順位は何でしょうか？"},
        "judge": {
            "k": 5,
            "aggregation": "median",
            "positive_factors": [
                {"key": "hearing", "label": "課題ヒアリング", "score": 0.70, "comment": "質問が明確"}
            ],
            "negative_factors": [
                {"key": "objective_data", "label": "客観的根拠/データ不足", "score": 0.40, "comment": "数値根拠がない"}
            ],
        },
        "state_update": {
            "model_id": "beta_update_eq2_v1",
            "alpha_prev": alpha,
            "beta_prev": beta,
            "mu_prev": round(mu_prev, 4),
            "alpha_new": alpha_new,
            "beta_new": beta_new,
            "mu_new": round(mu_new, 4),
            "delta_mu": round(mu_new - mu_prev, 4),
        },
        "customer": {"text": "（ダミー）セキュリティが最優先です。"},
    }
