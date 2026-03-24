# Compute starter (Step 4)

このディレクトリは **Step 4: 関西大学側の研究コードを `/v1/turn` に包む** ための FastAPI MVP です。

## 方針
- 契約通り、`POST /v1/turn` は **1 ターン分の結果 JSON** を同期で返します。
- BFF はこの結果を UI イベントへ分解します。
- 研究コードの Sales / Customer / Judge プロンプトは `original_src/` に同梱しています。
- API キーが無い場合でも確認できるよう、**Mock mode** で動きます。

## ディレクトリ構成
- `main.py` : FastAPI エントリーポイント
- `history_adapter.py` : `{role,text}` → `(sales, customer)` ペア変換
- `judge_adapter.py` : Judge の構造化ラッパー
- `state_update.py` : `spec` / `research_cli` の 2 系統更新
- `text_generation.py` : Sales / Customer の mock / LLM 切替
- `original_src/` : 元の研究コード（コピー）

## セットアップ
```bash
cd compute
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 起動（Mock mode）
```bash
MOCK_MODE=true uvicorn main:app --reload --port 8000
```

## 起動（LLM mode）
```bash
export OPENAI_API_KEY=YOUR_KEY
MOCK_MODE=false uvicorn main:app --reload --port 8000
```

## State update の切替
既定は資料の式に合わせた `spec` です。

```bash
STATE_UPDATE_MODE=spec         # 既定: beta_update_eq2_v1
STATE_UPDATE_MODE=research_cli # 既存 CLI の lambda * delta 更新に近い
```

## 動作確認
```bash
curl http://localhost:8000/health
```

```bash
curl -X POST http://localhost:8000/v1/turn   -H 'Content-Type: application/json'   --data @../samples/turn1_request.json
```

## 補足
- `judge_aggregation` はこの MVP では `median` のみ実装しています。
- `positive_factors[]` / `negative_factors[]` は、元の 2 + 2 観点をそのまま返します。
- Step 5 で BFF とつなぐときは、まず `samples/replay_sample.jsonl` と出力が揃うかを見てください。
