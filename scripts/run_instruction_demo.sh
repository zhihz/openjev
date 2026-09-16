#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f data/instruction-4b-assets.json ]]; then
  echo "先下载模型：.venv/bin/python scripts/fetch_instruction.py --repo Qwen/Qwen3-4B-Instruct-2507 --out data/instruction-4b-assets.json"
  exit 1
fi
if [[ "${DECISION_BACKEND:-mlx}" == "mlx" && -x .venv-mlx/bin/python && -f data/instruction-4b-mlx8-assets.json && -f reports/mlx-validation.json ]]; then
  .venv-mlx/bin/python -c 'import json; a=json.load(open("data/instruction-4b-mlx8-assets.json")); v=json.load(open("reports/mlx-validation.json")); assert a["artifact_sha256"] == v["artifact_sha256"] and v["same_top1_on_364_cases"]'
  export DECISION_BACKEND=mlx
  export DECISION_ASSETS="${DECISION_ASSETS:-data/instruction-4b-mlx8-assets.json}"
  exec .venv-mlx/bin/python -m uvicorn decisionmaking.server:app --host 127.0.0.1 --port "${PORT:-8766}"
fi
export DECISION_BACKEND=instruction
export DECISION_ASSETS="${DECISION_ASSETS:-data/instruction-4b-assets.json}"
export DECISION_DEVICE="${DECISION_DEVICE:-mps}"
export DECISION_DTYPE="${DECISION_DTYPE:-float16}"
exec .venv/bin/python -m uvicorn decisionmaking.server:app --host 127.0.0.1 --port "${PORT:-8766}"
