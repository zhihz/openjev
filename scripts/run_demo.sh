#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${DECISION_BACKEND:-instruction}" != "shared" && -f data/instruction-4b-assets.json ]]; then
  exec bash scripts/run_instruction_demo.sh
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "先按 README 安装项目依赖。"
  exit 1
fi
if [[ ! -f checkpoints/pilot.pt && ! -f checkpoints/revision-v2.pt && ! -f "${DECISION_CHECKPOINT:-checkpoints/pilot.pt}" ]]; then
  echo "缺少训练权重；请先运行训练流程。"
  exit 1
fi
export DECISION_DEVICE="${DECISION_DEVICE:-cpu}"
exec .venv/bin/python -m uvicorn decisionmaking.server:app --host 127.0.0.1 --port "${PORT:-8765}"
