#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Assets for the original pilot must already exist. These operations are local
# except the explicit public NLI download. No paid services are invoked.
.venv/bin/python scripts/fetch_nli.py
.venv/bin/python scripts/build_behavior_suite.py
.venv/bin/python scripts/prepare_revision.py
.venv/bin/python scripts/cache_features.py --device cpu --data-dir data/revision --feature-dir data/revision-features --report-name revision-encoding
.venv/bin/python scripts/train.py --device cpu --epochs 8 --data-dir data/revision --feature-dir data/revision-features --scope 'Experimental revision: filtered intent anchors, synthetic request contrasts, small bilingual NLI; arbitrary tasks unvalidated' --output checkpoints/revision.pt
.venv/bin/python -m pytest -q
# A failing behavioral gate deliberately stops here. It must not auto-deploy.
.venv/bin/python scripts/audit_behavior.py --checkpoint checkpoints/revision.pt --out reports/behavior-revision.json --require-all
