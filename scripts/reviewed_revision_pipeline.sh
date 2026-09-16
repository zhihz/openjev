#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/fetch_nli.py
.venv/bin/python scripts/build_behavior_suite.py
.venv/bin/python scripts/prepare_revision.py
.venv/bin/python scripts/prepare_reminder_revision.py
.venv/bin/python scripts/cache_features.py --device cpu --data-dir data/revision-v2 --feature-dir data/revision-v2-features --report-name revision-v2-encoding
.venv/bin/python scripts/train.py --device cpu --epochs 8 --data-dir data/revision-v2 --feature-dir data/revision-v2-features --scope 'Experimental V0 revision 2: agent-reviewed reminders, intents, synthetic contrasts and NLI; not accepted' --output checkpoints/revision-v2.pt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/audit_behavior.py --checkpoint checkpoints/revision-v2.pt --out reports/behavior-revision-v2.json --require-all
