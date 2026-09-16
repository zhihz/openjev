#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/fetch_assets.py
.venv/bin/python scripts/prepare_massive.py
.venv/bin/python scripts/cache_features.py --device "${DEVICE:-cpu}"
.venv/bin/python scripts/train.py --device "${DEVICE:-cpu}"
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_runtime.py
