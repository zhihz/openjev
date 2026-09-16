# Frozen baseline — 2026-09-17

The pre-branding source, web UI, documentation, tests, and reports were copied into a local-only snapshot. Existing weights and data were left in place and SHA-256 hashed. No training or inference scoring changes are part of this branding release.

The local manifest contains 229 entries. It is excluded from publication because the snapshot includes historical development artifacts. The public [model identity](model-identity.json) records the evaluated converted files and aggregate artifact identity; [benchmark summary](benchmark-summary.json) records source report hashes and aggregate results. Hashes identify evidence but do not substitute for distributing the full reproduction materials.

The new UI and documentation are a separate presentation revision. The frozen backend is Qwen3-4B-Instruct-2507, MLX 8-bit; its source revision is cdbee75f17c01a7cc42f958dc650907174af0554. Full-precision weights remain available locally.
