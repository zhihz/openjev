import hashlib
import json
from pathlib import Path

from .schema import Record


def load_records(path):
    return [Record.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit_splits(paths):
    seen_groups, seen_text, counts = {}, {}, {}
    for name, path in paths.items():
        rows = load_records(path)
        if not rows:
            raise ValueError(f"Empty split: {name}")
        ids = set()
        for row in rows:
            if row.id in ids:
                raise ValueError(f"Duplicate record: {row.id}")
            ids.add(row.id)
            for key, registry in [(row.group_id, seen_groups), (row.state.strip().casefold(), seen_text)]:
                if key in registry and registry[key] != name:
                    raise ValueError(f"Cross-split leakage between {name} and {registry[key]}")
                registry[key] = name
        counts[name] = {"records": len(rows), "groups": len({r.group_id for r in rows}), "sha256": file_hash(path)}
    return counts
