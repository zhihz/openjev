import json
from pathlib import Path
import pytest
from decisionmaking.data import file_hash
from decisionmaking.schema import DecisionRequest


def test_reading_suite_is_frozen_parallel_test_only():
    root=Path(__file__).resolve().parents[1]/'data/reading-v1'
    if not root.exists():pytest.skip('Optional reading assets not downloaded')
    manifest=json.loads((root/'manifest.json').read_text())
    assert file_hash(root/'suite.jsonl')==manifest['suite_sha256']
    assert manifest['usage']=='test_only_no_training_validation_calibration_or_prompt_selection'
    rows=[json.loads(l) for l in (root/'suite.jsonl').read_text().splitlines()]
    assert len(rows)==128
    families={}
    for row in rows:
        request=DecisionRequest.model_validate(row['request'])
        assert row['expected'] in {o.id for o in request.questions[0].options}
        families.setdefault(row['group_id'],[]).append(row)
    assert len(families)==32
    assert len({r['source_link'] for r in rows})==32
    for group in families.values():
        assert len({r['expected'] for r in group})==1
        assert {(r['state_language'],r['query_language']) for r in group}=={('en','en'),('en','zh'),('zh','en'),('zh','zh')}
