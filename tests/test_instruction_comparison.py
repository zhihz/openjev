import copy
import json
import pytest
from scripts.compare_instruction import compare


def report():
    return {'suite_sha256':'suite','protocol_sha256':'protocol','project_training':False,
            'checkpoint_sha256_or_revision':'revision','dtype':'float16','correct':1,'n':1,'screening_passed':True,
            'results':[{'id':'r','request':{'state':'test'},'expected':'a','task_family':'reading',
                        'elapsed_ms':10,'correct':True,'prediction':{'probabilities':{'a':.8,'b':.2}}}]}


def test_comparison_rejects_different_protocol_or_inputs(tmp_path):
    a=tmp_path/'a.json';b=tmp_path/'b.json';base=report()
    a.write_text(json.dumps(base));b.write_text(json.dumps(base))
    assert compare([a,b])['models'][1]['regressed_vs_first']==0
    changed=copy.deepcopy(base);changed['protocol_sha256']='different'
    b.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='protocol'):compare([a,b])
    changed=copy.deepcopy(base);changed['results'][0]['expected']='b'
    b.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='requests or labels'):compare([a,b])
