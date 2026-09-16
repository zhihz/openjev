import json
from types import SimpleNamespace
import torch
import pytest
from decisionmaking.instruction import InstructionBaseline, messages
from decisionmaking.schema import DecisionRequest


def request():
    return DecisionRequest.model_validate({'state':'蓝色盒子有三个球。', 'questions':[
        {'id':'q', 'type':'binary', 'question':'盒子是否为空？', 'positive_id':'yes',
         'options':[{'id':'yes','description':'是，空盒子'}, {'id':'no','description':'否，里面有球'}]}]})


def test_prompt_independent_of_ids_option_order_and_unrelated_questions():
    req = request(); q = req.questions[0]
    a, order = messages(req.state, q)
    changed = q.model_copy(deep=True)
    changed.id = 'arbitrary-task-name'
    changed.options.reverse()
    for i, o in enumerate(changed.options): o.id = str(i)
    b, _ = messages(req.state, changed)
    assert a == b
    payload = json.loads(a[1]['content'])
    assert payload['question'] == q.question
    assert list(payload['candidates'].values()) == [o.description for o in order]
    changed.question = 'How many balls are inside?'
    assert messages(req.state, changed)[0] != a


class Inputs(dict):
    @property
    def input_ids(self): return self['input_ids']


class Tokenizer:
    length = 5
    def apply_chat_template(self, chat, **kwargs):
        assert kwargs['enable_thinking'] is False
        return json.dumps(chat)
    def __call__(self, *args, **kwargs):
        return Inputs(input_ids=torch.ones((1,self.length),dtype=torch.long))


def fake_runtime():
    rt = InstructionBaseline.__new__(InstructionBaseline)
    rt.device = torch.device('cpu'); rt.tokenizer = Tokenizer()
    rt.label_ids = [1,2,3,4,5,6,7,8]
    rt.assets = {'model_revision':'test'}; rt.protocol_sha256 = 'test'
    rt.protocol = {'max_input_tokens':4096}
    rt.model = lambda **kwargs: SimpleNamespace(logits=torch.tensor([[[0.,2.,-1.,0.,0.,0.,0.,0.,0.]]]))
    return rt


def test_probability_readout_maps_labels_back_to_semantic_options():
    rt = fake_runtime(); req = request()
    result = rt.decide(req)['results'][0]
    # Unicode sorted order puts 否 before 是; highest label must map to no.
    assert result['choice'] == 'no'
    assert result['probability'] == result['probabilities']['yes']
    assert sum(result['probabilities'].values()) == pytest.approx(1)
    assert 0 < result['candidate_token_mass'] < 1
    req.questions[0].options.reverse()
    assert rt.decide(req)['results'][0]['probabilities'] == result['probabilities']
    req.questions.append(req.questions[0].model_copy(update={'id':'another'}))
    assert rt.decide(req)['results'][0] == result


def test_length_rejected_before_model_call():
    rt = fake_runtime(); rt.tokenizer.length = 4097
    rt.model = lambda **kwargs: pytest.fail('Must reject before forward')
    with pytest.raises(ValueError, match='no truncation'):
        rt.decide(request())
