import pytest
import torch
from torch import nn
from decisionmaking.adapters import LoRALinear,inject_lora,adapter_state,load_adapter


def test_lora_initial_identity_and_only_adapter_updates():
    torch.manual_seed(3)
    base=nn.Linear(6,4);original=base.weight.detach().clone()
    layer=LoRALinear(base,rank=2,alpha=4)
    x=torch.randn(3,6)
    assert torch.equal(layer(x),base(x))
    opt=torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad],lr=.01)
    layer(x).square().mean().backward();opt.step()
    assert base.weight.grad is None and torch.equal(base.weight,original)
    assert layer.lora_B.abs().sum()>0
    assert not torch.equal(layer(x),base(x))


def test_adapter_roundtrip_and_strict_keys():
    model=nn.ModuleDict({'q_proj':nn.Linear(6,4),'v_proj':nn.Linear(6,4),'other':nn.Linear(6,4)})
    assert len(inject_lora(model,rank=2,alpha=4))==2
    weights=adapter_state(model)
    assert len(weights)==4
    with pytest.raises(ValueError):load_adapter(model,{})
    for k in weights:weights[k].fill_(.1)
    load_adapter(model,weights)
    assert all(torch.equal(v,weights[k]) for k,v in adapter_state(model).items())
    assert not model['other'].weight.requires_grad


def test_differentiable_shared_memory_and_candidate_paths():
    from types import SimpleNamespace
    from decisionmaking.adaptation import AdaptableDecisionModel
    from decisionmaking.model import DecisionHead,HeadConfig
    from decisionmaking.schema import Record,Question,Option
    class Tokenizer:
        def __call__(self,texts,**kwargs):
            ids=torch.tensor([[1,2,3] for _ in texts])
            return {'input_ids':ids,'attention_mask':torch.ones_like(ids)}
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__();self.embedding=nn.Embedding(5,8);self.q_proj=nn.Linear(8,8);self.v_proj=nn.Linear(8,8)
        def forward(self,input_ids,attention_mask,use_cache):
            x=self.embedding(input_ids)
            return SimpleNamespace(last_hidden_state=self.q_proj(x)+self.v_proj(x))
    b=Backbone();m=AdaptableDecisionModel(b,Tokenizer(),DecisionHead(HeadConfig(input_dim=8,width=8,heads=2,layers=1,ff_dim=16)),{'rank':2,'alpha':4},checkpointing=False)
    q=Question(id='q',type='choice',question='test',options=[Option(id='a',description='a'),Option(id='b',description='b')])
    r=Record(id='r',group_id='g',source='test',language='en',state='state',question=q,target=[1,0])
    logits,target=m([r]);logits.square().sum().backward()
    assert b.embedding.weight.grad is None
    assert b.q_proj.lora_B.grad is not None and b.q_proj.lora_B.grad.abs().sum()>0
    assert m.head.state_proj[1].weight.grad.abs().sum()>0
    assert m.head.query_proj[1].weight.grad.abs().sum()>0


def test_dynamic_claims_with_reused_ids_have_no_global_f1():
    from scripts.train import report_metrics
    from decisionmaking.schema import Record,Question,Option
    rows=[]
    for i,descriptions in enumerate([['It is raining.','It is dry.'],['The shop is open.','The shop is closed.']]):
        q=Question(id='q',type='choice',question='Which claim follows?',options=[Option(id=k,description=d) for k,d in zip(['claim0','claim1'],descriptions)])
        rows.append(Record(id=str(i),group_id=str(i),source='test',language='en',state='example',question=q,target=[1,0]))
    assert report_metrics(rows,[torch.tensor([2.,0.])]*2,{})['en/choice']['macro_f1'] is None


@pytest.mark.parametrize('name',['lora-80','semantic-lora-56'])
def test_adapter_artifact_does_not_inherit_stale_pilot_metadata(name):
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/f'checkpoints/{name}.pt'
    if not path.exists():pytest.skip('Run optional adaptation experiment first')
    payload=torch.load(path,weights_only=True,map_location='cpu')
    meta=payload['metadata'];run=meta['adaptation_report']
    assert meta['device']==run['device']
    assert meta['history']==run['history']
    count=sum(v.numel() for key in ['state_dict','adapter_state'] for v in payload[key].values())
    assert meta['trainable_parameters']==run['trainable_parameters']==count
    assert meta['temperatures']=={} and 'metrics_calibrated' not in meta
