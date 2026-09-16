"""Independent joint-encoding baseline. Not SSDT and not a trained probability estimator.

Uses the official Qwen reranker yes/no logit readout; no generate() loop.
"""
import json
import math
from pathlib import Path
import time
import torch
from .encoder import choose_device, synchronize


class RerankerBaseline:
    def __init__(self, assets, device="cpu", dtype=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.assets=json.loads(Path(assets).read_text())
        self.device=choose_device(device)
        self.tokenizer=AutoTokenizer.from_pretrained(self.assets["model_path"],padding_side="left",local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(self.assets["model_path"],local_files_only=True,
            dtype=dtype or (torch.float32 if self.device.type=="cpu" else torch.float16),attn_implementation="sdpa").to(self.device).eval()
        self.model.requires_grad_(False)
        self.yes=self.tokenizer.convert_tokens_to_ids("yes")
        self.no=self.tokenizer.convert_tokens_to_ids("no")

    def prompt(self,state,q,o):
        prefix='<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        instruction="Given the user's message as Document, judge whether the proposed answer correctly answers the question. Distinguish explicit requests from incidental mentions, quoted speech, and negated requests. Multiple requests can coexist."
        query=f"Question: {q.question}\nProposed answer: {o.description}"
        return prefix+f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {state}"+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

    @torch.no_grad()
    def decide(self,request):
        start=time.perf_counter()
        prompts=[self.prompt(request.state,q,o) for q in request.questions for o in q.options]
        scores=[]
        for offset in range(0,len(prompts),8):
            inputs=self.tokenizer(prompts[offset:offset+8],padding=True,truncation=False,return_tensors="pt")
            if inputs.input_ids.shape[1]>1024:raise ValueError("Baseline input exceeds 1024 tokens")
            inputs={k:v.to(self.device) for k,v in inputs.items()}
            logits=self.model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,:]
            z=(logits[:,self.yes]-logits[:,self.no]).float().cpu()
            if not torch.isfinite(z).all():raise ValueError("Non-finite reranker output")
            scores.extend(z.tolist())
        results=[];offset=0
        for q in request.questions:
            z=torch.tensor(scores[offset:offset+len(q.options)]);offset+=len(q.options)
            ps=z.softmax(-1).tolist()
            probs={o.id:p for o,p in zip(q.options,ps)}
            r={"id":q.id,"type":q.type,"choice":q.options[z.argmax().item()].id,"probabilities":probs,
               "raw_match_logits":{o.id:float(v) for o,v in zip(q.options,z)},
               "calibration":"uncalibrated relative ranking weights; not event probabilities",
               "distribution_concentration":1+sum(p*math.log(p) for p in ps if p>0)/math.log(len(ps))}
            if q.type=="binary":r["probability"]=probs[q.positive_id]
            if q.type=="score":r["score"]=sum(p*o.value for p,o in zip(ps,q.options))
            results.append(r)
        synchronize(self.device)
        return {"results":results,"elapsed_ms":(time.perf_counter()-start)*1000,"device":str(self.device),
                "model_revision":self.assets["model_revision"],"status":"reranker_baseline",
                "scope":"Qwen joint cross-encoder baseline, not our shared-state model; uncalibrated rankings"}
