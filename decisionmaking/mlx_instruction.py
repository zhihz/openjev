"""Same fixed candidate protocol, native MLX execution of local 8-bit weights."""
import hashlib
import json
import time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from .prompts import SYSTEM, LABELS, messages


class MLXInstruction:
    runtime_dtype = "int8-float16"
    evaluation_backend = "instruction_mlx8"
    device = "mlx"

    def __init__(self, assets):
        self.assets = json.loads(Path(assets).read_text())
        self.model, self.tokenizer = load(self.assets['model_path'])
        self.model.eval()
        mx.set_cache_limit(256 * 1024 * 1024)
        self.label_ids = [self.tokenizer.encode(x, add_special_tokens=False) for x in LABELS]
        if any(len(x) != 1 for x in self.label_ids): raise ValueError('Labels must be single tokens')
        self.label_ids = [x[0] for x in self.label_ids]
        self.protocol = {"system": SYSTEM, "ordering": "description Unicode ascending",
                         "readout": "single next-token label softmax", "enable_thinking": False,
                         "max_input_tokens": 4096, "calibration": "none"}
        self.protocol_sha256 = hashlib.sha256(json.dumps(self.protocol, sort_keys=True).encode()).hexdigest()

    def decide(self, request):
        start = time.perf_counter(); results = []
        for q in request.questions:
            chat, ordered = messages(request.state, q)
            prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            if len(tokens) > 4096: raise ValueError('Input exceeds 4096 tokens; no truncation applied')
            # Official Qwen3 forward, projecting only the final position, as in
            # the reference runtime's logits_to_keep=1. No output-answer cache.
            h = self.model.model(mx.array([tokens]))[:, -1:, :]
            logits = (self.model.model.embed_tokens.as_linear(h) if self.model.args.tie_word_embeddings
                      else self.model.lm_head(h))[0, -1].astype(mx.float32)
            z = logits[mx.array(self.label_ids[:len(ordered)])]
            ps = mx.softmax(z)
            mass = mx.exp(mx.logsumexp(z)-mx.logsumexp(logits))
            finite = mx.all(mx.isfinite(logits))
            mx.eval(ps, z, mass, finite)
            if not finite.item(): raise ValueError('Non-finite model output')
            values = ps.tolist(); raw = z.tolist()
            probs = {o.id:p for o,p in zip(ordered, values)}
            r = {'id':q.id,'type':q.type,'choice':ordered[max(range(len(raw)), key=raw.__getitem__)].id,
                 'probabilities':{o.id:probs[o.id] for o in q.options},
                 'raw_label_logits':{o.id:v for o,v in zip(ordered,raw)},
                 'candidate_token_mass':mass.item(),'input_tokens':len(tokens),
                 'calibration':'uncalibrated distribution conditional on supplied candidate labels'}
            if q.type=='binary':r['probability']=probs[q.positive_id]
            if q.type=='score':r['score']=sum(probs[o.id]*o.value for o in q.options)
            results.append(r)
        return {'results':results,'elapsed_ms':(time.perf_counter()-start)*1000,'device':'mlx',
                'model_revision':self.assets['model_revision'],'artifact_sha256':self.assets['artifact_sha256'],
                'protocol_sha256':self.protocol_sha256,'status':'instruction_baseline',
                'implementation':'mlx-int8-v1','scope':'Frozen general instruction baseline; local 8-bit weights; no project training',
                'active_memory_bytes':mx.get_active_memory(),'peak_memory_bytes':mx.get_peak_memory()}
