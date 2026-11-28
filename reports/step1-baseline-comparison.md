| Model | Acc | Pair acc | NLL | Brier | ECE | Order-flip | TV dist | p50 ms | p95 ms | 8Q p50 ms | VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3-4b-openjev | 67.6% | 30.2% | 5.015 | 0.634 | 0.312 | 17.0% | 0.174 | 223 | 467 | 969 | 7805 |
| gliner2.5-decide | 33.8% | 9.6% | 1.681 | 0.825 | 0.252 | 14.1% | 0.088 | 156 | 376 | 609 | 2242 |
| gliner2.5-multi-decide | 37.8% | 8.0% | 1.663 | 0.804 | 0.178 | 14.1% | 0.066 | 61 | 183 | 222 | 1527 |
| kev-4b | ERROR: RuntimeError: kev server exited:   File "/usr/local/lib/python3.13/dist-packages/peft/config.py", line 30, in <module>
  |

### Accuracy by benchmark

| Model | belebele | decidebench |
|---|---:|---:|
| qwen3-4b-openjev | 97.7% (n=128) | 59.1% (n=450) |
| gliner2.5-decide | 34.7% (n=124) | 33.5% (n=376) |
| gliner2.5-multi-decide | 36.3% (n=124) | 38.3% (n=376) |
