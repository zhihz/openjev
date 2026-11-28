| Model | Acc | DecideBench | S1MB | Belebele | Pair acc | SelAcc@0.85 | NLL | Brier | ECE | Order-flip | Escalation% | p50 ms | 8Q p50 ms | VRAM MB | Skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openjev-base | 69.3% | 59.1% | 74.2% | 97.7% | 30.2% | 70.1% | 4.552 | 0.598 | 0.294 | 14.1% | - | 205 | 1117 | 8004 | 6 |
| openjev-kv-debias | 71.0% | 60.4% | 77.8% | 97.7% | 31.1% | 72.1% | 3.930 | 0.556 | 0.267 | 11.1% | - | 437 | 792 | 8499 | 6 |
| openjev-kv-debias+tempcal | 71.0% | 60.4% | 77.8% | 97.7% | 31.1% | 92.3% | 0.814 | 0.415 | 0.046 | 11.1% | - | 438 | 792 | 8499 | 6 |
| openjev-kv-debias+dyncal | 71.0% | 60.4% | 77.8% | 97.7% | 31.1% | 93.9% | 0.798 | 0.405 | 0.034 | 11.1% | - | 438 | 792 | 8499 | 6 |
| openjev-adaptive-think | 72.9% | 63.6% | 77.3% | 99.2% | 37.8% | 74.0% | 4.142 | 0.527 | 0.262 | 18.2% | 29.1% | 536 | 849 | 8499 | 6 |
| openjev-adaptive-think+dyncal | 72.9% | 63.6% | 77.3% | 99.2% | 37.8% | 93.0% | 0.782 | 0.386 | 0.042 | 18.2% | 29.1% | 538 | 849 | 8499 | 6 |
| bge-reranker-v2-m3 | 34.6% | 30.0% | 44.5% | 35.2% | 4.9% | 42.6% | 1.519 | 0.764 | 0.126 | 0.0% | - | 53 | 164 | 1789 | 0 |
| gliner2.5-decide | ERROR: OutOfMemoryError: CUDA out of memory. Tried to allocate 3.67 GiB. GPU 0 has a total capacity of 14.56 GiB of which 2.71  |
| gliner2.5-multi-decide | ERROR: OutOfMemoryError: CUDA out of memory. Tried to allocate 2.25 GiB. GPU 0 has a total capacity of 14.56 GiB of which 269.8 |
| laya-421m | 45.8% | 44.2% | 59.5% | 29.7% | 14.2% | 100.0% | 1.210 | 0.651 | 0.066 | 32.0% | - | 45 | 148 | 2409 | 0 |
| gliclass-multilang | 37.0% | 33.6% | 46.5% | 34.4% | 8.4% | 36.7% | 17.406 | 1.262 | 0.632 | 20.0% | - | 108 | 446 | 3480 | 0 |
| kev-4b | ERROR: RuntimeError: kev server (jaredpalmer/kev-4b) exited with code 1: ^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.13/dist |
| kev-0.8b | ERROR: RuntimeError: kev server (jaredpalmer/kev-0.8b) exited with code 1: ^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.13/di |

### Accuracy by benchmark

| Model | belebele | decidebench | s1mb |
|---|---:|---:|---:|
| openjev-base | 97.7% (n=128) | 59.1% (n=450) | 74.2% (n=194) |
| openjev-kv-debias | 97.7% (n=128) | 60.4% (n=450) | 77.8% (n=194) |
| openjev-kv-debias+tempcal | 97.7% (n=128) | 60.4% (n=450) | 77.8% (n=194) |
| openjev-kv-debias+dyncal | 97.7% (n=128) | 60.4% (n=450) | 77.8% (n=194) |
| openjev-adaptive-think | 99.2% (n=128) | 63.6% (n=450) | 77.3% (n=194) |
| openjev-adaptive-think+dyncal | 99.2% (n=128) | 63.6% (n=450) | 77.3% (n=194) |
| bge-reranker-v2-m3 | 35.2% (n=128) | 30.0% (n=450) | 44.5% (n=200) |
| laya-421m | 29.7% (n=128) | 44.2% (n=450) | 59.5% (n=200) |
| gliclass-multilang | 34.4% (n=128) | 33.6% (n=450) | 46.5% (n=200) |
