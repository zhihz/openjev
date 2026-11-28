| Model | Acc | Pair acc | SelAcc@0.85 | NLL | Brier | ECE | Order-flip | Escalation% | p50 ms | 8Q p50 ms | VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| openjev-base | 69.3% | 30.2% | 70.1% | 4.552 | 0.598 | 0.294 | 14.1% | - | 205 | 1117 | 8004 |
| openjev-kv-debias | 71.0% | 31.1% | 72.1% | 3.930 | 0.556 | 0.267 | 11.1% | - | 437 | 792 | 8499 |
| openjev-kv-debias+tempcal | 71.0% | 31.1% | 92.3% | 0.814 | 0.415 | 0.046 | 11.1% | - | 438 | 792 | 8499 |
| openjev-kv-debias+dyncal | 71.0% | 31.1% | 93.9% | 0.798 | 0.405 | 0.034 | 11.1% | - | 438 | 792 | 8499 |
| openjev-adaptive-think | 72.9% | 37.8% | 74.0% | 4.142 | 0.527 | 0.262 | 18.2% | 29.1% | 536 | 849 | 8499 |
| openjev-adaptive-think+dyncal | 72.9% | 37.8% | 93.0% | 0.782 | 0.386 | 0.042 | 18.2% | 29.1% | 538 | 849 | 8499 |

### Accuracy by benchmark

| Model | belebele | decidebench | s1mb |
|---|---:|---:|---:|
| openjev-base | 97.7% (n=128) | 59.1% (n=450) | 74.2% (n=194) |
| openjev-kv-debias | 97.7% (n=128) | 60.4% (n=450) | 77.8% (n=194) |
| openjev-kv-debias+tempcal | 97.7% (n=128) | 60.4% (n=450) | 77.8% (n=194) |
| openjev-kv-debias+dyncal | 97.7% (n=128) | 60.4% (n=450) | 77.8% (n=194) |
| openjev-adaptive-think | 99.2% (n=128) | 63.6% (n=450) | 77.3% (n=194) |
| openjev-adaptive-think+dyncal | 99.2% (n=128) | 63.6% (n=450) | 77.3% (n=194) |
