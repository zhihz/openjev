# Open JEV

[English](README.md) | **简体中文**

<p><a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0" height="20"></a> <a href="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507"><img src="https://img.shields.io/badge/Backbone-Qwen3--4B--Instruct--2507-indigo.svg" alt="Backbone: Qwen3-4B-Instruct-2507" height="20"></a></p>

**输入资料、自然语言问题与候选答案，在本机获取中英双语归一化概率决策——无需微调大模型权重。**

Open JEV 基于冻结的 `Qwen3-4B-Instruct-2507`（固定版本 `cdbee75f17c01a7cc42f958dc650907174af0554`），在零基座微调的前提下将任意给定候选项的判断统一为受控的概率分布输出，省去自由文本解析风险。现已在网页端与 `/decide` API 中原生支持 `base`、`kv-debias+dyncal`、`adaptive-think+dyncal` 三种推理模式自由切换。

> **独立非关联声明：** Open JEV 是受 [TypeSafe 的 Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) 启发的独立开源替代项目，与 TypeSafe 无关联，未经其赞助或背书，不包含 Jev 的专有代码、权重或 RLCD 实现。

---

## 实验基准与探索性同测试集对比

以下 Colab T4 评测为不同参数规模（`4B` vs `0.4B–2B`）、语言覆盖与模型接口之间的**探索性同测试集对比**，不宣称确立竞品优劣。

- **数据集（共 `778` 题）：** **DecideBench**（`450` 题，涵盖 9 个任务族的 `225` 组对照样本）、**S1MB**（`200` 题，涵盖 `contract_nli`、`ethics`、`laya__typed_decisions`、`laya__enron_spam`、`laya__ag_news` 5 个子集）以及 **Belebele**（`128` 题，32 个资料族 × 4 种 `en/zh` 语言视角）。Open JEV 严格拒绝截断，跳过 `6` 条超 `4,096` token 的 `s1mb/contract_nli` 样本（`n=772`，S1MB `n=194`）。
- **硬件与指标：** Google Colab Tesla T4（`16 GB` VRAM，可用 `14.56 GiB`，FP16），评测准确率（Acc）、成对准确率（Pair acc）、高置信选择准确率（`SelAcc@0.85`）、NLL、多分类 Brier、10 等宽分箱 ECE、排列翻转率（Flip，`n=99` Open JEV / `n=100` 基线）、单题 `p50` 延迟、8 题共享资料 `p50`（`8Q p50`）与峰值显存。

![Open JEV Colab T4 渐进消融演进图](docs/images/openjev-ablation-zh.svg)

### 表 1：渐进消融对比（`n=772`，Colab T4 FP16）

| 变体配置 | Acc | Pair acc | SelAcc@0.85 (覆盖率) | NLL | Brier | ECE | Flip | Esc% | p50 ms | 8Q p50 ms | VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `openjev-base` | 69.3% | 30.2% | 70.1% (96.8%) | 4.552 | 0.598 | 0.294 | 14.1% | - | $\colorbox{#dbeafe}{\color{#1e3a8a}\textbf{\ 205\ }}$ | 1,117 | $\colorbox{#dbeafe}{\color{#1e3a8a}\textbf{\ 8,004\ }}$ |
| `openjev-kv-debias` | 71.0% | 31.1% | 72.1% (93.9%) | 3.930 | 0.556 | 0.267 | $\colorbox{#16a34a}{\color{white}\textbf{\ 11.1\%\ }}$ | - | 437 | $\colorbox{#16a34a}{\color{white}\textbf{\ 792\ }}$ | 8,499 |
| `openjev-kv-debias+tempcal` | 71.0% | 31.1% | 92.3% (32.0%) | 0.814 | 0.415 | 0.046 | $\colorbox{#16a34a}{\color{white}\textbf{\ 11.1\%\ }}$ | - | 438 | $\colorbox{#16a34a}{\color{white}\textbf{\ 792\ }}$ | 8,499 |
| $\colorbox{#15803d}{\color{white}\textbf{\ openjev-kv-debias+dyncal\ }}$ | 71.0% | 31.1% | $\colorbox{#16a34a}{\color{white}\textbf{\ 93.9\%\ }}$ (32.0%) | 0.798 | 0.405 | $\colorbox{#16a34a}{\color{white}\textbf{\ 0.034\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 11.1\%\ }}$ | - | 438 | $\colorbox{#16a34a}{\color{white}\textbf{\ 792\ }}$ | 8,499 |
| `openjev-adaptive-think` | $\colorbox{#16a34a}{\color{white}\textbf{\ 72.9\%\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 37.8\%\ }}$ | 74.0% (97.7%) | 4.142 | 0.527 | 0.262 | 18.2% | 29.1% | 536 | 849 | 8,499 |
| $\colorbox{#15803d}{\color{white}\textbf{\ openjev-adaptive-think+dyncal\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 72.9\%\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 37.8\%\ }}$ | 93.0% (36.9%) | $\colorbox{#16a34a}{\color{white}\textbf{\ 0.782\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 0.386\ }}$ | 0.042 | 18.2% | 29.1% | 538 | 849 | 8,499 |

*说明：* (1) 校准后 `SelAcc@0.85` 切换至更严格的置信工作点（覆盖率由 `96.8%` 降至 `32.0%` / `36.9%`），以覆盖率换取高精度而非固定覆盖率下的提升。(2) 单题 `p50` 由 `205 ms` 升至 `437–538 ms`（`2.1×–2.6×`），源于双轮去偏与 System 2 短思考。(3) 第 2 步纯 KV 消融（[`reports/step2-ablation-comparison.json`](reports/step2-ablation-comparison.json)，`n=578`）：仅启用 `prefix_kv`（`qwen3-4b-kv`）即可将 `8Q p50` 从 `904 ms` 降至 `623 ms`（`-31.1%`），且保持 `67.6%` 准确率不变。

![Open JEV 与开源基线在 Colab T4 上的对比](docs/images/openjev-competitors-zh.svg)

### 表 2：探索性同测试集竞品对比（Colab T4 FP16）

| 模型 | $n$ (跳过) | Acc | Pair acc | SelAcc@0.85 (覆盖率) | NLL | Brier | ECE | Flip | p50 ms | 8Q p50 ms | VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $\colorbox{#15803d}{\color{white}\textbf{\ Open JEV (KV+Debias+DynCal)\ }}$ | 772 (6) | 71.0% | 31.1% | 93.9% (32.0%) | 0.798 | 0.405 | $\colorbox{#16a34a}{\color{white}\textbf{\ 0.034\ }}$ | 11.1% | 438 | 792 | 8,499 |
| $\colorbox{#15803d}{\color{white}\textbf{\ Open JEV (Adaptive+DynCal)\ }}$ | 772 (6) | $\colorbox{#16a34a}{\color{white}\textbf{\ 72.9\%\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 37.8\%\ }}$ | 93.0% (36.9%) | $\colorbox{#16a34a}{\color{white}\textbf{\ 0.782\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 0.386\ }}$ | 0.042 | 18.2% | 538 | 849 | 8,499 |
| `laya-421m` | 778 (0) | 45.8% | 14.2% | 100.0% (0.8%) | 1.210 | 0.651 | 0.066 | 32.0% | $\colorbox{#dbeafe}{\color{#1e3a8a}\textbf{\ 45\ }}$ | $\colorbox{#dbeafe}{\color{#1e3a8a}\textbf{\ 148\ }}$ | 2,409 |
| `gliclass-multilang` | 778 (0) | 37.0% | 8.4% | N/A* | N/A* | N/A* | N/A* | 20.0% | 108 | 446 | 3,480 |
| `bge-reranker-v2-m3` | 778 (0) | 34.6% | 4.9% | 42.6% (7.8%) | 1.519 | 0.764 | 0.126 | $\colorbox{#dbeafe}{\color{#1e3a8a}\textbf{\ 0.0\%\ }}$ | 53 | 164 | $\colorbox{#dbeafe}{\color{#1e3a8a}\textbf{\ 1,789\ }}$ |

*对比口径与附注：*
1. **`gliclass-multilang` 标注 `N/A*`：** 冻结的 Colab T4 运行调用了 `ZeroShotClassificationPipeline(..., classification_type="single-label")`，仅返回 Top-1 标签并将其他候选置零，导致 `SelAcc`、`NLL`、`Brier` 与 `ECE` 失真；已在 [`eval/competitors.py`](eval/competitors.py) 中修复为 `classification_type="multi-label"` 供后续复测。
2. **参数规模与算力差异：** Open JEV 采用 `4B` FP16 模型（`8,499 MB` 显存，单题 `p50` `438–538 ms`），而对比基线为 `421M–~2B` 轻量模型（`1,789–3,480 MB` 显存，`45–108 ms` `p50`），且未在独立开发集上为各竞品单独微调适配器。
3. **语言覆盖差异（`laya-421m`）：** `laya-421m` 为纯英文模型，在 Belebele 中文/跨语言视角仅得 `18.8%–31.2%`。在纯英文 `en→en` 子集（`n=676` vs `682`）上，`openjev-adaptive-think+dyncal` 准确率为 `69.2%`，对比 `laya-421m` 的 `48.7%`（差距为 `+20.5 pp`，而非全集 `+27.1 pp`）。
4. **接口、分母与校准非对称性：** `bge-reranker-v2-m3` 为检索重排器，通过成对 logits softmax 适配（因此翻转率为 `0.0%`）。Open JEV 跳过 `6` 条超长样本（`n=772` vs `778`；翻转率 `n=99` vs `100`），且 5 折 OOF 校准/先验/阈值均在同一 `772` 题测试集上拟合或选取（未附带分组自助法置信区间），而竞品为零样本推理。
5. **其他已测基线：** `gliner2.5-decide` 与 `gliner2.5-multi-decide` 在 T4 全量 `n=778` 运行时触发 CUDA OOM（第 1 步 `n=500`、跳过 `78` 题时，准确率分别为 `33.8%` / `37.8%`，ECE 为 `0.252` / `0.178`，显存 `2,242` / `1,527 MB`）。`kev-4b` 与 `kev-0.8b` 因 Colab 环境 `peft` 与 `transformers 5.x` 的 `BloomPreTrainedModel` 导入冲突未能启动。

### 表 3：分基准与纯英文（`en→en`）准确率拆解

| 模型 | DecideBench ($n=450$) | S1MB ($n=194/200$) | Belebele ($n=128$) | `en→en` ($n=676/682$) | 运行特征定位 |
|---|---:|---:|---:|---:|---|
| `openjev-base` | 59.1% | 74.2% (194) | 97.7% | 65.1% (676) | 未校准单步基线（`205 ms` `p50`） |
| $\colorbox{#15803d}{\color{white}\textbf{\ Open JEV (KV+Debias+DynCal)\ }}$ | 60.4% | $\colorbox{#16a34a}{\color{white}\textbf{\ 77.8\%\ }}$ (194) | 97.7% | 67.2% (676) | 最低 OOF ECE（`0.034`），`11.1%` 翻转率，`792 ms` `8Q p50` |
| $\colorbox{#15803d}{\color{white}\textbf{\ Open JEV (Adaptive+DynCal)\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 63.6\%\ }}$ | 77.3% (194) | $\colorbox{#16a34a}{\color{white}\textbf{\ 99.2\%\ }}$ | $\colorbox{#16a34a}{\color{white}\textbf{\ 69.2\%\ }}$ (676) | 最高准确率（`72.9%` / `37.8%` Pair，`0.782` NLL） |
| `laya-421m` | 44.2% | 59.5% (200) | 29.7% | 48.7% (682) | 极致低延迟英文端侧模型（`45 ms`，`2.4 GB`），`en→en` 低 `20.5 pp` |
| `gliclass-multilang` | 33.6% | 46.5% (200) | 34.4% | 37.7% (682) | 零样本多语言分类基线（`108 ms`，`3.5 GB`） |
| `bge-reranker-v2-m3` | 30.0% | 44.5% (200) | 35.2% | 34.8% (682) | 顺序不变（`0.0%` 翻转）检索重排器（`53 ms`，`1.8 GB`） |

---

## 界面演示

![Open JEV 中文界面：中文资料、两个问题及模型真实推理结果](docs/images/demo-zh.png)

*中文界面与中文示例使用 `Qwen3-4B-Instruct-2507`（`CUDA FP16`）在 `kv-debias+dyncal` 模式下的真实推理结果渲染。网页端支持直接切换 `Base`、`KV + Debias + DynCal`、`Adaptive + DynCal` 三种模式，并展示温度 $T$、排列分歧度（TV）与 System 2 思考 token 数等元信息。*

---

## 架构与零基座微调决策引擎

[`decisionmaking/modes.py`](decisionmaking/modes.py) 已将三种推理模式正式接入 [`decisionmaking/server.py`](decisionmaking/server.py)，同时支持 PyTorch（`instruction`）与本地 MLX（`mlx`）后端。内置在线预设为 772 题 Colab T4 FP16 全量拟合参数（表 1 的 `0.034` / `0.042` ECE 为 5 折 OOF 结果），含 $M \in \{2,3,4,5,6,8,9,10\}$ 的 PriDe 位置先验（`M=7` 回退至双轮循环融合），也可通过 `DECISION_CALIBRATOR` 或 `data/calibrator-{mode}.json` 替换。

![Open JEV 零基座微调决策流水线架构](docs/images/openjev-architecture-zh.svg)

给定序列化上下文 $S$、问题 $Q$ 与 $M$ 个候选答案 $C = \{c_1, \dots, c_M\}$（评测支持 $2 \le M \le 10$；HTTP API 支持 $2 \le M \le 8$），引擎实现受控决策映射：

$$(S, Q, C) \mapsto p \in \Delta^{M-1}, \qquad \hat{c} = \arg\max_{i \in \{1,\dots,M\}} p_i$$

4B 底座权重全程冻结，仅依赖轻量级后处理标量（无标签位置先验与 7 参数 L-BFGS 校准头）：

1. **共享前缀 KV 复用（[`eval/prefix_kv.py`](eval/prefix_kv.py)）**：当同批请求数 $\ge 2$ 且最长公共前缀 $L = \min(L_{\mathrm{LCP}}, \min_k |x^{(k)}| - 1) \ge 16$ 时，仅预填充一次前缀 $x_{1:L}$ 到 `DynamicCache`，随后逐条执行后缀并在 `finally` 中通过 `cache.crop(-(cur_len - L))` 原地回滚，保证零跨题 KV 泄漏。
2. **无标签 PriDe + 双轮循环移位去偏（[`eval/debias.py`](eval/debias.py)）**：在剥离标签的样本上估计各候选数 $M$ 的位置先验 $P_{\mathrm{prior}}(j)$ 并减去 $\log P_{\mathrm{prior}}(j)$；推理时共享前缀运行原序 $C^{(0)}$ 与半周期移位序 $C^{(1)} = \mathrm{shift}(C^{(0)}, \max(1, \lfloor M/2 \rfloor))$，在对数空间几何平均融合并记录 `perm_tv_distance`。
3. **跨折特征感知动态温度校准（[`eval/calibrator.py`](eval/calibrator.py)）**：纯 Python L-BFGS 求解器（$\lambda = 0.2$）基于 6 维诊断特征预测样本级温度 $T(x) = \mathrm{clip}(\exp(w^\top \tilde{x} + b), 0.5, 25.0)$，最小化 $\mathrm{NLL} + 0.5 \cdot \mathrm{Brier}$；5 折 `GroupKFold` 折外评估（`n_groups = 451`）避免折内泄漏（同一 772 题上的特征与阈值选择仍非独立留出测试集）且 100% 保序。
4. **熵门控 System 1 → System 2 自适应思考（[`eval/adaptive_think.py`](eval/adaptive_think.py)）**：在参考温度 $T_0 = 4.0$ 下计算联合不确定性得分 $u = 1 - (1 - H_{T_0}(p)/\ln M)(1 - \mathrm{TV}_{\mathrm{perm}})$；当 $u \ge 0.35$ 或 $\mathrm{TV}_{\mathrm{perm}} \ge 0.08$ 时复用已加载权重生成 $\le 96$ token 短思考链并在 `Answer:` 处早停，随后单步读取 `A..J` logits。

---

## 如何接入应用

**资料 → 自定义问题与候选答案 → 归一化概率分布 → 应用决策分支。**

| 核心能力 | 应用方式 | 当前状态 |
|---|---|---|
| **自然语言问题与候选** | 请求时动态修改判断目标，无需注册固定意图或重训 | 已上线（`server.py`） |
| **同资料多问题** | 单次 API 请求同时询问多个属性 | 已上线（`server.py`） |
| **Choice 与 Binary 输出** | 在 2–8 个指定选项间返回稳定候选 ID 与分布 | 已上线（`server.py`） |
| **中英双语输入** | 支持同语言及跨语言工作流（`en→en`, `en→zh`, `zh→en`, `zh→zh`） | 已上线（`server.py`） |
| **本地 HTTP API 与导出** | 全程本地推理，无需将敏感资料发往外部托管 API | 已上线（`server.py`） |
| **共享前缀 KV 与 PriDe 去偏** | 复用上下文 KV 缓存并抑制候选顺序偏差 | 已接入网页端与 `/decide` API（`kv-debias+dyncal`） |
| **动态温度校准与门控** | 校准后置信度与选择性 System 2 核验 | 已接入网页端与 `/decide` API（`adaptive-think+dyncal`） |

| 典型业务场景 | 示例问题与候选 | 应用集成方式 |
|---|---|---|
| 客服工单分流 | “这条消息应由哪个队列处理？” → 账单 / 配送 / 账号访问 | 自动建议分配队列 |
| 邮件处理 | “发件人希望下一步做什么？” → 回复 / 安排会议 / 确认收到 | 整理收件箱与待办 |
| 社区审核分流 | “这条帖子最适合进入哪个审核队列？” → 普通 / 推广 / 攻击 | 辅助安排版主复核 |
| Agent 工具路由 | “哪个可用工具最适合此请求？” → 搜索 / 计算器 / 日历 | 为 Agent 控制器选择工具 |
| 材料合规核验 | “提交材料是否包含预算？” → 已包含 / 缺失 | 标记缺失项与复核 |
| 工作流分支选择 | “根据规则下一步是什么？” → 补充信息 / 继续审核 / 关闭 | 推进状态机分支 |

---

## 快速启动与 API

本地验证环境：Apple M3、16 GB 统一内存、Python 3.14。固定源权重（`Qwen/Qwen3-4B-Instruct-2507`，版本 `cdbee75f17c01a7cc42f958dc650907174af0554`）约 8 GB，MLX 8 位副本约 4 GB。

```bash
python3 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r requirements-mlx.lock.txt
.venv-mlx/bin/python scripts/fetch_instruction.py \
  --repo Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --out data/instruction-4b-assets.json
.venv-mlx/bin/python scripts/convert_instruction_mlx.py

DECISION_BACKEND=mlx \
DECISION_ASSETS=data/instruction-4b-mlx8-assets.json \
.venv-mlx/bin/python -m uvicorn decisionmaking.server:app \
  --host 127.0.0.1 --port 8766
```

打开 **http://127.0.0.1:8766/** 或调用 HTTP API（`/docs` 接口文档，`/status` 服务状态）；请求体中的 `mode` 可选 `base`（默认）、`kv-debias+dyncal` 或 `adaptive-think+dyncal`：

```bash
curl http://127.0.0.1:8766/decide \
  -H 'Content-Type: application/json' \
  -d '{
    "mode": "kv-debias+dyncal",
    "state": "包裹预计周四送达，请不要给收件人打电话。",
    "questions": [{
      "id": "arrival",
      "type": "choice",
      "question": "包裹预计什么时候送达？",
      "options": [
        {"id": "tue", "description": "周二"},
        {"id": "thu", "description": "周四"}
      ]
    }]
  }'
```

限制：每题 2–8 个候选，每题含聊天模板最多 4,096 tokens；网页端最多 16 题，API 最多 100 题。超长输入直接报错，不静默截断。（在 `kv-debias+dyncal` 与 `adaptive-think+dyncal` 模式下，`log_probs` 与向后兼容保留的 `raw_label_logits` 返回校准前的融合对数概率，而非单步原始词表 logit。）

### 本机实测性能（Apple M3，MLX 8 位）

![Open JEV 本机延迟图：请求中位耗时与不同轮次的首次请求](docs/images/performance-zh.png)

2026-09-17 冻结快照（[`release/benchmark-summary.json`](release/benchmark-summary.json)，[`PERFORMANCE.md`](PERFORMANCE.md)）：MLX 8 位在 8 个顺序 HTTP 请求上取得 `533 ms` 中位耗时（首次请求 `555 ms`，分配器峰值 `4.60 GB`）。在跨越 `91` 个独立资料族的 `364/364` 基准样本上（236 题开发集 = 59 族 × 4 视角，`89.8%` Acc；128 题 Belebele = 32 族 × 4 视角，`97.7%` Acc）与 FP16 首选完全一致（`same_top1_on_364_cases: true`），**但概率并非逐位等价（开发集最大单候选绝对偏差 `0.1854`，Belebele 为 `0.0633`）**。

### 复现命令

```bash
# 1. 本地运行三模式 API 与 eval 核心单测（共 52 项本地单测通过，无需 GPU；
#    另 36 项历史 decisionmaking/ 单测记录于 release/VALIDATION.json）
pytest -q tests/test_modes_api.py tests/test_prefix_kv.py tests/test_debias.py \
  tests/test_calibrator.py tests/test_adaptive_think.py tests/test_competitors.py tests/test_eval_harness.py

# 2. 生成独立自包含的 Colab T4 评测脚本包
python eval/colab_bundle.py bundle --mode step3 --out /tmp/openjev_step3.py
python eval/colab_bundle.py bundle --mode competitors --out /tmp/openjev_competitors.py
```

冻结评测产物：[`reports/step1-baseline-comparison.json`](reports/step1-baseline-comparison.json)、[`reports/step2-ablation-comparison.json`](reports/step2-ablation-comparison.json)、[`reports/step3-full-competitor-comparison.json`](reports/step3-full-competitor-comparison.json)、[`reports/step3-full-competitor-comparison.md`](reports/step3-full-competitor-comparison.md)。

---

## 局限性与工程边界

1. **4,096 token 上限（`772` vs `778` 分母差异）：** Open JEV 严格执行 `MAX_INPUT_TOKENS = 4096` 并跳过 `6` 条超长 `s1mb/contract_nli` 样本（`n=772`），而编码器/重排器基线通过截断或分块覆盖全部 `778` 题。
2. **评测协议边界：** 动态校准器在 772 题上通过 5 折 `GroupKFold` OOF（`n_groups = 451`）拟合，自适应思考门控阈值（`0.35 / 0.08`）为在同一套题上选定的固定常数，尚无独立留出测试集或分组自助法置信区间；未评测闭源商业 API 或 TypeSafe Jev，**不宣称竞品优劣**。
3. **自适应思考的延迟与翻转率权衡（`11.1% → 18.2%`）：** System 2 在单一排列顺序上执行贪心核验链，使单题 `p50` 升至 `538 ms`；后续可通过对两轮循环排列的 System 2 logits 取对数融合消除此方差。
4. **在线预设与 FP16→MLX 边界：** `decisionmaking/modes.py` 内置在 Colab T4 FP16 772 题上全量拟合的 6 维动态校准权重与 PriDe 位置先验（覆盖 $M \in \{2,3,4,5,6,8,9,10\}$，`M=7` 回退至双轮循环融合；表 1 的 `0.034 / 0.042` ECE 为 5 折 OOF 结果）。MLX 8 位下的实际校准误差与选择性准确率尚未单独验证，生产部署建议基于目标后端数据通过 `DECISION_CALIBRATOR` 重新拟合。
5. **Apple M3 本机多模式延迟：** 上述 Apple M3 MLX 8 位实测仅覆盖 `base` 模式延迟（`533 ms`）与 top-1 一致率；`kv-debias+dyncal` 与 `adaptive-think+dyncal` 在本机 MLX 8 位下的耗时与校准质量尚未实测（MLX 自适应解码已接入增量 KV 缓存）。

---

## 许可与参考文献

- **项目代码：** [Apache-2.0](LICENSE)。不授予 TypeSafe/Jev 品牌使用权。
- **基础模型：** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)（`cdbee75f17c01a7cc42f958dc650907174af0554`），Apache-2.0。
- **数据集与相关工作：** [Belebele](https://huggingface.co/datasets/facebook/belebele)（CC-BY-SA-4.0）、[DecideBench](https://huggingface.co/datasets/choyiny/decidebench)（CC-BY-4.0，归属 DecideBench 作者）、[S1MB](https://huggingface.co/datasets/hotchpotch/S1MB-english-v1)（`other`，详见上游数据卡）、[TypeSafe Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)、PriDe（Zheng et al., ICLR 2024）、[CAPPr](https://github.com/kddubey/cappr)、[LMQL](https://github.com/eth-sri/lmql)、[GLiClass](https://github.com/Knowledgator/GLiClass)、[GLiNER2](https://github.com/fastino-ai/GLiNER2)、[Laya](https://huggingface.co/convaiinnovations/laya-typed-decisions)、[BGE-Reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)、[Kev](https://huggingface.co/jaredpalmer/kev-4b)。
