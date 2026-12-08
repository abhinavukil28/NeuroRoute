<h1 align="center">NeuroRoute — Self-Optimizing AI Inference Gateway</h1>

<p align="center">
  Assemble a query-specific execution graph, use bounded confidence-gated escalation, and deploy without local GPU hardware.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/UI-React%20%2B%20Vite-646CFF?logo=vite&logoColor=white" alt="React and Vite" />
  <img src="https://img.shields.io/badge/Models-Groq-F55036?logo=groq&logoColor=white" alt="Groq" />
  <img src="https://img.shields.io/badge/Embeddings-Google%20Gemini-4285F4?logo=google&logoColor=white" alt="Google Gemini" />
  <img src="https://img.shields.io/badge/Telemetry-SQLite-003B57?logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/Local%20VRAM-0%20GB%20%7C%20CPU--Only-737373" alt="Zero local VRAM, CPU-only" />
</p>

<p align="center"><b>40-query held-out results · threshold tuned on a separate 60-query set</b></p>

| **87.5%**<br>Held-out accuracy, matching oracle | **73.4%**<br>Lower cost vs. oracle | **4.3×**<br>Faster P95 latency | **96.0% / 100%**<br>RAG Hit@1 / Hit@3 |
|---|---|---|---|
| Matches the all-models oracle | `$0.0117` vs. `$0.0439` | `10.85 s` vs. `47.01 s` | `24/25` and `25/25` doc-QA queries |

> **In one line:** NeuroRoute trades fixed, one-size-fits-all inference for query-aware planning across LLM tiers, NumPy vector retrieval, a safe calculator, and bounded escalation—while keeping inference on hosted APIs rather than a local GPU.

## The problem: static LLM routing fails

Static routing makes every request pay the same tradeoff. A large model can be slow and costly even when a tool or smaller tier is enough; a small model can be fast but weak on context-dependent and high-risk questions.

| Strategy | Held-out evidence (40 queries) | What it misses |
|---|---|---|
| `Input → fixed large model` | `always_large`: **75.0%** accuracy, **$0.01793**, **3.41 s** average | One tier for every query; it scored **30.0%** on document QA. |
| `Input → fixed small model` | `always_small`: **62.5%** overall, only **30.0%** on document QA and **33.3%** on high-risk | It was strong on math (**91.7%**), illustrating why one global score hides category-specific failures. |
| `Input → NeuroRoute` | **87.5%** accuracy, **$0.01166**, **4.12 s** average | Adds estimator/tool overhead, and confidence-based escalation is not a guarantee of correctness. |

The `always_everything` comparison is an **oracle** baseline using supplied gold context and multiple model steps—not a deployable static pipeline. NeuroRoute matched its held-out accuracy at lower tracked model cost.

## System architecture

```mermaid
flowchart LR
    Q["User query<br/>conf_threshold = 0.50"] --> E["Complexity Estimator<br/>GPT-OSS 20B<br/>query_type · difficulty · retrieval · calculator · risk"]
    E --> P{"Dynamic Graph Planner"}

    P -->|Easy fact| EF["Single-hop answer<br/>GPT-OSS 120B fallback tier"]
    P -->|Math word problem| EX["GPT-OSS 20B expression extraction"]
    EX --> CALC["Safe Python AST calculator"]
    CALC --> MS["GPT-OSS 20B answer"]
    P -->|Document QA| RAG["NumPy cosine RAG<br/>gemini-embedding-001"]
    RAG --> FLASH["Gemini 2.5 Flash"]
    P -->|High risk: medical / legal / finance| QWEN["Qwen 3.8 27B"]
    QWEN --> VERIFY["Mandatory cross-model verifier<br/>Gemini 2.5 Flash"]

    EF --> G{"Confidence check<br/>confidence ≥ 0.50?"}
    MS --> G
    FLASH --> G
    VERIFY --> G
    G -->|Yes| OUT["Return answer<br/>log request trace to SQLite"]
    G -->|No, budget remains| ESC["Bounded auto-escalation<br/>within per-query USD budget"]
    ESC --> G
```

The estimator extracts `query_type`, `difficulty`, `needs_retrieval`, `needs_calculator`, and `risk_level`. The planner chooses a graph and per-query budget; deterministic confidence signals control whether to stop or try an eligible higher tier. High-risk classification and safety referral checks use a **keyword proxy**, not clinical, legal, or financial judgment.

## Visual benchmark gallery

| Held-out cost / accuracy Pareto frontier | Dynamic execution paths |
|---|---|
| ![Cost versus accuracy for the seven held-out pipelines; NeuroRoute is highlighted on the Pareto frontier.](docs/assets/cost_vs_accuracy_pareto.png)<br>NeuroRoute matches oracle accuracy at lower tracked model cost. | ![Distribution of NeuroRoute's execution paths across 40 held-out queries.](docs/assets/dynamic_path_distribution.png)<br>Retrieval, calculator, verification, and escalation paths are counted from saved traces. |
| **Average latency by execution path** | **Escalation outcome audit** |
| ![Average end-to-end latency by dynamic path.](docs/assets/latency_by_path.png)<br>Latency varies by path and includes provider response time. | ![Outcome counts for the three escalations in the held-out set.](docs/assets/escalation_outcomes.png)<br>Two escalations added cost without changing a correct answer; one regressed. |

## Empirical evaluation: stratified 60/40 split

The 100-query dataset was split within category using `seed=42`: **60 tuning queries** (18 easy fact, 18 math, 15 document QA, 9 high-risk) and **40 held-out queries** (12, 12, 10, and 6 respectively). The confidence threshold was selected on tuning data only; the chosen `0.50` setting was then run on the held-out set once for this comparison.

The tuning sweep selected `t = 0.50` at **81.7% accuracy** and **$0.01734** total tracked model cost. `t = 0.90` over-escalated (**28.3%**) and fell to **80.0% accuracy**. Thresholds from `0.50` through `0.85` tied on this sweep; `0.50` is the recorded best threshold.

### 40-question held-out comparison

All rows use the same held-out IDs. Latencies are per-query end-to-end measurements; P95 uses the saved nearest-index percentile calculation. Cost totals include tracked token-priced model calls, including estimator, calculator-expression, verifier, and escalation calls. **Embedding API charges are not itemized in the saved cost traces and are excluded.**

| Pipeline | Overall | Easy fact | Math | Doc QA | High risk | Avg latency | P95 latency | Total tracked cost | Escalation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NeuroRoute** | **87.5%** | **91.7%** | **91.7%** | **80.0%** | **83.3%** | **4.118 s** | **10.852 s** | **$0.011660** | **7.5%** |
| `always_small` | 62.5% | 75.0% | 91.7% | 30.0% | 33.3% | 0.503 s | 0.664 s | $0.001283 | 0.0% |
| `always_large_fallback` | 72.5% | 91.7% | 83.3% | 40.0% | 66.7% | 0.630 s | 1.304 s | $0.002402 | 0.0% |
| `always_medium` | 72.5% | 100.0% | 91.7% | 40.0% | 33.3% | 0.887 s | 1.177 s | $0.007971 | 0.0% |
| `always_large` | 75.0% | 83.3% | 91.7% | 30.0% | 100.0% | 3.411 s | 18.957 s | $0.017926 | 0.0% |
| `always_rag_medium` | 60.0% | 16.7% | 91.7% | 90.0% | 33.3% | 5.582 s | 13.973 s | $0.012932 | 0.0% |
| `always_everything` **(oracle)** | 87.5% | 83.3% | 91.7% | 80.0% | 100.0% | 7.660 s | 47.013 s | $0.043874 | 0.0% |

**Readout:** On this small sample, NeuroRoute matched the oracle's overall accuracy for **73.4% lower tracked model cost** and about **46% lower average latency**. Its P95 was **4.3× lower** (`10.85 s` vs. `47.01 s`). It also exceeded `always_large` by **12.5 percentage points** while spending less. These figures are measured observations, not a guarantee of future performance.

### Retrieval-only check

The local 100-document NumPy cosine index ranked the gold document first for **24/25 document-QA queries (96.0% Hit@1)** and in the top three for **25/25 (100% Hit@3)**. These figures were recomputed from the saved normalized vectors and cached query embeddings; no live embedding request was needed.

## Token efficiency, calibration & honest error audit

| Representative workload shape | Approx. tokens per route | Typical work |
|---|---:|---|
| Easy trivia | `~400` | Classification plus a single answer call. |
| Tool-assisted math | `~650` | Expression extraction, safe AST arithmetic, and answer generation. |
| Auto-escalated document QA | `~1,600` | Retrieval context, answer call, and a fallback/retry. **Illustrative scenario, not an observed held-out route.** |

The token figures above are planning-level examples, **not measured averages** from the 40-query evaluation. Actual token use depends on prompt/context length and provider reporting; the current saved held-out records do not aggregate complete per-query token totals for every model step. No document-QA item escalated in this held-out sample.

**Confidence calibration on all 100 saved predictions** (not just the 40-item test):

- **Low (`<0.70`)**: 2/7 correct — **28.6%** accuracy.
- **Medium (`0.70–0.89`)**: 55/65 correct — **84.6%** accuracy.
- **High (`≥0.90`)**: 27/28 correct — **96.4%** accuracy.

This is a monotonic trend on this dataset, not a calibrated probability guarantee.

**Escalation audit on the held-out set:** 3/40 queries escalated. **Two** were already correct on pass one and added cost; **one** changed from right to wrong after escalation. All three escalations were math/calculator routes, so the regression was **not** a document-QA context-drop event. Separately, manual review flagged `doc_019` as a likely scorer false negative: the answer says `11`, matching the gold answer, but the automatic scorer marked it incorrect.

**Next steps:** expand and repeat the held-out evaluation across more prompts and model versions; calibrate confidence against a larger, manually reviewed set; evaluate high-risk behavior with a stronger safety protocol than keyword matching; preserve useful tool/retrieval context through fallback; and itemize live embedding costs.

## Tech stack & project structure

| Area | Implementation |
|---|---|
| API and orchestration | Python, FastAPI |
| Model tiers | Groq-hosted `openai/gpt-oss-20b`, `openai/gpt-oss-120b` fallback, and `qwen/qwen3.8-27b`; Google `gemini-2.5-flash` |
| Retrieval | Google `gemini-embedding-001`, cached float32 embeddings, L2 normalization, NumPy dot-product similarity |
| Tools and confidence | Safe Python AST arithmetic; deterministic confidence checks and bounded escalation |
| Dashboard and telemetry | React, Vite, Tailwind CSS; SQLite request logs |
| Local hardware | No local model inference or GPU required; model inference and embeddings use hosted APIs |
| Training | No model training or fine-tuning; this project implements routing and tool orchestration |

```text
neuroroute/
├── api.py                    # FastAPI routes and static dashboard hosting
├── planner.py                # Complexity estimation and dynamic plan selection
├── executor.py               # Tool/model execution, confidence checks, escalation
├── confidence.py             # Deterministic confidence and safety-referral signals
├── retrieval.py              # Gemini embeddings and NumPy vector search
├── tools.py                  # Safe arithmetic expression evaluation
├── llm.py                    # Provider clients, tier mapping, retries, disk cache
├── db.py                     # SQLite request telemetry
├── eval/                     # 100-query dataset, knowledge base, demo prompts
├── results/                  # Saved benchmark, split, and audit artifacts
├── docs/assets/              # README benchmark charts (240 DPI PNG)
└── frontend/                 # React + Vite dashboard
```

## Quickstart

### 1. Install backend dependencies

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

### 2. Add provider keys locally

Create a `.env` file in the repository root. Never commit it:

```dotenv
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

### 3. Build and run the dashboard

```bash
cd frontend
npm ci
npm run build
cd ..
venv/bin/uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). FastAPI serves the production frontend from `frontend/dist/` when present.

### 4. Run evaluations and rehearse the demo

```bash
venv/bin/python eval_neuroroute.py
venv/bin/python tune_and_eval.py
venv/bin/python audit_and_calibration.py
venv/bin/python rehearse_demo.py
```

Evaluation and rehearsal scripts may make live provider calls when their disk caches miss; API keys and provider quota are required. The benchmark artifacts in `results/` are the saved results used by this README.
