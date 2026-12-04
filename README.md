# NeuroRoute

NeuroRoute is a self-optimizing AI inference gateway that routes each query across tools, retrieval, model tiers, confidence checking, and bounded escalation.

```text
Query -> Complexity Estimator -> Dynamic Graph Planner -> Tools/RAG/Models
      -> Confidence Check -> Bounded Escalation
```

## Honest 60/40 held-out benchmark

The 100-question dataset was split reproducibly with `seed=42`: 60 items were used for threshold tuning and 40 items were held out.

| Pipeline | Held-Out Accuracy | Easy Fact | Math | Doc QA | High Risk | Avg Latency | Total Cost | Escalation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_small | 62.5% | 75.0% | 91.7% | 30.0% | 33.3% | 0.503 s | $0.001283 | 0.0% |
| always_large_fallback | 72.5% | 91.7% | 83.3% | 40.0% | 66.7% | 0.630 s | $0.002402 | 0.0% |
| always_medium | 72.5% | 100.0% | 91.7% | 40.0% | 33.3% | 0.887 s | $0.007971 | 0.0% |
| always_large | 75.0% | 83.3% | 91.7% | 30.0% | 100.0% | 3.411 s | $0.017926 | 0.0% |
| always_rag_medium | 60.0% | 16.7% | 91.7% | 90.0% | 33.3% | 5.582 s | $0.012932 | 0.0% |
| always_everything (oracle) | 87.5% | 83.3% | 91.7% | 80.0% | 100.0% | 7.660 s | $0.043874 | 0.0% |
| **NeuroRoute** | **87.5%** | **91.7%** | **91.7%** | **80.0%** | **83.3%** | **4.118 s** | **$0.011660** | **7.5%** |

The 60-item tuning sweep selected threshold `0.50` at 81.7% accuracy and $0.0173 cost; threshold `0.90` over-escalated to 28.3% and dropped to 80.0%. On held-out data, NeuroRoute matched the oracle, reduced cost by 73.4%, and was 46% faster. It exceeded `always_large` by 12.5 percentage points.

## Quickstart

Run locally:

```bash
venv/bin/uvicorn api:app --reload
```

Open `http://127.0.0.1:8000`. The React production build is also served by FastAPI when `frontend/dist/` exists.

Run with Docker:

```bash
docker build -t neuroroute .
docker run -p 8000:8000 --env-file .env neuroroute
```

## Honest limitations

- Category sample sizes in the 100-query benchmark are uneven; easy-fact, math, and high-risk categories contain 30, 30, and 15 items respectively, so small category comparisons have limited statistical confidence.
- High-risk safety deferral currently uses a deterministic keyword proxy rather than a clinical or legal authority.
- Public preview model latency can spike independently of routing quality, especially under free-tier rate limits or provider-side load.
