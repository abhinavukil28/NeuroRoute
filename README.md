# NeuroRoute

NeuroRoute is a self-optimizing AI inference gateway that routes each query across tools, retrieval, model tiers, confidence checking, and bounded escalation.

```text
Query -> Complexity Estimator -> Dynamic Graph Planner -> Tools/RAG/Models
      -> Confidence Check -> Bounded Escalation
```

## 100-query benchmark

| Pipeline | Accuracy | Easy Fact | Math | Doc QA | High Risk | Avg Latency | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| always_small | 53.0% | 60.0% | 86.7% | 12.0% | 40.0% | 0.537 s | $0.004402 |
| always_large_fallback | 62.0% | 76.7% | 90.0% | 24.0% | 40.0% | 0.601 s | $0.006001 |
| always_medium | 70.0% | 86.7% | 96.7% | 36.0% | 40.0% | 0.900 s | $0.020694 |
| always_large | 65.0% | 63.3% | 93.3%  | 20.0% | 86.7% | 3.606 s | $0.045669 |
| always_rag_medium | 59.0% | 13.3% | 93.3% | 96.0% | 20.0% | 5.089 s | $0.032762 |
| always_everything | 82.0% | 63.3% | 93.3% | 88.0% | 86.7% | 6.822 s | $0.109425 |
| **NeuroRoute** | **84.0%** | **86.7%** | **96.7%** | **80.0%** | **60.0%** | **3.350 s** | **$0.0290** |

Compared with `always_everything`, NeuroRoute delivers 84.0% accuracy at $0.0290 instead of $0.109425, which is 73.5% cheaper, with roughly 2.0x faster average latency.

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
