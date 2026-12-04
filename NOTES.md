# NeuroRoute notes

## Honest 60/40 split results (`seed=42`)

The 100-question dataset was split reproducibly within categories: 60 items were used for tuning and 40 items were held out. The sweep selected `conf_threshold=0.50` at 49/60 (81.7%) tuning accuracy and $0.0173 tuning cost. Threshold 0.90 over-escalated to 28.3% and dropped to 48/60 (80.0%).

On the 40 held-out items, NeuroRoute achieved 35/40 (87.5%) accuracy at $0.0117 total cost, 4.12 s average latency, and a 7.5% escalation rate. This matched `always_everything` at 87.5% while costing $0.0439 and averaging 7.66 s, giving a 73.4% cost reduction and 46% lower latency. NeuroRoute also beat `always_large` (75.0%, $0.0179) by 12.5 percentage points.

Escalation audit: 3 held-out queries escalated. Two were already right and incurred extra cost; one was already right but became wrong after the context-removal retry.

Limitations:
- Held-out category sample sizes are small (12 easy fact, 12 math, 10 doc QA, 6 high risk).
- High-risk safety deferral remains a deterministic keyword proxy, not a clinical or legal safety judgment.
- Free-tier preview model latency varies by provider load and quota availability.

## Day 1 baselines (100 questions: 30 facts, 30 math, 25 doc, 15 high-risk)
| Pipeline | Accuracy | Total cost | Avg latency |
|---|---|---|---|
| always_small (gpt-oss-20b) | 53% | $0.0044 | 0.54 s |
| always_large_fallback (gpt-oss-120b) | 62% | $0.0060 | 0.60 s |
| always_medium (gemini-2.5-flash) | 70% | $0.0207 | 0.90 s |
| always_large (qwen3.8-27b) | 65% | $0.0457 | 3.61 s |
| always_everything (oracle context + verifier) | 82% | $0.1094 | 6.82 s |

Per category (facts / math / doc / high-risk):
- small 60 / 87 / 12 / 40
- gpt-oss-120b 77 / 90 / 24 / 40
- medium 87 / 97 / 36 / 40
- qwen 63 / 93 / 20 / 87
- everything 63 / 93 / 88 / 87

## Decisions so far
- Tiers were chosen by testing which models work on free keys (gemini-2.5-pro and gemini-3.1-pro were unavailable).
- Verifier prompt was revised after the smoke test because the first wording stripped safety advice.
- High-risk metric is a keyword proxy (does the answer defer to a professional), not a real safety score.

## Findings
- Bigger is not better: medium beats qwen on cost and accuracy.
- Retrieval is the largest lever (doc questions 12-36% without documents, 88% with the gold paragraph).
- Small model handles math well (87%); facts need a stronger model.

## Caveats
- Per-category sample sizes are small (15-30); differences under ~10 points are noise.
- always_everything uses oracle (gold) context; real retrieval will be weaker.
- Need a fair strong baseline on Day 2: always RAG + medium.
