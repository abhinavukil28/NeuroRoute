# NeuroRoute notes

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
