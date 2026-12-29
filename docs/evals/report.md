# RAG Evaluation Report

## Final Metrics vs Thresholds

| Metric | Acceptable Threshold | Good Threshold | Value | Threshold Evaluation |
|---|---|---|---|---|
| Task Success Rate | 0.6 | 0.8 | 20.00% | Poor |
| Groundedness | 0.8 | 0.95 | 90.00% | Acceptable |
| Retrieval Hit Rate | 0.7 | 0.9 | 30.00% | Poor |
| Cost / Query | 0.01 | 0.005 | 0.00014$ | Good |
| Latency (p95) | 3.0 | 1.5 | 15.55s | Poor |

## Metrics by Path Level

| Path Level | Count | Task Success Rate | Groundedness | Retrieval Hit Rate |
|---|---|---|---|---|
| hard_path | 1 | 20.00% | 90.00% | 30.00% |

## Threshold Definitions
```json
{
  "task_success_rate": {
    "acceptable": 0.6,
    "good": 0.8
  },
  "groundedness": {
    "acceptable": 0.8,
    "good": 0.95
  },
  "retrieval_rate": {
    "acceptable": 0.7,
    "good": 0.9
  },
  "cost_per_query": {
    "acceptable": 0.01,
    "good": 0.005
  },
  "latency_p95": {
    "acceptable": 3.0,
    "good": 1.5
  }
}
```

## Cost Evaluation

| Total Questions | Topk Value | Total Input Tokens | Answer Generated Tokens | Cost | Avg Latency |
|---|---|---|---|---|---|
| 1 | 5 | 714.0 | 59.0 | $0.000143 | 15.55s |
