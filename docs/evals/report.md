# RAG Evaluation Report

## Final Metrics vs Thresholds

| Metric | Acceptable Threshold | Good Threshold | Value | Threshold Evaluation |
|---|---|---|---|---|
| Task Success Rate | 0.6 | 0.8 | 97.10% | Good |
| Groundedness | 0.8 | 0.95 | 100.00% | Good |
| Retrieval Hit Rate | 0.7 | 0.9 | 98.00% | Good |
| Cost / Query | 0.01 | 0.005 | 0.00012$ | Good |
| Latency (p95) | 3.0 | 1.5 | 5.63s | Poor |

## Metrics by Path Level

| Path Level | Count | Task Success Rate | Groundedness | Retrieval Hit Rate |
|---|---|---|---|---|
| happy_path | 35 | 99.14% | 100.00% | 100.00% |
| hard_path | 10 | 89.00% | 100.00% | 90.00% |
| edge_path | 5 | 99.00% | 100.00% | 100.00% |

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
| 50 | 5 | 34196.0 | 1105.0 | $0.005810 | 4.92s |
