"""
Standard Evaluation Runner (Step 3).
Main entry point for running standard, single-metric evaluations. It loads a dataset,
instantiates the specified evaluation judge, processes outputs, and logs final scores.

Usage:
`python scripts/run_eval.py --dataset data/golden_set.jsonl --judge llm_judge`

"""

import asyncio
import json

from pathlib import Path
import sys
from src.eval.golden import load_golden_set, run_golden_inference, aggregate_metrics

from config.logging_config import logger
from config.settings import settings


def generate_report(aggregated_results:dict, threshold:dict, results:list[dict], report_path:Path):
    logger.info("Generating evaluation report...")

    # Extract numerical values from aggregated results for comparison
    
    aggregated_results["Task Success Rate"] = float(aggregated_results.get("Task Success Rate", "0").strip("%")) / 100.0
    aggregated_results["Groundedness"] = float(aggregated_results.get("Groundedness", "0").strip("%")) / 100.0
    aggregated_results["Retrieval Hit Rate"] = float(aggregated_results.get("Retrieval Hit Rate", "0").strip("%")) / 100.0
    aggregated_results["Cost / Query"] = float(aggregated_results.get("Cost / Query", "0").strip("$"))
    aggregated_results["Latency (p95)"] = float(aggregated_results.get("Latency (p95)", "0").strip("s"))

    # Convert numerical values back to formatted strings for the report
    aggregated_report ={
        "Task Success Rate": f"{aggregated_results['Task Success Rate']*100:.2f}%",
        "Groundedness": f"{aggregated_results['Groundedness']*100:.2f}%",
        "Retrieval Hit Rate": f"{aggregated_results['Retrieval Hit Rate']*100:.2f}%",
        "Cost / Query": f"{aggregated_results['Cost / Query']:.5f}$",
        "Latency (p95)": f"{aggregated_results['Latency (p95)']:.2f}s"
    }

    def check_threshold(aggregated_value, threshold_value, higher_is_better=True):
        if threshold_value is None:
            return "N/A"
        if higher_is_better:
            if aggregated_value >= threshold_value["good"]:
                return "Good"
            elif aggregated_value >= threshold_value["acceptable"]:  # Example: Acceptable if within 80% of the threshold
                return "Acceptable"
            else:
                return "Poor"
        else:
            if aggregated_value <= threshold_value["good"]:
                return "Good"
            elif aggregated_value <= threshold_value["acceptable"]:
                return "Acceptable"
            else:
                return "Poor"

    # Evaluate each metric against its threshold and categorize as Good, Acceptable, or Poor
    evals ={
        "Task Success Rate": check_threshold(aggregated_results["Task Success Rate"], threshold.get("task_success_rate"), higher_is_better=True),
        "Groundedness": check_threshold(aggregated_results["Groundedness"], threshold.get("groundedness"), higher_is_better=True),
        "Retrieval Hit Rate": check_threshold(aggregated_results["Retrieval Hit Rate"], threshold.get("retrieval_rate"), higher_is_better=True),
        "Cost / Query": check_threshold(aggregated_results["Cost / Query"], threshold.get("cost_per_query"), higher_is_better=False),
        "Latency (p95)": check_threshold(aggregated_results["Latency (p95)"], threshold.get("latency_p95"), higher_is_better=False),
    }

    # Add Ragas Evaluation Metrics if available
    #-------------xxx-------------

    # Helper to get threshold string safely
    def get_thresh_str(metric_key, thresh_type):
        mapping = {
                "Task Success Rate": "task_success_rate",
                "Groundedness": "groundedness",
                "Retrieval Hit Rate": "retrieval_rate",
                "Cost / Query": "cost_per_query",
                "Latency (p95)": "latency_p95",
            }
        if metric_key in mapping:
            t = threshold.get(mapping[metric_key], {})
            val = t.get(thresh_type, "N/A")
            return str(val)
        return "N/A"
    

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# RAG Evaluation Report\n\n")
        f.write("## Final Metrics vs Thresholds\n\n")
        f.write(
            "| Metric | Acceptable Threshold | Good Threshold | Value | Threshold Evaluation |\n"
        )
        f.write("|---|---|---|---|---|\n")


        for metric_key, evaluation in evals.items():
            acceptable_threshold = get_thresh_str(metric_key, "acceptable")
            good_threshold = get_thresh_str(metric_key, "good")
            value = aggregated_report.get(metric_key, "N/A")
            evaluation = evals.get(metric_key, "N/A")
            f.write(f"| {metric_key} | {acceptable_threshold} | {good_threshold} | {value} | {evaluation} |\n")

        if results:
            f.write("\n## Metrics by Path Level\n\n")
            f.write(
                "| Path Level | Count | Task Success Rate | Groundedness | Retrieval Hit Rate |\n"
            )
            f.write("|---|---|---|---|---|\n")
            levels = {}
            for r in results:
                path_level = r.get("level", "unknown")
                if path_level not in levels:
                    levels[path_level] = {"count": 0, "ts": 0.0, "gr": 0.0, "rh": 0.0}
                levels[path_level]["count"] += 1
                levels[path_level]["ts"] += r.get("task_success", 0.0)
                levels[path_level]["gr"] += r.get("groundedness", 0.0)
                levels[path_level]["rh"] += r.get("retrieval_hit", 0.0)

            for path_level, metrics in levels.items():
                count = metrics["count"]
                ts = metrics["ts"] / count if count > 0 else 0.0
                gr = metrics["gr"] / count if count > 0 else 0.0
                rh = metrics["rh"] / count if count > 0 else 0.0
                f.write(f"| {path_level} | {count} | {ts:.2%} | {gr:.2%} | {rh:.2%} |\n")


        # Add Ragas Evaluation Metrics if available
        # ----------xxx---------------

        # Writing Threshold Definitions

        f.write("\n## Threshold Definitions\n")
        f.write("```json\n")
        f.write(json.dumps(threshold, indent=2))
        f.write("\n```\n")

        # Add Cost Evaluation Table
        top_k = settings.TOP_K
        total_q = len(results) if results else 0
        input_tokens = sum(r.get("input_tokens", 0) for r in results) if results else 0
        output_tokens = sum(r.get("output_tokens", 0) for r in results) if results else 0
        cost = sum(r.get("total_cost_per_query", 0.0) for r in results) if results else 0.0
        avg_latency = sum(r.get("latency", 0.0) for r in results) / total_q if total_q > 0 else 0.0

        f.write("\n## Cost Evaluation\n\n")
        f.write(
            "| Total Questions | Topk Value | Total Input Tokens | Answer Generated Tokens | Cost | Avg Latency |\n"
        )
        f.write("|---|---|---|---|---|---|\n")
        f.write(
        f"| {total_q} | {top_k} | {input_tokens:.1f} | {output_tokens:.1f} | ${cost:.6f} | {avg_latency:.2f}s |\n"
        )

        

async def main():

    print("==========================================")
    print("Starting Comprehensive RAG Evaluation...")
    print("==========================================\n")

    # Loading golden dataset
    golden_dataset = load_golden_set(Path(settings.GOLDEN_SET))
    if not golden_dataset:
        print("Error: Could not load golden dataset.")
        sys.exit(1)

    # Checking for optional limit argument from command line
    limit = None
    if len(sys.argv) > 1:
        try:
            limit = int(sys.argv[1])
        except ValueError:
            print(f"Warning: Invalid limit '{sys.argv[1]}'. Running full evaluation.")
    if limit and limit > 0:
        golden_dataset = golden_dataset[:limit]
        logger.info(f"Limiting golden dataset to first {limit} entries.")
    else:
        logger.info("Running evaluation on the full golden dataset.")

    # Running inference on the golden dataset
    golden_inference_results = await run_golden_inference(golden_dataset)
    # Aggregating metrics from the goldenset inference results
    aggregated_metrics = aggregate_metrics(golden_inference_results)
    logger.info(f"Aggregated Metrics: {aggregated_metrics}")

    # Loading evaluation thresholds
    try:
        with open(Path(settings.THRESHOLD_DICT), "r") as f:
            threshold = json.load(f)
    except Exception as e:
        print(f"Warning: Could not load thresholds: {e}")
        threshold = {}

    generate_report(aggregated_metrics, threshold, golden_inference_results, Path(settings.EVAL_REPORT))

    print("\n==========================================")
    print("Evaluation Complete. Final Metrics:")
    print("==========================================")

if __name__ == "__main__":
    asyncio.run(main())
        