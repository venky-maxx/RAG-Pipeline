"""
Golden Set Evaluation Logic.
This script provides utilities for loading, parsing, and running evaluations against
a 'Golden Set' - a curated dataset of inputs and known-good outputs.
It includes functions to iterate over test cases, invoke the generation pipeline.
"""

import json
import os
import re
from time import time

from config.settings import settings
from pathlib import Path
from config.logging_config import logger
import asyncio


def load_golden_set(filepath: Path):
    logger.info(f"Loading golden set intiated from {filepath}")
    try:
        assert filepath.exists(), f"File not found: {filepath}"
    except AssertionError as e:
        logger.error(e)
        raise
    try:
        golden_dataset = []
        with open(filepath, 'r', encoding="utf-8") as f:
            for line in f:
                if line:
                    line = line.strip().rstrip(",")
                    golden_dataset.append(json.loads(line))
        return golden_dataset
    except Exception as e:
        logger.error(f"Failed to load golden set: {e}")
        raise 

""" Golden set inference logic.
This section would typically include functions to run the generation pipeline
against the golden set and collect the results for evaluation.
"""
async def run_golden_inference(golden_dataset: list[dict]):

    report_file = Path(settings.GOLDEN_SET_EVAL_RESULTS)
    if os.path.exists(report_file):
        os.remove(report_file)
    
    try:
        results_list = []
        for i, item in enumerate(golden_dataset):
            query = item.get("question")
            ideal_answer = item.get("ideal_answer")

            start_time = time()

            from rag.generator import LLMGenerator
            generator = LLMGenerator()        
    
            logger.info("Dense Retriever initialized for golden set inference")
            from rag.retriever import DenseRetriever
            retrieved_context,query_embedding_tokens = await DenseRetriever().retrieve(query, top_k=settings.TOP_K) 

            response = await generator.generate_answer(query, retrieved_context)
            logger.info(f"Generated answer: {response.choices[0].message.content}")

            end_time = time()
            logger.info(f"Golden set inference completed in {end_time - start_time} seconds")

            generated_answer = response.choices[0].message.content
            Input_tokens = response.usage.prompt_tokens
            Output_tokens = response.usage.completion_tokens
            Total_tokens = response.usage.total_tokens

            embedding_cost = query_embedding_tokens * (settings.EMBEDDING_COST_PER_1M_TOKENS / 1_000_000.0)
            llm_cost = (Input_tokens * (settings.LLM_INPUT_COST_PER_1M_TOKENS / 1_000_000.0)) + (Output_tokens * (settings.LLM_OUTPUT_COST_PER_1M_TOKENS / 1_000_000.0))
            cost_per_query = embedding_cost + llm_cost

            from src.eval.judge import LLMJudge
            judge = LLMJudge()
            response = await judge.evaluate(
                query=query,
                context=retrieved_context,
                ideal_answer=ideal_answer,
                generated_answer=generated_answer
            )

            default_scores = {
                "task_success": 0.0,
                "groundedness": 0.0,
                "retrieval_hit": 0.0,
            }
            raw_eval = response.choices[0].message.content

            try:
                cleaned = re.search(r"\{.*\}", raw_eval.replace("\n", " "))
                if cleaned:
                    parsed = json.loads(cleaned.group(0))
                    for k in default_scores:
                        if k in parsed:
                            default_scores[k] = float(parsed[k])
            except Exception as e:
                logger.error(f"Error cleaning raw evaluation: {e}")       
            

            logger.info(f"Parsed evaluation metrics: task_success={default_scores['task_success']}, groundedness={default_scores['groundedness']}, retrieval_hit={default_scores['retrieval_hit']}")

            metrics = {
                "id": item.get("id"),
                "task_success": default_scores["task_success"],
                "groundedness": default_scores["groundedness"],
                "retrieval_hit": default_scores["retrieval_hit"],
                "level": item.get("level"),                
                "latency": end_time - start_time, 
                "ideal_answer": ideal_answer,
                "generated_answer": generated_answer,
                "question": query,           
                "retrieved_context": retrieved_context,
                "input_tokens": Input_tokens,
                "output_tokens": Output_tokens,
                "total_tokens": Total_tokens,
                "embedding_cost": embedding_cost,
                "llm_cost": llm_cost,
                "total_cost_per_query": cost_per_query
            }

            results={}
            results["metrics"] = metrics

            results_list.append(metrics)

            with open(settings.GOLDEN_SET_EVAL_RESULTS, "a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, indent=4, ensure_ascii=False) + "\n")

        return results_list 

    except Exception as e:
        logger.error(f"Error running golden inference & eveluation pipeline: {e}")
        raise


def percentile(results,p):
    try:
        if not results:
            return None
        else:
            latencies = [r["latency"] for r in results]
            sorted_latencies = sorted(latencies)
            print(max(sorted_latencies))
            index = int(len(sorted_latencies) * p) - 1
            return round(sorted_latencies[index],2)
    except Exception as e:
        logger.error(f"Error calculating percentile: {e}")
        return None

def aggregate_metrics(results):
    try:
        if not results:
            return None
        else:
            p50 = percentile(results, 0.50)
            p95 = percentile(results, 0.95)
            avg = lambda key: sum(r[key] for r in results) / len(results)
            aggregated = {
                "Total Count": len(results),
                "Task Success Rate": f"{avg('task_success'):.2%}",
                "Groundedness": f"{avg('groundedness'):.2%}",
                "Retrieval Hit Rate": f"{avg('retrieval_hit'):.2%}",
                "Cost / Query": f"${avg('total_cost_per_query'):.5f}",
                "Latency (p50)": f"{p50:.2f}s",
                "Latency (p95)": f"{p95:.2f}s",
            }
            return aggregated
    except Exception as e:
        logger.error(f"Error aggregating metrics: {e}")
        return None
    

if __name__ == "__main__":
    
    golden_dataset = load_golden_set(Path(settings.GOLDEN_SET_PATH)) 
    results = asyncio.run(run_golden_inference(golden_dataset))   # Inferencing golden dataset + Judge evaluation

    with open(Path(settings.GOLDEN_SET_PATH_EVAL), "r", encoding="utf-8") as f:
        golden_dataset = [json.loads(line) for line in f]

    aggregated_metrics = aggregate_metrics(golden_dataset)
    logger.info(f"Aggregated metrics: {aggregated_metrics}")