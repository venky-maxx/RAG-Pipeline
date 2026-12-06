from config.logging_config import logger

def build_generator_prompt(query: str, context_str: str) -> str:
    try:
        logger.info(f"Building generator prompt for query: {query}")
        return f"""You are a precise question-answering assistant. Answer the user's question using ONLY the provided context. 
If the answer is not in the context and the context has related information, use that information to provide the best possible answer.
Guidelines:
1. Directness: Answer the exact question asked in 1–2 concise sentences.
2. Essential Qualifiers: Include critical conditions, rates, limits, or exceptions that directly define or modify the core answer.
3. Exclude Tangential Details: Do NOT include background context unless explicitly asked.
Context:{context_str}
User Question: {query}
Answer:"""
    
    except Exception as e:
        logger.error(f"Error building generator prompt: {str(e)}")
        raise

def build_comprehensive_eval_prompt(
    query: str, expected_answer: str, context_str: str, generated_answer: str
) -> str:
    try:
        logger.info(f"Building comprehensive eval prompt for query")
        return f"""You are an expert evaluator. Evaluate the generated answer across three metrics: Task Success, Groundedness, and Retrieval Hit.
Evaluate based on SEMANTIC MEANING and FACTUAL ACCURACY, not exact wording.

1. Task Success: Does the generated answer correctly and fully address the user's query based on the expected answer? 
   Score 0 to 1 (e.g. 1.0 for completely correct even if phrased differently).
2. Groundedness: Is the generated answer fully supported by the provided context? 
   Score 0 to 1 (e.g. 1.0 if fully supported semantically).
3. Retrieval Hit: Does the provided context contain sufficient information to deduce the expected answer? 
   Score 0 to 1 (e.g. 1.0 if all necessary facts are present).

Respond ONLY with a JSON object containing the fields "task_success", "groundedness", and "retrieval_hit" with their respective float scores.

Query: {query}
Expected Answer: {expected_answer}
Context: {context_str}
Generated Answer: {generated_answer}
"""
    
    except Exception as e:
        logger.error(f"Error building comprehensive eval prompt: {str(e)}")
        raise