"""
Evaluation Judge Logic.
This file implements the `LLMJudge` classes responsible for scoring and grading
generated answers against provided rubrics or expected outcomes.
It includes logic for prompt formatting for the judge LLM, parsing JSON or structured
outputs from the judge, handling retries on malformed outputs, and normalizing scores.

Classes:
- LLMJudge: Uses an LLM to score responses based on criteria like relevance and faithfulness.
- ExactMatchJudge: Simple string comparison for factual questions.

Methods:
- evaluate(query, context, generated_answer, expected_answer): Returns a numerical score and reasoning.
"""

from config.settings import settings
from config.logging_config import logger


class LLMJudge:
    def __init__(self):
        self.source = getattr(settings, "JUDGE_SOURCE", "openai").lower()
        from openai import AsyncOpenAI
        if self.source=='openai':
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(
                api_key=getattr(settings, "OPENAI_API_KEY", None),
                base_url=getattr(settings, "OPENAI_API_BASE_URL", None)
            )

        elif self.source=='huggingface':
            from transformers import pipeline
            self.client = pipeline("text-generation")

        else:
            logger.error(f"Unsupported judge source: {self.source}")
            raise ValueError(f"Unsupported judge source: {self.source}")

    async def evaluate(self, query, context, ideal_answer, generated_answer):
        from rag.prompts.prompts import build_comprehensive_eval_prompt
        prompt = build_comprehensive_eval_prompt(
            query=query,
            expected_answer=ideal_answer,
            context_str=context,
            generated_answer=generated_answer
            )
        response = await self.client.chat.completions.create(
                            model=getattr(settings, "OPENAI_LLM_JUDGE_MODEL"),
                            messages=[{"role": "user", "content": prompt}],
                            temperature=settings.OPENAI_TEMPERATURE
                        )
        
        return response
        
        
