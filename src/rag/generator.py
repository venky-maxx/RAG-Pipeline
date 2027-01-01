"""
Prompt Construction and LLM Answer Generation.
This file bridges the gap between retrieved documents and the final user answer.
It contains the prompt templates necessary to instruct the LLM on how to use the provided
context. It handles the injection of context and the user query into the prompt, makes
the API call to the generative model (e.g., GPT-4, Claude), streams the response if necessary,
and enforces constraints (like 'answer only using the provided text').

Classes:
- LLMGenerator: Manages interactions with LLM APIs.

Methods:
- generate_answer(query, retrieved_context): Builds the prompt and calls the LLM.
- generate_stream(query, retrieved_context): Yields the answer token by token for UI streaming.
"""

import math
from time import time
import token

from httpx2 import query
from rag.prompts import prompts
from rag.retriever import Retriever

from config.logging_config import logger
from config.settings import settings
from rag.prompts.prompts import build_generator_prompt


class LLMGenerator:
    def __init__(self):
        self.source = getattr(settings, "LLM_SOURCE", "openai").lower()
        self.use_multi_query = getattr(settings, "USE_MULTI_QUERY")
        self.use_decomposition = getattr(settings, "USE_QUERY_DECOMPOSITION")
        
        if self.source == "openai":
            from openai import AsyncOpenAI

            self.client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                base_url=settings.OPENAI_API_BASE_URL
                )
            self.model = getattr(settings, "OPENAI_LLM_MODEL", "gpt-4o-mini")

        elif self.source == "ollama":
            import ollama

            # Initialize async client (assumes local ollama on default port, or use settings.OLLAMA_BASE_URL)
            base_url = getattr(settings, "OLLAMA_BASE_URL", None)
            if base_url:
                self.client = ollama.AsyncClient(host=base_url)
            else:
                self.client = ollama.AsyncClient()
            self.model = getattr(settings, "OLLAMA_LLM_MODEL", "llama3")
        else:
            raise ValueError(f"Unsupported LLM Source: {self.source}")



    def _build_prompt(self, query: str, context_docs: list[dict]) -> tuple[str, str]:
        context_str = "\n\n".join(
            [
                doc.get("chunk", str(doc)) if isinstance(doc, dict) else str(doc)
                for doc in context_docs
            ]
        )
        return build_generator_prompt(query, context_str), context_str


    def _build_augmentation_prompts(self, query: str) -> list[str]:

        from rag.prompts.prompts import build_multi_query_prompt, build_query_decomposition_prompt

        prompts = []
        if self.use_multi_query and self.use_decomposition:
            prompts.append(build_multi_query_prompt(query))
            prompts.append(build_query_decomposition_prompt(query))
            logger.info("Using both multi-query and decomposition prompts")
        elif self.use_multi_query and not self.use_decomposition:
            prompts.append(build_multi_query_prompt(query))
            logger.info("Using multi-query prompt")
        elif self.use_decomposition and not self.use_multi_query:
            prompts.append(build_query_decomposition_prompt(query))
            logger.info("Using decomposition prompt")
        else:
            prompts=[]
            logger.info("No augmentation prompts used")
        
        return prompts

    async def _generate_completion(self, prompt:str):
        logger.info(f"Generating text using {self.source} ({self.model})")
        try:
            if self.source == "openai":
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=settings.OPENAI_TEMPERATURE,
                )
                return response.choices[0].message.content
            elif self.source == "ollama":
                response = await self.client.generate(model=self.model, prompt=prompt)
                return response.text
        except Exception as e:
            logger.error(f"Error generating text: {e}")
        return None

    async def generate_query(self, query: str) -> list[str]:
        prompts = self._build_augmentation_prompts(query)
        if not prompts:
            return query
        task = [await self._generate_completion(prompt) for prompt in prompts]
        return "\n".join([query, *task])



    async def generate_answer(
        self, query: str, retrieved_context: list[dict], return_usage: bool = False
    ):
        
        prompt, final_context_str = self._build_prompt(query, retrieved_context)
        logger.info(f"Generating answer using {self.source} ({self.model})")

        try:
            if self.source == "openai":
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=settings.OPENAI_TEMPERATURE,
                    logprobs=True,
                )
                answer = response
                #answer = response.choices[0].message.content
                return answer
        

                
            elif self.source == "ollama":
                # Note: Assuming ollama has a chat method or generate method.
                # using sync ollama wrapper, might block async loop slightly, but OK for MVP.
                response = await self.client.generate(
                    model=self.model,
                    prompt=prompt,
                    options={"temperature": settings.OLLAMA_TEMPERATURE},
                )
                answer = response["response"]
                # Ollama returns eval_count and prompt_eval_count in some versions
                if return_usage:
                    import tiktoken

                    encoder = tiktoken.get_encoding("cl100k_base")
                    return answer, {
                        "prompt_tokens": response.get("prompt_eval_count", 0),
                        "completion_tokens": response.get("eval_count", 0),
                        "confidence_score": None,
                        "context_tokens": len(encoder.encode(final_context_str)),
                    }
                return answer
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise


    async def generate_stream(self, query: str, retrieved_context: list[dict]):
        prompt, final_context_str = self._build_prompt(query, retrieved_context)

        if self.source == "openai":
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=settings.OPENAI_TEMPERATURE,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content

        elif self.source == "ollama":
            stream = await self.client.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": settings.OLLAMA_TEMPERATURE},
                stream=True,
            )
            async for chunk in stream:
                yield chunk["response"]


if __name__ == "__main__":
    start_time = time()
    import asyncio
    from config.settings import settings
    
    generator = LLMGenerator()
    query = "I heard the company is covering 30% of the vehicle insurance premium for the employee. is that correct?"

    answer = asyncio.run(generator.generate_query(query))
    print(type(answer), answer)

  
