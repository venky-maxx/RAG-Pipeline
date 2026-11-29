import sys
import os
import asyncio
import json
from rag.embeddings import ModelSelector
from config.settings import settings
from config.logging_config import logger
import numpy as np
from openai import AsyncOpenAI
from sentence_transformers import CrossEncoder


class InferencePipeline: 
    async def run(self, query:str):
        try:
            from rag.generator import LLMGenerator
            generator = LLMGenerator()
            logger.info("LLM Generator initialized")
            from rag.retriever import DenseRetriever
            logger.info("Dense Retriever initialized")
            retrieved_context = await DenseRetriever().retrieve(query, top_k=settings.TOP_K) 
            answer = await generator.generate_answer(query, retrieved_context)
            print(answer)
        except Exception as e:
            logger.error(f"Error running inference pipeline: {e}")

            
async def main():
    query = sys.argv[1]
    pipeline = InferencePipeline()
    await pipeline.run(query)
    


if __name__== "__main__":
    asyncio.run(main())