import asyncio
import sys
from rag.embeddings import ModelSelector
from config.settings import settings
from config.logging_config import logger


class InferencePipeline: 
    async def run(self, query:str):
        try:
            logger.info("LLM Generator initialized")
            from rag.generator import LLMGenerator
            generator = LLMGenerator()
            
            logger.info("Dense Retriever initialized")
            from rag.retriever import DenseRetriever
            retrieved_context, query_embedding_token = await DenseRetriever().retrieve(query, top_k=settings.TOP_K) 

            response = await generator.generate_answer(query, retrieved_context)
            logger.info(f"Generated answer: {response.choices[0].message.content}")
            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"Error running inference pipeline: {e}")

        
async def main():
    #query = sys.argv[1]
    query = "According to the Titles for Designers table, how does the project scope responsibility of a Junior Designer differ from a Lead Designer?"
    pipeline = InferencePipeline()
    await pipeline.run(query)
    

if __name__== "__main__":
    asyncio.run(main())