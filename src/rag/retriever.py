"""
Core Retrieval Logic.
This module is responsible for taking a user query, embedding it, and fetching the most
relevant document chunks from the vector store.
It implements advanced retrieval techniques including:
- Top-K Similarity Search (Cosine similarity, L2 distance)
- Hybrid Search (combining dense vector search with sparse keyword search like BM25)
- Query Re-writing and Expansion to improve recall.
- Re-ranking algorithms (e.g., using Cross-Encoders) to refine the fetched results.

Classes:
- BaseRetriever: Abstract interface.
- DenseRetriever: Standard vector similarity search.
- HybridRetriever: Combines sparse (BM25) and dense search.

Methods:
- retrieve(query, top_k=5): Executes the full retrieval pipeline including re-ranking.
"""

from abc import ABC, abstractmethod

from importlib.resources import path
import os
import json
from time import time

import aiofiles
from httpx2 import query
from sympy import denom
from torch import chunk
from config.settings import settings
import asyncio
from rag.embeddings import ModelSelector
import numpy as np
from config.logging_config import logger
from rag.reranker import CrossEncoderReranker


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        pass

class DenseRetriever(BaseRetriever):

    def __init__(self, reranker=None):
        pass


    async def retrieve(self, query: str, top_k: int = 5) -> list[dict]:

        try:
            fetch_k = top_k * 4 if settings.RERANKER_USE else top_k
            query_embedding = (await ModelSelector.query_get_embedded(query)).data[0].embedding
            query_embedding_tokens = (await ModelSelector.query_get_embedded(query)).usage.prompt_tokens
            logger.info(f"Embedded for the query '{query}'")

            async def _load_vector_store(path: str) -> dict:
                if not os.path.exists(path):
                    logger.warning(f"Vector store not found at {path}")
                    return {}

                try:
                    async with aiofiles.open(path, "r", encoding="utf-8") as f:
                        raw_text = await f.read()
                        return json.loads(raw_text)
                except json.JSONDecodeError as e:
                    logger.error(f"Corrupt JSON in vector store {path}: {e}")
                    return {}


            def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
                a = np.asarray(vec_a, dtype=np.float32)
                b = np.asarray(vec_b, dtype=np.float32)
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                if denom == 0.0:
                    return 0.0
                
                return float(np.dot(a, b) / denom)


            async def _chunks_scores(query_embedding: list[float], fetch_k: int | None = None) -> list[dict]:
                data = await _load_vector_store(settings.VECTOR_STORE_PATH)
                encoder_results = []

                for filename, file_data in data.items():
                    for chunk in file_data.get("chunks", []):
                        chunk_embedding = chunk.get("embedding")
                        if chunk_embedding and len(chunk_embedding) == len(query_embedding):
                            score = _cosine_similarity(chunk_embedding, query_embedding)
                            encoder_results.append(
                                {
                                    "chunk": chunk["chunk"],
                                    "score": score,
                                    "filename": filename,
                                }
                                )

                encoder_results.sort(key=lambda x: x["score"], reverse=True)
                return encoder_results[:fetch_k] if fetch_k is not None else encoder_results
            
            # If a reranker is defined, re-rank the results

            if settings.RERANKER_USE:
                logger.info("Reranker is enabled")   
                encoder_results = await _chunks_scores(query_embedding, fetch_k)
                results_k = CrossEncoderReranker(settings.RERANKER_MODEL).rerank(query, encoder_results, fetch_k)
                top_retrieved = results_k
            else:
                encoder_results = await _chunks_scores(query_embedding, fetch_k)
                top_retrieved = encoder_results[:fetch_k]

            logger.info(f"Top chunks retrieved for the query '{query}'")
            return top_retrieved, query_embedding_tokens
        
        except Exception as e:
            logger.error(f"Error retrieving results for query '{query}': {str(e)}")
            raise

        


if __name__ == "__main__":
    start_time = time()
    app = DenseRetriever()
    asyncio.run(app.retrieve("Your query here", top_k=settings.TOP_K))
    end_time = time()
    logger.info(f"Total execution time: {end_time - start_time} seconds")

