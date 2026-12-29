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

import os
import json
from time import time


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

    def __init__(self, reranker= settings.RERANKER_USE):
        if reranker==True:
            self.reranker = CrossEncoderReranker(settings.RERANKER_MODEL)
        else:
            self.reranker = None

    async def retrieve(self, query: str, top_k: int = settings.TOP_K) -> list[dict]:
        
        fetch_k = top_k
        fetch_k = top_k * 4 if settings.RERANKER_USE else top_k
        
        try:
            if settings.VECTOR_STORE_TYPE == 'json':
                logger.info("Using JSON as the vector store")
            
                def _load_vector_store(path: str) -> dict:
                    if not os.path.exists(path):
                        logger.warning(f"Vector store not found at {path}")
                        return {}

                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            raw_text = f.read()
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


                def _chunks_scores(query_embedding: list[float], fetch_k: int | None = None) -> list[dict]:
                    data = _load_vector_store(settings.JSON_VECTOR_STORE_PATH)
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
                    return encoder_results[:fetch_k]
                
            elif settings.VECTOR_STORE_TYPE == 'chromadb':
                logger.info("Using ChromaDB as the vector store")
                import chromadb                
                client = chromadb.PersistentClient(path=settings.CHROMA_DB_PERSIST_DIRECTORY)
                collection = client.get_collection(name="rag_documents")
                
                
                def _chunks_scores(query_embedding: list[float], fetch_k: int | None = None):
                    result = collection.query(query_embeddings=[query_embedding], n_results=fetch_k)
                    top_retrieved = []
                    for i in range(len(result['documents'][0])):
                        chunk = result['documents'][0][i]
                        score = result['distances'][0][i]
                        filename = result['ids'][0][i]
                        top_retrieved.append(
                            {
                                "chunk": chunk,
                                "score": score,
                                "filename": filename
                            }
                        )
                    return top_retrieved

            elif settings.VECTOR_STORE_TYPE == 'qdrant':
                logger.info("Using Qdrant as the vector store")
                from qdrant_client import QdrantClient

                client = QdrantClient(
                    url=settings.QDRANT_URL,
                    api_key=settings.QDRANT_API_KEY
                    )
                collection_name = settings.QDRANT_COLLECTION_NAME

                def _chunks_scores(query_embedding: list[float], fetch_k: int | None = None):
                    search_result = client.query_points(
                        collection_name=collection_name,
                        query=query_embedding,
                        limit=fetch_k
                    )

                    top_retrieved = [{
                            "chunk": hit.payload.get("chunk"),
                            "score": hit.score,
                            "filename": hit.payload.get("filename")
                            }
                            for hit in search_result.points
                    ]

                    return top_retrieved

            if not settings.USE_MULTI_QUERY and not settings.USE_QUERY_DECOMPOSITION:
                query_embedding = (await ModelSelector.query_get_embedded(query)).data[0].embedding
                query_embedding_tokens = (await ModelSelector.query_get_embedded(query)).usage.prompt_tokens
                logger.info(f"Embedded for the query '{query}'")

                # Retrieve top chunks using the appropriate vector store and reranking if needed
                top_retrieved = _chunks_scores(query_embedding, fetch_k)
                
                if self.reranker and settings.RERANKER_USE:
                    logger.info("Reranker is enabled")   
                    top_retrieved = self.reranker.rerank(query, top_retrieved, top_k)
    
                logger.info(f"Top chunks retrieved for the query '{query}'")
                return top_retrieved, query_embedding_tokens

            elif settings.USE_MULTI_QUERY or settings.USE_QUERY_DECOMPOSITION:

                if settings.USE_MULTI_QUERY:
                    from rag.generator import LLMGenerator
                    generator = LLMGenerator()
                    res = await generator.generate_query(query)
                    augmented_queries = ([q.strip() for q in res.split('\n') if q.strip()])
                    augmented_queries.insert(0, query)
                    logger.info(f"Multi-query prompt generated: {augmented_queries}")
        
                if settings.USE_QUERY_DECOMPOSITION:
                    from rag.generator import LLMGenerator
                    generator = LLMGenerator()
                    result = await generator.generate_query(query)
                    augmented_queries = [q.strip() for q in result.split('\n') if q.strip()]
                    augmented_queries.insert(0, query)
                    logger.info(f"Decomposition prompt generated: {augmented_queries}")
        
                all_query_top_retrieved = []
                query_embedding_tokens = 0
        
                for query in augmented_queries:
                    query_embedding = (await ModelSelector.query_get_embedded(query)).data[0].embedding
                    query_embedding_tokens = (await ModelSelector.query_get_embedded(query)).usage.prompt_tokens
                    query_embedding_tokens+=query_embedding_tokens  # Accumulate tokens for all augmented queries
    
                    # Retrieve top chunks using the appropriate vector store
                    top_retrieved_each_query = _chunks_scores(query_embedding, fetch_k)
                    all_query_top_retrieved.extend(top_retrieved_each_query)

                all_query_top_retrieved = list({d["chunk"]: d for d in all_query_top_retrieved}.values())
                logger.info(f"Top unique chunks retrieved for the query '{query}': {len(all_query_top_retrieved)}")


                if self.reranker and settings.RERANKER_USE:
                    logger.info("Reranker is enabled")   
                    top_retrieved = self.reranker.rerank(query, all_query_top_retrieved, top_k)

                logger.info(f"Top retrieved chunks before sorting: {len(top_retrieved)}")

                top_retrieved.sort(key=lambda x: x['score'], reverse=True)
                top_retrieved = top_retrieved[:top_k]

                return top_retrieved, query_embedding_tokens
         
        except Exception as e:
            logger.error(f"Error retrieving results for query '{query}': {str(e)}")
            raise

        


if __name__ == "__main__":
    start_time = time()
    app = DenseRetriever()
    response = asyncio.run(app.retrieve("List all the insurance provided by the company ?", top_k=settings.TOP_K))
    logger.info(f"Query retrieval completed: {response}")
    end_time = time()
    logger.info(f"Total execution time: {end_time - start_time} seconds")

