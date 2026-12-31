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

class Retriever(BaseRetriever):

    def __init__(self, reranker= settings.RERANKER_USE, use_hybrid_retrieve= settings.USE_HYBRID_SEARCH):
        self.use_hybrid_retrieve = use_hybrid_retrieve
        if reranker==True:
            self.reranker = CrossEncoderReranker(settings.RERANKER_MODEL)
        else:
            self.reranker = None

    async def retrieve(self, query: str, top_k: int = settings.TOP_K) -> list[dict]:
        
        fetch_k = top_k
        fetch_k = top_k * 4 if settings.RERANKER_USE else top_k
        fetch_k = top_k * 4 if settings.USE_HYBRID_SEARCH else top_k
        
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

                data = _load_vector_store(settings.JSON_VECTOR_STORE_PATH)

                def dense_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
                    # Compute cosine similarity between two dense vectors by taking the dot product divided by the product of their norms.
                    a = np.asarray(vec_a, dtype=np.float32)
                    b = np.asarray(vec_b, dtype=np.float32)
                    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                    if denom == 0.0:
                        return 0.0
                    
                    return float(np.dot(a, b) / denom)

                def sparse_dot_product(chunk_sparse_embedding, query_sparse_embedding) -> float:
                    # Compute dot product between two sparse vectors represented by their indices and values.
                    chunk_indices = chunk_sparse_embedding["indices"]
                    chunk_values = chunk_sparse_embedding["values"]
                    query_indices = query_sparse_embedding.indices.tolist()
                    query_values = query_sparse_embedding.values.tolist()

                    common_indices = set(chunk_indices) & set(query_indices)
                    if not common_indices:
                        return 0.0

                    chunk_dict = dict(zip(chunk_indices, chunk_values))
                    query_dict = dict(zip(query_indices, query_values))

                    # Dot product of common indices
                    dot_product = sum(chunk_dict[i] * query_dict[i] for i in common_indices)
                    return dot_product
                    


                def dense_chunks_top_scored(query_embedding: list[float], fetch_k: int | None = None) -> list[dict]:
                    # Dense retrieval
                    dense_query_embedding = query_embedding
                    encoder_results_scored = []
                    for filename, file_data in data.items():
                        for chunk in file_data.get("chunks", []):
                            chunk_embedding = chunk.get("embedding")
                            if chunk_embedding and len(chunk_embedding) == len(dense_query_embedding):
                                score = dense_cosine_similarity(chunk_embedding, dense_query_embedding)
                                encoder_results_scored.append(
                                    {
                                        "id": chunk["id"],
                                        "chunk": chunk["chunk"],                                            
                                        "score": score,
                                        "filename": filename,
                                    }
                                    )
                                
                    encoder_results_scored.sort(key=lambda x: x["score"], reverse=True)
                    return encoder_results_scored[:fetch_k]

                def sparse_chunks_top_scored(query_sparse_embedding, fetch_k: int | None = None) -> list[dict]:
                    if self.use_hybrid_retrieve:
                        # Sparse retrieval logic
                        sparse_encoder_results_scored = []
                        for filename, file_data in data.items():
                            for chunk in file_data.get("chunks", []):
                                chunk_sparse_embedding = chunk.get("sparse_embedding")
                                score = sparse_dot_product(chunk_sparse_embedding, query_sparse_embedding)
                                sparse_encoder_results_scored.append(
                                    {
                                        "id": chunk["id"],
                                        "chunk": chunk["chunk"],                                        
                                        "score": score,
                                        "filename": filename,
                                    }
                                )
                                
                        sparse_encoder_results_scored.sort(key=lambda x: x["score"], reverse=True)
                        return sparse_encoder_results_scored[:fetch_k]
                        
                
                def reciprocal_rank_fusion(dense_top_retrieved, sparse_top_retrieved, fetch_k=5, rrf_k=60):
                    documents = []
                    for dense_rank, result in enumerate(dense_top_retrieved, start=1):
                        sparse_rank =(sparse_top_retrieved.index(result))+1 if result in sparse_top_retrieved else 0
                        rrf_score = 1 / (rrf_k + dense_rank) + 1 / (rrf_k + sparse_rank) if sparse_rank > 0 else 1 / (rrf_k + dense_rank)
                        result['rrf_score'] = rrf_score
                        documents.append(result)

                    documents.sort(key=lambda x: x["rrf_score"], reverse=True)
                    top_retrieved = documents[:fetch_k]
                    return top_retrieved


                def top_retrieved(query_embeddings: list[float], fetch_k: int | None = None) -> list[dict]:

                    # Get the sparse embedding for the query using the ModelSelector
                    query_sparse_embedding = ModelSelector.sparse_query_get_embedded(query)

                    if self.use_hybrid_retrieve:
                        logger.info("Using hybrid retrieval")
                        dense_top_retrieved = dense_chunks_top_scored(query_embeddings, fetch_k)
                        sparse_top_retrieved = sparse_chunks_top_scored(query_sparse_embedding, fetch_k)
                        top_retrieved = reciprocal_rank_fusion(dense_top_retrieved, sparse_top_retrieved, fetch_k=fetch_k)
                        return top_retrieved
                    
                    elif not self.use_hybrid_retrieve:
                        logger.info("Using dense retrieval only")
                        top_retrieved = dense_chunks_top_scored(query_embeddings, fetch_k)
                        return top_retrieved
                        
                
            elif settings.VECTOR_STORE_TYPE == 'chromadb':
                logger.info("Using ChromaDB as the vector store")
                import chromadb                
                client = chromadb.PersistentClient(path=settings.CHROMA_DB_PERSIST_DIRECTORY)
                collection = client.get_collection(name="rag_documents")
                
                
                def top_retrieved(query_embedding: list[float], fetch_k: int | None = None):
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

                def top_retrieved(query_embedding: list[float], fetch_k: int | None = None):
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


            if not settings.USE_MULTI_QUERY and not settings.USE_QUERY_DECOMPOSITION and self.use_hybrid_retrieve:
                query_embedding = (await ModelSelector.query_get_embedded(query)).data[0].embedding
                query_embedding_tokens = (await ModelSelector.query_get_embedded(query)).usage.prompt_tokens
                logger.info(f"Embedded for the query.")

                # Retrieve top chunks using the appropriate vector store and reranking if needed
                top_retrieved = top_retrieved(query_embedding, fetch_k)
                
                if self.reranker and settings.RERANKER_USE:
                    logger.info("Reranker is enabled")   
                    top_retrieved = self.reranker.rerank(query, top_retrieved, top_k)
    
                logger.info(f"Top chunks retrieved for the query.")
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
                    top_retrieved_each_query = top_retrieved (query_embedding, fetch_k)
                    all_query_top_retrieved.extend(top_retrieved_each_query)

                all_query_top_retrieved = list({d["chunk"]: d for d in all_query_top_retrieved}.values())
                logger.info(f"Top unique chunks retrieved for the query: {len(all_query_top_retrieved)}")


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
  
    query = "List all the insurance provided by the company ?"
    app = Retriever()
    top_retrieved, query_embedding_tokens = asyncio.run(app.retrieve(query, top_k=settings.TOP_K))
    print(top_retrieved)



