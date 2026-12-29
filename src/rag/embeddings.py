from time import time


from abc import ABC, abstractmethod
import ollama
from torch import chunk
from config.settings import settings
from openai import AsyncOpenAI
import asyncio
from config.logging_config import logger

class BaseEmbedding(ABC):

    def __init__(self):
        pass

    @abstractmethod
    async def embeddings(self, chunks: list[str]) -> list[list[float]]:
        pass


class OpenAIEmbedding(BaseEmbedding):

    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.OPENAI_API_KEY, 
            base_url=settings.OPENAI_API_BASE_URL
            )
        
    async def embeddings(self, chunk: list[str]) -> list[list[float]]:
        response = await self.client.embeddings.create(
            input = chunk,
            model = settings.OPENAI_EMBEDDING_MODEL)
        return response.data[0].embedding

    async def query_embeddings(self, query: str) -> list[float]:
        response = await self.client.embeddings.create(
            input = query,
            model = settings.OPENAI_EMBEDDING_MODEL
            )
        # Returning full response to get the token usage for final calculation
        return response
    
class OllamaEmbedding(BaseEmbedding):

    def __init__(self):
        pass
        
    async def embeddings(self, chunk: list[str]) -> list[list[float]]:
        response = ollama.embeddings(model=settings.OLLAMA_EMBEDDING_MODEL, input=chunk)
        return response['embeddings'][0]


class ModelSelector:
    
    @staticmethod
    async def get_embedded(chunks: list[str]) -> list[list[float]]:
        if settings.EMBEDDING_MODEL_SOURCE == "openai":
            model = OpenAIEmbedding()
        elif settings.EMBEDDING_MODEL_SOURCE == "ollama":
            model = OllamaEmbedding()
        embedding_vectors = []
        chunk_num = 0
        for chunk in chunks:
            chunk_num+=1
            embedding = await model.embeddings(chunk)
            embedding_vectors.append(embedding)
            logger.info(f"Chunk {chunk_num} is embedded")
        return embedding_vectors

    @staticmethod
    async def query_get_embedded(query: str) -> list[float]:
        if settings.EMBEDDING_MODEL_SOURCE == "openai":
            model = OpenAIEmbedding()
        elif settings.EMBEDDING_MODEL_SOURCE == "ollama":
            model = OllamaEmbedding()

        embedding = await model.query_embeddings(query)
        return embedding

    @staticmethod
    async def sparse_get_embedded(chunks: list[str]):
        if not getattr(settings, "SPARSE_EMBEDDING_MODEL", None):
            return None
        try:
            from fastembed import SparseTextEmbedding
            if getattr(settings, "SPARSE_EMBEDDING_MODEL") == "splade":
                sparse_model = SparseTextEmbedding(model_name=settings.SPLADE_MODEL)

            elif getattr(settings, "SPARSE_EMBEDDING_MODEL") == "bm25":
                sparse_model = SparseTextEmbedding(model_name=settings.BM25_MODEL)
            
            return [list(sparse_model.embed([chunk]))[0] for chunk in chunks]
        
        except Exception as e:
            logger.error(f"Error initializing sparse embedding model for chunks: {e}")
            return None

    @staticmethod
    async def sparse_query_get_embedded(query: str) -> list[float]:
        if not getattr(settings, "SPARSE_EMBEDDING_MODEL", None):
            return None
        try:
            from fastembed import SparseTextEmbedding
            if getattr(settings, "SPARSE_EMBEDDING_MODEL") == "splade":
                sparse_model = SparseTextEmbedding(model_name=settings.SPLADE_MODEL)
            elif getattr(settings, "SPARSE_EMBEDDING_MODEL") == "bm25":
                sparse_model = SparseTextEmbedding(model_name=settings.BM25_MODEL)
            return list(sparse_model.embed(query))[0]
        except Exception as e:
            logger.error(f"Error initializing sparse embedding model for query: {e}")
            return None
        

if __name__ == "__main__":
    
    query = ["This is a query.","ghjk","cvghbj"]
    start_time = time()
    sparse_vec=asyncio.run(ModelSelector.sparse_get_embedded(query))
    print(type(sparse_vec[1].values))

    #asyncio.run(ModelSelector.query_get_embedded(query))
    end_time = time()
    logger.info(f"Total execution time: {end_time - start_time} seconds")

