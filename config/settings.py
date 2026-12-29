"""
Configuration Settings.
This module uses Pydantic Settings to load and validate environment variables from the .env file.
It centralizes all configuration management, ensuring type safety for API keys,
database paths, and other system-wide constants.
"""
import os
from pydantic_settings import BaseSettings, SettingsConfigDict

# Get the absolute path to the root of the project (going up one level from config folder)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_FILE_PATH = os.path.join(BASE_DIR, ".env")

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE_PATH, env_file_encoding="utf-8", extra="ignore")

    FILES_PATH: str=""
    VECTOR_STORE_TYPE: str=""
    JSON_VECTOR_STORE_PATH: str=""

    CHROMA_DB_PERSIST_DIRECTORY: str=""
    CHROMA_DB_COLLECTION_NAME: str=""

    QDRANT_URL: str=""
    QDRANT_API_KEY: str=""
    QDRANT_COLLECTION_NAME: str=""

    GOLDEN_SET: str=""
    GOLDEN_SET_EVAL_RESULTS: str=""
    THRESHOLD_DICT: str=""
    EVAL_REPORT: str=""

    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 100
    TOP_K: int =5

    LLM_SOURCE: str=""

    OPENAI_API_KEY: str=""
    OPENAI_API_BASE_URL: str=""
    OPENAI_LLM_MODEL: str=""
    OPENAI_LLM_JUDGE_MODEL: str=""
    OPENAI_TEMPERATURE: float = 0.1
    LLM_INPUT_COST_PER_1M_TOKENS: float = 0.0
    LLM_OUTPUT_COST_PER_1M_TOKENS: float = 0.0
    EMBEDDING_MODEL_SOURCE: str=""
    EMBEDDING_COST_PER_1M_TOKENS: float = 0.0
    OPENAI_EMBEDDING_MODEL: str=""

    OLLAMA_BASE_URL: str=""
    OLLAMA_EMBEDDING_MODEL: str=""
    OLLAMA_LLM_MODEL: str=""

    RERANKER_USE: bool=False
    RERANKER_PROVIDER: str=""
    RERANKER_MODEL: str=""

    USE_MULTI_QUERY: bool=False
    USE_QUERY_DECOMPOSITION: bool=False

    USE_HYBRID_SEARCH: bool=False
    USE_HYBRID_EMBEDDING: bool=False

    SPARSE_EMBEDDING_MODEL: str=""
    SPLADE_MODEL: str=""
    BM25_MODEL: str=""
    
settings = Settings()
