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
    VECTOR_STORE_PATH: str=""

    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 100
    TOP_K: int =5


    LLM_SOURCE: str=""

    EMBEDDING_MODEL_SOURCE: str=""

    OPENAI_API_KEY: str=""
    OPENAI_API_BASE_URL: str=""
    OPENAI_LLM_MODEL: str=""
    OPENAI_EMBEDDING_MODEL: str=""
    OPENAI_TEMPERATURE: float = 0.1

    OLLAMA_BASE_URL: str=""
    OLLAMA_EMBEDDING_MODEL: str=""
    OLLAMA_LLM_MODEL: str=""

    RERANKER_USE: bool=False
    RERANKER_PROVIDER: str=""
    RERANKER_MODEL: str=""
    

settings = Settings()
