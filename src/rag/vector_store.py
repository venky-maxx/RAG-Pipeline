"""
Vector Database Interface.
This script manages the connection and interactions with the underlying vector database
(such as ChromaDB, FAISS, Qdrant, or Pinecone).
It provides standard methods for initializing the database, inserting document chunks and
their corresponding embeddings, deleting old records, and persisting the index to disk.
This abstraction ensures the core RAG logic remains decoupled from specific database vendors.

Classes:
- VectorStore: Abstract interface for vector databases.
- ChromaDBStore: Implementation using local ChromaDB.
- PineconeStore: Implementation using Pinecone cloud vector DB.

Methods:
- add_documents(documents, embeddings, metadata): Inserts records.
- search(query_embedding, top_k): Returns top_k similar documents.
- delete(document_ids): Removes documents from the index.
"""

from abc import ABC, abstractmethod
import json
import os
from config.settings import settings
from config.logging_config import logger
from pathlib import Path

class BaseVectorStore(ABC):
    def __init__(self):
        pass
        
    @abstractmethod
    def store(self):
        pass

    

class JsonVectorStore(BaseVectorStore):
        
    #checking the existence of the vector store file and loading the existing data if present.

    def __init__(self, json_vector_store_path):
        self.json_vector_store_path = json_vector_store_path
        
    def store(self, filepath: Path, chunks: list[str], embeddings: list[list[float]]):
        #checking the existence of the vector store file and loading the existing data if present.
        data = {}
        if os.path.exists(self.json_vector_store_path):
            with open(self.json_vector_store_path, 'r', encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError: 
                    data = {}

        #creating a record of chunks and embeddings to store in the vector store.
        record = []
        for chunk, embedding in zip(chunks, embeddings):
            record.append({"chunk": chunk, "embedding": embedding})
        
        
            file_name = filepath.name
            file_type = filepath.suffix.lower().lstrip('.')
        
            data[file_name] = {
                "file_name": file_name,
                "file_type": file_type,
                "chunks": record
            }
        
            #writing the updated data back to the vector store file.
            with open(self.json_vector_store_path, 'w', encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            

class ChromaDBStore(BaseVectorStore):
    def __init__(self, persist_directory):
        import chromadb
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(settings.CHROMA_DB_COLLECTION_NAME)

    def store(self, filename:Path, chunks:list[str], embeddings:list[list[float]]):

        file_name = filename.name
        # Prepare the data for insertion
        ids = [f"{file_name}_{i}" for i in range(len(chunks))]
        metadatas = [{"filename": file_name} for i in range(len(chunks))]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=chunks
        )


class PineconeStore(BaseVectorStore):
    pass

class QdrantStore(BaseVectorStore):

    def __init__(self, url:str, api_key:str, collection_name:str):
        from qdrant_client import QdrantClient
        self.collection_name = collection_name
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection_exist = False

    def store(self, filename:Path, chunks:list[str], embeddings:list[list[float]]):

        if not chunks or not embeddings:
            return
        
        import uuid
        from qdrant_client.models import PointStruct, VectorParams, Distance

        # Check if the collection exists, if not, create it with the appropriate vector size.
        if not self.collection_exist:
            try:
                self.client.get_collection(collection_name=self.collection_name)
                self.collection_exist = True
            except Exception:
                vector_size = len(embeddings[0])
                self.client.recreate_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                )
                self.collection_exist = True

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{filename.name}_{i}")),
                vector=embedding,
                payload={"chunk": chunk, "filename": filename.name, "filetype": filename.suffix.lower()}
            )
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )



class VectorStoreFactory:
    @staticmethod
    def get_vector_store() -> BaseVectorStore:
        from config.settings import settings

        store_type = getattr(settings, "VECTOR_STORE_TYPE").lower()

        if store_type == "json":
            return JsonVectorStore(json_vector_store_path=settings.JSON_VECTOR_STORE_PATH)
        elif store_type == "chromadb":
            return ChromaDBStore(persist_directory=settings.CHROMA_DB_PERSIST_DIRECTORY)
        
        
        elif store_type == "pinecone":
            return PineconeStore(
                api_key=settings.PINECONE_API_KEY,
                index_name=settings.PINECONE_INDEX_NAME,
            )
        elif store_type == "qdrant":
            return QdrantStore(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
                collection_name=settings.QDRANT_COLLECTION_NAME,
            )
        else:
            raise ValueError(f"Unknown vector store type: {store_type}")