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
from rag.embeddings import ModelSelector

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
        
    def store(self, filepath: Path, chunks: list[str], embeddings: list[list[float]], sparse_embeddings:list = None):
        #checking the existence of the vector store file and loading the existing data if present.
        data = {}
        if os.path.exists(self.json_vector_store_path):
            with open(self.json_vector_store_path, 'r', encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError: 
                    data = {}

        #creating a record of chunks and embeddings to store in the vector store.
        file_name = filepath.name
        file_type = filepath.suffix.lower().lstrip('.')
        record = []
        
        for num, (chunk, embedding, sparse_embedding) in enumerate(zip(chunks, embeddings, sparse_embeddings if sparse_embeddings else [None]*len(chunks))):
            chunk_data = {}
            chunk_data = {'id': file_name +"_"+ str(num),"chunk": chunk, "embedding": embedding}
            if settings.USE_HYBRID_EMBEDDING and sparse_embedding:
                chunk_data["sparse_embedding"] = {
                    "indices": sparse_embedding.indices.tolist(),
                    "values": sparse_embedding.values.tolist()
                }
            record.append(chunk_data)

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

    def store(self, filename:Path, chunks:list[str], dense_embeddings:list[list[float]], sparse_embeddings = None):

        file_name = filename.name
        # Prepare the data for insertion
        ids = [f"{file_name}_{i}" for i in range(len(chunks))]
        metadatas = []
        if sparse_embeddings:
            for sparse_embedding in sparse_embeddings:
                sparse_payload = json.dumps({
                    'indices': sparse_embedding.indices.tolist(),
                    'values': sparse_embedding.values.tolist()
                })
                metadatas.append({"filename": file_name, "sparse_embedding": sparse_payload})
            

        self.collection.upsert(
            ids=ids,
            embeddings=dense_embeddings,
            metadatas=metadatas,
            documents=chunks
        )


class PineconeStore(BaseVectorStore):
    pass

class QdrantStore(BaseVectorStore):

    def __init__(self, url:str, api_key:str, collection_name:str, batch_size: int = 128):
        from qdrant_client import QdrantClient
        self.collection_name = collection_name
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection_exist = False
        self.batch_size = batch_size

    def store(self, filename:Path, chunks:list[str], embeddings:list[list[float]], sparse_embeddings:list = None):

        if not chunks or not embeddings:
            return
        
        import uuid
        from qdrant_client.models import PointStruct, VectorParams, Distance, SparseVectorParams, SparseVector

        # Check if the collection exists, if not, create it with the appropriate vector size.
        if not self.collection_exist:
            if self.client.collection_exists(self.collection_name):
                info = self.client.get_collection(self.collection_name)
                # Verify existing collection configuration
                vectors = info.config.params.vectors
                sparse_vectors = info.config.params.sparse_vectors
                if (
                    isinstance(vectors, dict)
                    and "dense" in vectors
                    and vectors["dense"].size == len(embeddings[0])
                    and sparse_vectors is not None
                    and "sparse" in sparse_vectors
                ):
                        self.client.get_collection(self.collection_name)
                        self.collection_exist = True
                if "dense" not in vectors and not sparse_vectors or "sparse" not in sparse_vectors:
                    logger.error("Existing collection configuration does not match the required dense and sparse vectors. Deleting collection.")
                    self.client.delete_collection(self.collection_name)
                    self.collection_exist = False
            
        if not self.collection_exist:
            vector_size = len(embeddings[0])
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={"dense":VectorParams(size=vector_size, distance=Distance.COSINE)},
                sparse_vectors_config={"sparse": SparseVectorParams()}
            )
            self.collection_exist = True

        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):

            vector_payload = {'dense': embedding}
            if sparse_embeddings:
                s_emb = sparse_embeddings[i]
                indices = s_emb.indices.tolist()
                values = s_emb.values.tolist()
                vector_payload['sparse'] = SparseVector(indices=indices, values=values)

            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{filename.name}_{i}")),
                    vector=vector_payload,
                    payload={
                        "chunk": chunk,
                        "filename": filename.name,
                        "filepath": filename.as_posix(),
                        "filetype": filename.suffix.lower(),
                    },
                )
            )

        for start in range(0, len(points), self.batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + self.batch_size],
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