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
        query_embedding = await ModelSelector.query_get_embedded(query)
        logger.info(f"Query is embedded")


        results =[]
        #Similiarity search in json db
        data = {}
        #Checking the db exists or not
        if os.path.exists(settings.VECTOR_STORE_PATH):
            #If exists loading the db
            with open(settings.VECTOR_STORE_PATH, 'r', encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    print("File not exists")

        for filename, file_data in data.items():
            for chunk in file_data.get("chunks", []):
                chunk_embedding = chunk.get("embedding")
                if chunk_embedding and len(chunk_embedding) == len(query_embedding):
                    #Similiarity Search
                    dot_product = np.dot(chunk_embedding, query_embedding)
                    q_norm = np.linalg.norm(query_embedding)
                    db_norm = np.linalg.norm(chunk_embedding)
                    #Calculate Cosine similiarity scores
                    similiarity_scores = dot_product/(q_norm*db_norm) 

                    output = {}
                    output["chunk"] = chunk["chunk"]
                    output["score"] = similiarity_scores
                    output["filename"] = filename
                    results.append(output)

        # Embeddings sorted over scores
        results.sort(key=lambda x: x['score'], reverse=True)

        if settings.RERANKER_USE:
            logger.info("Reranker is intialized")
            reranker_num = settings.TOP_K*4
            reranker_result = results[:reranker_num]
            model = CrossEncoder(settings.RERANKER_MODEL)

            reranker_doc = [i["chunk"] for i in reranker_result]
            reranker_scores = [model.predict((query, doc)) for doc in reranker_doc]

            reranker_results = [{"score": score, "chunk": doc} for score, doc in zip(reranker_scores, reranker_doc)]

            reranker_results.sort(key=lambda x: x['score'], reverse=True)
            top_reranked = reranker_results[:settings.TOP_K]
            top_retrieved = top_reranked           

        else:   
            logger.info("Reranker is not initialized")
            top_score = results[0]["score"]
            logger.info(f"Top score is {top_score}")
            top_retrieved = results[:settings.TOP_K]

        # Constructing the context from the top retrieved chunks
        context = ""
        for item in top_retrieved:
            context += "".join(item["chunk"])

        logger.info("Top scored chunks are retrieved")

        client = AsyncOpenAI(
            api_key = settings.OPENAI_API_KEY,
            base_url = settings.OPENAI_API_BASE_URL
        )


        response = await client.chat.completions.create(
            model= "gpt-4o-mini",
            messages=[
                {
                "role": "system",
                "content": """Answer concisely for the user's question using ONLY the provided context. Follow these rules:
                1. Direct & Deductive Reasoning: Base your answer strictly on the facts, rules, and boundaries stated in the context. You may draw logical conclusions when the context defines a complete scope, policy, or set of options.
                2. Reasoning by Exclusion: If the user asks about a specific answer, and the context defines the exhaustive rules or eligible options for that topic without including what the user asked about, clarify that it is not included/supported according to the context, and summarize what the context actually specifies.
                3. Strict Abstention: ONLY state that you do not know if the context lacks information about the broader topic altogether. Never assume, guess, or rely on outside knowledge.
                """
                },
                {
                "role": "user",
                "content": f"Context:\n{context}"
                },
                {
                "role": "user",
                "content": f"user's_query:\n{query}"
                }
        ],
            temperature = 0.1
        )
    
        print(response.choices[0].message.content)                

         

async def main():
    query = sys.argv[1]
    pipeline = InferencePipeline()
    await pipeline.run(query)
    


if __name__== "__main__":
    asyncio.run(main())