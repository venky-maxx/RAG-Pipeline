from abc import ABC, abstractmethod
from config.settings import settings
from config.logging_config import logger
from sentence_transformers import CrossEncoder

class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
        """
        Reranks the given documents against the query.
        Each document is a dict containing at least a 'chunk' string.
        Returns the top_k sorted list of documents.
        """
        pass


class CrossEncoderReranker(BaseReranker):

    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, encoder_results_chunk, fetch_k: int = settings.TOP_K) -> list[dict]:

        logger.info("Reranker is enabled")
        self.model = CrossEncoder(settings.RERANKER_MODEL)
        logger.info(f"length of encoder_results_chunk: {len(encoder_results_chunk)}")
        reranker_doc = [i["chunk"] for i in encoder_results_chunk]
        reranker_scores = [self.model.predict((query, doc)) for doc in reranker_doc]
        reranker_results = [{"reranker_score": score, "chunk": doc} for score, doc in zip(reranker_scores, reranker_doc)]
        reranker_results.sort(key=lambda x: x['reranker_score'], reverse=True)

        logger.info("Top Reranked chunks are retrieved")

        return reranker_results[:fetch_k]
        
        
        
                