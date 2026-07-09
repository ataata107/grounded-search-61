import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.services.retrieval_service import RetrievalService


class SparseRetrievalService(RetrievalService):
    """Lexical retrieval via TF-IDF cosine similarity.

    Catches exact-match signals (ids, codes, rare terms) that a dense/semantic
    retriever alone tends to miss, which is the reason it is fused with
    `DenseRetrievalService` rather than replacing it.
    """

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer()
        self._matrix = None
        self._chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._matrix = (
            self._vectorizer.fit_transform([c.text for c in self._chunks]) if self._chunks else None
        )

    def search(self, query: str, top_k: int) -> list[RetrievalResult]:
        if not self._chunks or self._matrix is None:
            return []

        query_vector = self._vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self._matrix)[0]
        ranked_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            RetrievalResult(chunk=self._chunks[i], score=float(similarities[i]))
            for i in ranked_indices
            if similarities[i] > 0
        ]
