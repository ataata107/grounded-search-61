import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.services.retrieval_service import RetrievalService


class DenseRetrievalService(RetrievalService):
    """Semantic retrieval over dense embeddings.

    Embeddings are produced with latent semantic analysis (TF-IDF followed by
    truncated SVD) rather than a hosted embedding API, so the project indexes
    and searches fully offline. `RetrievalService` is the abstraction that
    matters for fusion — swapping this for a hosted embedding model later
    would not require touching `HybridRetrievalService`.
    """

    def __init__(self, embedding_dim: int = 100) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self._embedding_dim = embedding_dim
        self._vectorizer = TfidfVectorizer()
        self._reducer: TruncatedSVD | None = None
        self._embeddings: np.ndarray | None = None
        self._chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._reducer = None
            self._embeddings = None
            return

        tfidf_matrix = self._vectorizer.fit_transform([c.text for c in self._chunks])
        n_components = min(self._embedding_dim, tfidf_matrix.shape[1] - 1, len(self._chunks) - 1)
        if n_components < 1:
            # Corpus too small relative to embedding_dim to reduce; fall back
            # to raw TF-IDF so indexing still succeeds on tiny corpora.
            self._reducer = None
            self._embeddings = tfidf_matrix.toarray()
            return

        self._reducer = TruncatedSVD(n_components=n_components, random_state=0)
        self._embeddings = self._reducer.fit_transform(tfidf_matrix)

    def search(self, query: str, top_k: int) -> list[RetrievalResult]:
        if not self._chunks or self._embeddings is None:
            return []

        query_tfidf = self._vectorizer.transform([query])
        query_embedding = (
            self._reducer.transform(query_tfidf) if self._reducer is not None else query_tfidf.toarray()
        )
        similarities = cosine_similarity(query_embedding, self._embeddings)[0]
        ranked_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            RetrievalResult(chunk=self._chunks[i], score=float(similarities[i]))
            for i in ranked_indices
            if similarities[i] > 0
        ]
