from abc import ABC, abstractmethod

from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult


class RetrievalService(ABC):
    """Abstraction over a single retrieval strategy (sparse, dense, ...).

    Hybrid fusion depends on this interface rather than on concrete
    implementations, so new retrieval strategies can be swapped in without
    touching the fusion logic.
    """

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[RetrievalResult]: ...
