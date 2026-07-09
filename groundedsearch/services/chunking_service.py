from groundedsearch.models.chunk import Chunk
from groundedsearch.models.document import Document
from groundedsearch.utils.text_utils import join_words, split_into_words


class ChunkingService:
    """Splits a Document into overlapping, fixed-size word windows.

    Overlap preserves context across a chunk boundary so a fact split across
    two windows is still retrievable from at least one of them.
    """

    def __init__(self, chunk_size_words: int, chunk_overlap_words: int):
        if chunk_size_words <= 0:
            raise ValueError("chunk_size_words must be positive")
        if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
            raise ValueError("chunk_overlap_words must be in [0, chunk_size_words)")
        self._chunk_size_words = chunk_size_words
        self._chunk_overlap_words = chunk_overlap_words

    def chunk_document(self, document: Document) -> list[Chunk]:
        words = split_into_words(document.text)
        if not words:
            return []

        stride = self._chunk_size_words - self._chunk_overlap_words
        chunks: list[Chunk] = []
        position = 0
        start = 0
        while start < len(words):
            end = min(start + self._chunk_size_words, len(words))
            chunks.append(
                Chunk(
                    document_id=document.id,
                    position=position,
                    text=join_words(words[start:end]),
                    start_word=start,
                    end_word=end,
                )
            )
            if end == len(words):
                break
            position += 1
            start += stride

        return chunks
