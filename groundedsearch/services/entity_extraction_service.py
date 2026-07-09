import re

from groundedsearch.models.chunk import Chunk
from groundedsearch.models.entity import EntityMention

_CAPITALIZED_RUN = re.compile(r"\b[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*\b")
_LEADING_STOPWORDS = {
    "the",
    "a",
    "an",
    "this",
    "that",
    "these",
    "those",
    "it",
    "in",
    "on",
    "at",
    "for",
    "with",
    "or",
    "and",
}


class EntityExtractionService:
    """Extracts candidate named-entity mentions from chunk text.

    This stands in for a hosted NER model: it finds runs of consecutive
    capitalized words (multi-word proper-noun phrases) and standalone
    all-caps acronyms, which covers the organization/product-name style
    mentions this project's corpora are built from, without adding a model
    dependency.
    """

    def extract(self, chunks: list[Chunk]) -> list[EntityMention]:
        mentions: list[EntityMention] = []
        for chunk in chunks:
            for match in _CAPITALIZED_RUN.finditer(chunk.text):
                tokens = match.group().split()
                while tokens and tokens[0].lower() in _LEADING_STOPWORDS:
                    tokens = tokens[1:]
                if not tokens:
                    continue
                phrase = " ".join(tokens)
                is_acronym = len(tokens) == 1 and phrase.isupper() and 2 <= len(phrase) <= 6
                if len(tokens) < 2 and not is_acronym:
                    continue
                mentions.append(
                    EntityMention(chunk_id=chunk.id, document_id=chunk.document_id, text=phrase)
                )
        return mentions
