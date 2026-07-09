from abc import ABC, abstractmethod
from difflib import SequenceMatcher

import networkx as nx

from groundedsearch.models.entity import EntityMention, ResolvedEntity
from groundedsearch.utils.text_utils import entity_initials, normalize_entity_text


class EntityResolutionService(ABC):
    """Abstraction over a mention-clustering strategy, so the clustering
    algorithm can be swapped without touching callers."""

    @abstractmethod
    def resolve(self, mentions: list[EntityMention]) -> list[ResolvedEntity]: ...


class GraphEntityResolutionService(EntityResolutionService):
    """Resolves entity mentions to canonical entities by building a graph
    where mentions are nodes and edges connect surface forms likely to refer
    to the same real-world entity, then taking connected components as
    clusters.

    Two mentions are linked if any of the following hold on their
    normalized text:
    - they normalize to the exact same string (case/punctuation/corporate
      suffix variants of the same name), or
    - their normalized-text similarity ratio meets `similarity_threshold`
      (near-duplicate spellings), or
    - one mention is an acronym whose letters match the other mention's
      initials (abbreviation aliases, e.g. "IBM" <-> "International
      Business Machines Corporation").
    """

    def __init__(self, similarity_threshold: float = 0.82) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self._similarity_threshold = similarity_threshold

    def resolve(self, mentions: list[EntityMention]) -> list[ResolvedEntity]:
        if not mentions:
            return []

        graph = nx.Graph()
        for mention in mentions:
            graph.add_node(mention.id)

        for i, left in enumerate(mentions):
            for right in mentions[i + 1 :]:
                if self._are_linked(left.text, right.text):
                    graph.add_edge(left.id, right.id)

        mentions_by_id = {mention.id: mention for mention in mentions}
        resolved_entities: list[ResolvedEntity] = []
        for component in nx.connected_components(graph):
            cluster = [mentions_by_id[mention_id] for mention_id in component]
            resolved_entities.append(
                ResolvedEntity(
                    canonical_name=self._pick_canonical_name(cluster),
                    mention_ids=[m.id for m in cluster],
                    surface_forms=sorted({m.text for m in cluster}),
                    document_ids=sorted({m.document_id for m in cluster}),
                )
            )
        return resolved_entities

    def _are_linked(self, text_a: str, text_b: str) -> bool:
        norm_a, norm_b = normalize_entity_text(text_a), normalize_entity_text(text_b)
        if not norm_a or not norm_b:
            return False
        if norm_a == norm_b:
            return True
        if SequenceMatcher(None, norm_a, norm_b).ratio() >= self._similarity_threshold:
            return True
        return self._is_acronym_alias(text_a, text_b) or self._is_acronym_alias(text_b, text_a)

    @staticmethod
    def _is_acronym_alias(short: str, long: str) -> bool:
        short_tokens = short.split()
        if len(short_tokens) != 1 or not short.isupper() or not 2 <= len(short) <= 6:
            return False
        if len(long.split()) < 2:
            return False
        return entity_initials(long) == short

    @staticmethod
    def _pick_canonical_name(cluster: list[EntityMention]) -> str:
        # Prefer the longest surface form as canonical: it's the least likely
        # to be an abbreviation, so it carries the most disambiguating detail.
        return max({m.text for m in cluster}, key=len)
