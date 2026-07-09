import pytest

from groundedsearch.models.entity import EntityMention
from groundedsearch.services.entity_resolution_service import GraphEntityResolutionService


def mention(text: str, mention_id: str, chunk_id: str = "c1", document_id: str = "d1") -> EntityMention:
    return EntityMention(id=mention_id, chunk_id=chunk_id, document_id=document_id, text=text)


def test_merges_corporate_suffix_and_casing_variants():
    mentions = [
        mention("Acme Corporation", "m1"),
        mention("Acme Corp", "m2"),
        mention("Globex Corp", "m3"),
    ]
    service = GraphEntityResolutionService()

    entities = service.resolve(mentions)

    assert len(entities) == 2
    acme_entity = next(e for e in entities if "Acme" in e.canonical_name)
    assert set(acme_entity.surface_forms) == {"Acme Corporation", "Acme Corp"}
    assert acme_entity.canonical_name == "Acme Corporation"  # longest surface form wins


def test_merges_acronym_with_its_expanded_form():
    mentions = [
        mention("International Business Machines Corporation", "m1", document_id="d1"),
        mention("IBM", "m2", document_id="d2"),
    ]
    service = GraphEntityResolutionService()

    entities = service.resolve(mentions)

    assert len(entities) == 1
    entity = entities[0]
    assert entity.canonical_name == "International Business Machines Corporation"
    assert set(entity.surface_forms) == {"International Business Machines Corporation", "IBM"}
    assert set(entity.document_ids) == {"d1", "d2"}


def test_merges_near_duplicate_spelling_via_similarity_threshold():
    mentions = [
        mention("Springfield Regional Hospital", "m1"),
        mention("Springfield Regionl Hospital", "m2"),  # typo
    ]
    service = GraphEntityResolutionService(similarity_threshold=0.9)

    entities = service.resolve(mentions)

    assert len(entities) == 1


def test_does_not_merge_unrelated_entities():
    mentions = [mention("Acme Corporation", "m1"), mention("Globex Corp", "m2")]
    service = GraphEntityResolutionService()

    entities = service.resolve(mentions)

    assert len(entities) == 2
    assert {e.canonical_name for e in entities} == {"Acme Corporation", "Globex Corp"}


def test_empty_mentions_returns_no_entities():
    service = GraphEntityResolutionService()

    assert service.resolve([]) == []


def test_rejects_invalid_similarity_threshold():
    with pytest.raises(ValueError):
        GraphEntityResolutionService(similarity_threshold=0.0)
    with pytest.raises(ValueError):
        GraphEntityResolutionService(similarity_threshold=1.5)
