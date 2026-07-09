from groundedsearch.models.chunk import Chunk
from groundedsearch.services.entity_extraction_service import EntityExtractionService


def make_chunk(text: str, chunk_id: str = "c1", document_id: str = "d1") -> Chunk:
    return Chunk(id=chunk_id, document_id=document_id, position=0, text=text, start_word=0, end_word=len(text.split()))


def test_extracts_multi_word_proper_noun_phrases():
    chunk = make_chunk("Acme Corporation announced a partnership with Globex Corp.")
    service = EntityExtractionService()

    mentions = service.extract([chunk])

    texts = {m.text for m in mentions}
    assert "Acme Corporation" in texts
    assert "Globex Corp" in texts


def test_extracts_standalone_acronyms():
    chunk = make_chunk("The deal involved IBM and a regional partner.")
    service = EntityExtractionService()

    mentions = service.extract([chunk])

    assert any(m.text == "IBM" for m in mentions)


def test_drops_leading_stopwords_from_sentence_initial_phrases():
    chunk = make_chunk("The International Business Machines Corporation confirmed the deal.")
    service = EntityExtractionService()

    mentions = service.extract([chunk])

    texts = {m.text for m in mentions}
    assert "International Business Machines Corporation" in texts
    assert not any(t.startswith("The ") for t in texts)


def test_ignores_single_capitalized_word_that_is_not_an_acronym():
    chunk = make_chunk("Revenue grew significantly Overall this quarter.")
    service = EntityExtractionService()

    mentions = service.extract([chunk])

    assert not any(m.text == "Overall" for m in mentions)


def test_mentions_carry_chunk_and_document_ids():
    chunk = make_chunk("Acme Corporation is based in Springfield.", chunk_id="c-42", document_id="d-7")
    service = EntityExtractionService()

    mentions = service.extract([chunk])

    acme_mention = next(m for m in mentions if m.text == "Acme Corporation")
    assert acme_mention.chunk_id == "c-42"
    assert acme_mention.document_id == "d-7"


def test_extract_over_multiple_chunks_returns_one_mention_per_occurrence():
    chunks = [
        make_chunk("Acme Corporation is a client.", chunk_id="c1"),
        make_chunk("Acme Corporation renewed its contract.", chunk_id="c2"),
    ]
    service = EntityExtractionService()

    mentions = service.extract(chunks)

    acme_mentions = [m for m in mentions if m.text == "Acme Corporation"]
    assert len(acme_mentions) == 2
    assert {m.chunk_id for m in acme_mentions} == {"c1", "c2"}
