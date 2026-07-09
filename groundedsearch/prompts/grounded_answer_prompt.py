from groundedsearch.models.retrieval_result import RetrievalResult

CITATION_INSTRUCTIONS = (
    "You are a grounded question-answering assistant. Answer the question "
    "using ONLY the evidence chunks below - never use outside knowledge.\n"
    "Every factual sentence in your answer must end with a citation to the "
    "chunk(s) it came from, in the form [chunk_id].\n"
    "If the evidence does not contain enough information to answer, respond "
    "with exactly: NO_EVIDENCE\n"
)


def build_grounded_answer_prompt(query: str, evidence: list[RetrievalResult]) -> str:
    """Builds the prompt given to the LLM, embedding each evidence chunk's id.

    The chunk id is embedded so the model can (and is instructed to) cite it
    verbatim, which lets the generation service later verify each citation
    against the actual set of retrieved chunks.
    """
    chunks_block = "\n\n".join(
        f"[{result.chunk.id}]: {result.chunk.text}" for result in evidence
    )
    return (
        f"{CITATION_INSTRUCTIONS}\n"
        f"Evidence chunks:\n{chunks_block}\n\n"
        f"Question: {query}\n"
        f"Answer:"
    )
