# Grounded Search

A small, from-scratch demonstration of the core pieces behind an enterprise
search + retrieval-augmented generation (RAG) system: ingesting documents,
chunking them for retrieval, ranking chunks with a hybrid sparse+dense
strategy, resolving entity mentions across documents, and generating answers
that are grounded in — and cite — the retrieved evidence rather than the
model's own memory.

The goal isn't to wrap an existing framework, but to implement the pieces
(chunking, ranking fusion, entity resolution, citation-checked generation)
directly, in a structure that mirrors how a production search/RAG service
would actually be organized.

## Why this design

- **Hybrid retrieval over vector-only search.** Pure dense retrieval misses
  exact-match signals (IDs, codes, rare terms) that sparse lexical scoring
  catches well. Fusing both, rather than picking one, gives higher recall for
  the entity- and terminology-heavy queries typical of enterprise search.
- **Entity resolution as a first-class step.** The same real-world entity is
  often referred to differently across documents (abbreviations, aliases,
  casing). Resolving mentions to canonical entities before ranking improves
  cross-document recall.
- **Grounded generation, not free-form generation.** The generation layer is
  only allowed to answer from retrieved chunks and must attach citations back
  to them. If evidence for a claim isn't found, the system says so instead of
  guessing — this is the main lever for reducing hallucination in a RAG
  system.
- **Explainable results, not just scores.** A raw similarity score (TF-IDF
  cosine, RRF-fused rank) tells a user nothing about *why* a result matched.
  Surfacing which query terms actually appear in a result — separate from the
  score used to rank it — makes the system auditable rather than a black box.

## Architecture

The codebase is layered by responsibility rather than by feature:

```
groundedsearch/
  models/         data structures (Document, Chunk, ...)
  enums/          fixed option sets
  repositories/   storage abstractions (in-memory today, swappable later)
  services/       business logic (chunking, ingestion, retrieval, ...)
  controllers/    HTTP entry points (FastAPI)
  prompts/        generation prompt templates, kept out of application code
  utils/          small stateless helpers
  config/         environment-driven settings
```

Services depend on repository *interfaces*, not concrete storage, so the
in-memory implementations used here can be swapped for a real database
without touching business logic.

## Current status

- [x] Document ingestion and configurable overlapping-window chunking
- [x] In-memory repositories for documents and chunks
- [x] Hybrid (sparse + dense) retrieval and ranking fusion
- [x] Cross-document entity resolution
- [x] Citation-grounded answer generation
- [x] FastAPI service layer
- [x] Retrieval quality evaluation harness
- [x] Retrieval result explainability

### Retrieval

Two independent retrieval strategies implement a shared `RetrievalService`
interface and are combined by `HybridRetrievalService`:

- **`SparseRetrievalService`** — TF-IDF + cosine similarity. Strong on exact
  lexical matches (ids, codes, rare terms).
- **`DenseRetrievalService`** — TF-IDF reduced with truncated SVD (LSA) into a
  low-dimensional embedding, then cosine similarity. Stands in for a hosted
  embedding model so the project indexes and searches fully offline, while
  keeping the same `index`/`search` interface a real embedding-based
  retriever would implement.
- **`HybridRetrievalService`** — fuses both rankings with Reciprocal Rank
  Fusion (RRF), which combines lists by rank position rather than raw score,
  so it stays meaningful even when the two strategies' scores live on
  unrelated scales.

### Entity resolution

The same organization or product is often mentioned differently across
documents — full legal name, abbreviation, acronym, casing. Retrieval alone
treats these as unrelated strings; `GraphEntityResolutionService` clusters
them into canonical entities:

- **`EntityExtractionService`** — finds candidate mentions (multi-word
  proper-noun phrases and standalone acronyms) in chunk text, without a
  hosted NER model dependency.
- **`GraphEntityResolutionService`** — builds a graph with one node per
  mention and links mentions whose surface forms likely name the same
  entity: exact match after normalization (case/punctuation/corporate
  suffix), fuzzy string similarity above a threshold, or an acronym-to-
  initials match (e.g. "IBM" <-> "International Business Machines
  Corporation"). Connected components of the graph become the resolved
  entities, using `networkx` the same way a production entity graph would
  before promoting the components to persistent nodes/edges.

### Grounded generation

`GroundedGenerationService` turns retrieved evidence into an answer that is
checked, not just requested, to be grounded:

- **`LLMClient`** — a minimal abstraction (`generate(prompt) -> str`) so the
  service depends on an interface rather than a specific model provider.
  `AnthropicLLMClient` is the real implementation; tests use a deterministic
  fake so citation-verification logic is exercised without a network call.
- **Prompt** (`prompts/grounded_answer_prompt.py`) — embeds each retrieved
  chunk's id alongside its text and instructs the model to cite the chunk id
  it drew each claim from, or reply with a fixed `NO_EVIDENCE` marker if the
  evidence doesn't support an answer.
- **Citation verification** — the service never trusts a citation just
  because the model produced one: every `[chunk_id]` in the response is
  checked against the ids actually retrieved, and any that don't match (a
  hallucinated citation) are silently dropped rather than shown as evidence.
  An answer is only marked `is_grounded` if at least one citation survives
  that check. If no chunks were retrieved at all, the service returns a
  fixed "not enough evidence" answer without calling the model.

### API layer

`groundedsearch/app.py` exposes the pipeline as a small FastAPI service. Route
handlers (`controllers/search_controller.py`) stay thin: they translate
HTTP request/response schemas and delegate everything to a `Container`
(`controllers/dependencies.py`), which is the single place that wires
repositories, retrieval, entity resolution, and generation services together
— the same composition root is reused directly in tests (with a fake
`LLMClient`) so the full request path can be exercised without a network
call.

- `POST /documents` — ingest a document (chunks it and re-indexes retrieval
  over every stored chunk).
- `POST /search` — hybrid sparse+dense search over ingested chunks.
- `POST /search/explain` — same as `/search`, plus a term-match explanation
  for each result (see Explainability below).
- `POST /ask` — grounded, citation-checked answer generation over the
  top retrieved chunks for a query.
- `GET /entities` — cross-document canonical entities resolved from every
  ingested chunk.

### Evaluation

Retrieval quality is treated as something to measure, not assume.
`RetrievalEvaluationService` scores a ranked result list against a set of
chunk ids known to be relevant to a query, computing the standard IR metrics:

- **Precision@k** / **Recall@k** — how much of the top-k is relevant, and how
  much of all relevant evidence the top-k captured.
- **Reciprocal rank** — how high the first relevant chunk ranked.
- **nDCG@k** — rewards relevant chunks appearing earlier, not just present.

Relevance judgments are binary (a chunk either is or isn't relevant), since
none of the retrieval strategies here produce graded relevance labels.
`evaluate_batch` averages these metrics across many queries, giving a single
quality snapshot for a whole evaluation set — the same kind of harness used to
compare retrieval strategies (e.g. sparse vs. dense vs. hybrid) objectively
rather than by spot-checking results.

### Explainability

Ranking scores (TF-IDF cosine similarity, an RRF-fused score) are meaningful
to the retrieval system but opaque to a user asking "why did I get this
result?" `RetrievalExplanationService` answers that question independently of
which retrieval strategies produced the ranking: it tokenizes the query and
each candidate chunk's text (dropping a small stopword set), reports which
query terms literally appear in the chunk, and computes what fraction of the
query they cover. A chunk that was ranked highly through dense/semantic
similarity alone — with no literal term overlap — is reported as such
("ranked via semantic similarity only") rather than given a misleading list
of matched terms. This is deliberately kept separate from the retrieval and
fusion logic so it stays valid regardless of which strategies are fused
upstream.

- `POST /search/explain` — same query/top_k contract as `/search`, but each
  result includes its matched terms, coverage ratio, and a human-readable
  summary alongside its retrieval score.

## Running

```bash
pip install -r requirements.txt
pytest

# run the API
uvicorn groundedsearch.app:app --reload
```
