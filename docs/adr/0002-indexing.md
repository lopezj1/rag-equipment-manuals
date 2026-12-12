# ADR 0002: Manual indexing: plain chunk embeddings in sqlite-vec, not RAG-Anything/LightRAG

- **Status:** Proposed. The benchmark on 3-5 real manuals is still to run (the user is
  supplying the manuals); approve or revise this ADR in the #4 pull request once it has run.
- **Date:** 2026-12-12
- **Issue:** #4 (part of epic #1)

## Context

Every answer has to be scoped to one piece of equipment and cite the manual page it came
from (`/manuals/{attachment_id}.pdf#page=N`). The prototype indexed manuals with RAG-Anything,
which runs on LightRAG: it builds a knowledge graph from LLM entity and relation extraction
over every chunk, and answers from a mix of graph and vector retrieval.

Constraints:

- **Host:** 2 vCPUs (i5-3470: AVX, no AVX2), 7.8 GB RAM, no GPU, limited disk. A useful
  generation model cannot run here (see the epic plan, "LLM hosting"), so any LLM call during
  indexing is a hosted, paid call.
- **Corpus:** one household's manuals, a few dozen PDFs of 20-300 pages: thousands of chunks,
  not millions. Questions are factual look-ups ("oil capacity", "torque for the lug nuts",
  "blade interval") on the item the user is standing next to.
- **Filtering:** retrieval must take an `item_id` and return only that item's manuals.
- **Provenance:** each chunk needs a page number; tables (spec sheets, capacities, torque
  values) must survive parsing.

## Options

| | RAG-Anything / LightRAG | Plain chunks + metadata filters (sqlite-vec) |
|---|---|---|
| Item filter | None. Graph and chunk stores are global; the filter can only be applied after retrieval, so a top-k can come back empty or be crowded out by other items' manuals | `item_id` is a column of the vector table; the KNN query itself filters |
| Page numbers | Lost in the default pipeline (chunks carry a file path only) | Kept per chunk from docling's provenance |
| LLM calls to index | Many per document (entity/relation extraction per chunk, plus merging); cost and time grow with manual size; failures are logged rather than raised | None. Embeddings run locally (fastembed, ONNX, CPU) |
| LLM calls to retrieve | Keyword extraction per query in `mix`/`hybrid` mode | None |
| Ops | Separate working dir of JSON/graph/vector files, its own doc-status store, re-processing quirks (the Streamlit bug) | A few tables in the companion's existing SQLite file; one transaction per document |
| Image | raganything + lightrag + mineru pull OpenCV, ultralytics, polars, modelscope, ... | sqlite-vec (one small extension), fastembed + onnxruntime |
| Strength | Multi-hop questions across documents ("which machines share this filter?") | Look-ups of a fact on a page, which is what the companion asks |

pgvector (needs a Postgres service) and Chroma (another store and process) give the same
retrieval as sqlite-vec with more to run; sqlite-vec lives in the SQLite file the companion
already backs up.

## Decision (proposed)

Index manuals as **plain chunks with local embeddings in sqlite-vec**, filtered by metadata:

- **Parsing:** docling (layout model, reading order, TableFormer), OCR off by default. Each
  element keeps its page (`prov[0].page_no`). Tables are exported as markdown.
  `EMBEDDING_PARSER=pdf_text` (pypdfium2 text layer, no models) is the fallback.
- **Chunking** (`companion/ingest/chunking.py`): by section, with the heading path
  ("Maintenance > Engine oil") as `section`; a chunk never spans a page break, so each has one
  page to cite; long sections are split at sentence boundaries (`EMBEDDING_MAX_CHUNK_CHARS`,
  default 1500); every table is its own chunk, split by rows with the header repeated when
  large. The embedded text is `section + text`, so short chunks and tables keep their context.
- **Embeddings:** `fastembed` with `BAAI/bge-small-en-v1.5` (384 dims, quantized ONNX,
  ~67 MB download), configured in `EmbeddingSettings`. Verified on this host (AVX only).
- **Store** (`companion/retrieval/sqlite_vec.py`, tables `manual_*` in `companion.db`):
  `manual_chunks` with `item_id`, `asset_id`, `manufacturer`, `model`, `attachment_id`, `page`,
  `section`, `kind` and the document's `content_hash`; `manual_vectors` is a `vec0` table
  (cosine) with `item_id` as a metadata column; `manual_documents` has one row per attachment.
  The embedding model and dimension are recorded; opening the index with another model fails
  loudly instead of mixing vector spaces.
- **Idempotency:** per attachment, by content hash. Same bytes: nothing re-parsed or
  re-embedded (item metadata is updated in place). New bytes: chunks replaced in one
  transaction. `delete` removes chunks and the stored PDF.
- **Source PDFs** are stored as `<data>/manuals/<attachment_id>.pdf` (hard link when possible)
  and served inline by `GET /manuals/{attachment_id}.pdf`, so `#page=N` opens the cited page.
- **LLM:** only for answers and extraction, behind the `LLM` protocol: `AnthropicLLM`
  (default, #5) or `OpenAICompatLLM` (Ollama, vLLM, hosted open-weight models), chosen by
  `LLM_PROVIDER` in `companion/llm/factory.py`.

RAG-Anything, LightRAG and mineru are removed from the dependencies (docling stays).

## How the benchmark confirms or overturns this

`eval/benchmark.py` runs both systems over the same manuals, parser and embedding model and
reports, per system:

- indexing time per manual, and LLM calls and characters spent indexing (the cost driver);
- hit@1, hit@k and MRR, where a hit is a chunk from the question's item's manual on the
  expected page, with the app's `item_id` filter;
- with `--answer`, answers from the configured LLM over each system's retrieved chunks,
  scored against the expected answer's keywords and kept in the JSON report for reading.

The questions live in `eval/questions.yaml` (format documented in the file). LightRAG is run
with `uv run --with lightrag-hku`, as it is no longer a dependency. Nothing calls an LLM
without `--allow-llm-calls`.

To run it, the user supplies 3-5 manuals and 5-10 questions each with the expected answer and
page, and chooses the LLM for answers (Claude via #5, or an OpenAI-compatible endpoint):

```bash
uv run python -m eval.benchmark --manuals data/eval-manuals --questions eval/questions.yaml
LLM_PROVIDER=openai_compat LLM_BASE_URL=... LLM_MODEL=... LLM_API_KEY=... \
  uv run --with lightrag-hku python -m eval.benchmark --manuals data/eval-manuals \
  --systems sqlite_vec,lightrag --answer --allow-llm-calls
```

The decision stands unless LightRAG answers clearly better (answer score) at an acceptable
indexing cost. Even then, its missing item filter and page numbers would have to be built on
top of it.

### Measured so far (synthetic fixture only)

On the two generated fixture manuals (5 pages, `--fixture`), on this host: hit@1 = 1.0 for
all 5 questions with docling + bge-small; docling took about 2.4 s per page on 2 cores after
model load (about 15 s the first time), with a peak RSS of about 1.8 GB. Docling's layout and
table models are about 0.5 GB on disk (`HF_HOME`), fastembed's model 67 MB. These numbers say
the pipeline works on this host; they say nothing about retrieval quality on real manuals.

## Consequences

- Indexing costs no API calls and runs on the home server. A 200-page manual takes several
  minutes to parse (one at a time; `IngestService` serialises indexing).
- Docling needs about 2 GB of RAM while parsing and ~0.5 GB of models in the data volume.
- The image loses RAG-Anything, LightRAG and mineru (OpenCV via mineru, ultralytics, polars,
  modelscope, ...). site-packages shrink by about 265 MB; the image built by CI is 1.73 GB
  (about 2.1 GB before). torch stays, CPU-only, for docling.
- Cross-document, multi-hop questions are not a target. If they become one, a graph can be
  added later on top of the same chunks.
- Changing `EMBEDDING_MODEL` means re-indexing: drop the `manual_*` tables and re-submit.
- Contract for the Homebox sync (#3): call `Indexer.index(attachment_id, item_id, pdf, metadata)`
  with `metadata` holding `content_hash`, `filename` and, when known, `asset_id`,
  `manufacturer` and `model`; call `Indexer.delete(attachment_id)` when an attachment goes.
  Indexing is per attachment id: one PDF attached to two items is searchable under both (the
  second attachment copies the first one's chunks and vectors instead of parsing again).
- `GET /manuals/{attachment_id}.pdf` looks in the Homebox item cache first (cached content
  hash -> `IngestService.path_for`), then the indexer's copy, then the ingest ledger.
