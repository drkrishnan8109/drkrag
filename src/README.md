# `src/` — Reusable RAG pipeline components

Shared building blocks for the neurology RAG project

```
src/
├── __init__.py          # re-exports the public API
├── document_loader.py   # PDF loading + text chunking
└── embeddings.py        # embedding generation + ChromaDB vector store
```

## Public API

| Import | What it does |
|---|---|
| `process_all_pdfs(pdf_directory, use_cache=True, cache_path=...)` | Load every PDF under a directory into per-page LangChain `Document`s, with a disk cache so unchanged PDFs aren't re-parsed. |
| `split_documents(documents, chunk_size=500, chunk_overlap=50)` | Split loaded pages into overlapping chunks for retrieval. |
| `EmbeddingManager(model_name="all-MiniLM-L6-v2", ...)` | Load an embedding model and turn text into normalized vectors. |
| `VectorStore(collection_name="pdf_documents", persist_directory="./data/vector_store")` | Persistent ChromaDB collection (cosine distance) to store and query vectors. |

Everything is re-exported from the package root, so:

```python
from src import process_all_pdfs, split_documents, EmbeddingManager, VectorStore
```

## Quickstart — full pipeline

Run this from the **project root** (`drkrag/`) so relative paths resolve:

```python
from src import process_all_pdfs, split_documents, EmbeddingManager, VectorStore

# 1. Load PDFs (cached after the first run)
docs = process_all_pdfs("/Users/dhanyakrishnan/Documents/AI Workspace/drkrag/pdfs")

# 2. Chunk them
chunks = split_documents(docs, chunk_size=3000, chunk_overlap=500)

# 3. Embed + store
embedding_manager = EmbeddingManager()          # all-MiniLM-L6-v2 by default
vectorstore       = VectorStore()               # ChromaDB, cosine distance

texts      = [d.page_content for d in chunks]
embeddings = embedding_manager.generate_embeddings(texts)   # document chunks -> "passage"
vectorstore.add_documents(chunks, embeddings)

# 4. Query
q_vec   = embedding_manager.generate_embeddings(["anticoagulation after stroke"], is_query=True)[0]
results = vectorstore.collection.query(query_embeddings=[q_vec.tolist()], n_results=5)
```

## Choosing an embedding model

The model is a constructor argument, so downstream code decides which to use.
`all-MiniLM-L6-v2` is the default (small, fast, 384-dim, no prefixes).

```python
# Default — symmetric model, nothing special needed
em = EmbeddingManager()

# A large asymmetric model — prefixes are applied automatically (see below),
# and bf16 + a smaller batch keep it runnable on a laptop GPU
em = EmbeddingManager(
    model_name="nvidia/Nemotron-3-Embed-1B-BF16",
    use_bf16=True,
    encode_batch_size=8,
)
```

### Symmetric vs. asymmetric models (query/passage prefixes)

Some models are **asymmetric**: they expect a `"query: "` prefix on search queries and
a `"passage: "` prefix on stored documents. Retrieval quality drops badly if you skip
this. `EmbeddingManager` handles it for you:

- Known asymmetric models are listed in `_MODEL_PREFIXES` in `embeddings.py`; their
  prefixes are applied automatically based on `model_name`.
- The prefix chosen depends on the `is_query` flag:
  `generate_embeddings(texts, is_query=True)` for a search query,
  `is_query=False` (default) for document chunks.
- Symmetric models (like all-MiniLM) have empty prefixes, so `is_query` is a harmless
  no-op — existing calls keep working unchanged.
- To use an asymmetric model that isn't in the registry, either add it to
  `_MODEL_PREFIXES` or pass `query_prefix=...` / `passage_prefix=...` explicitly.

### Device and precision

- `device` auto-detects the fastest option: Apple GPU (`mps`) > `cuda` > `cpu`.
  Override with `device="cpu"` if needed.
- `use_bf16=True` loads the model in bfloat16 with SDPA attention — recommended for
  billion-parameter models, pointless for small ones. It falls back to the default
  dtype if the device doesn't support that combination.
- On load, the manager prints the **actual** device and dtype. If you asked for
  `mps`/`bfloat16` but see `cpu`/`float32`, a silent fallback happened and embedding
  will be much slower — that's the first thing to check if a run looks stuck.

## Vector store notes

- **Location:** the default `persist_directory` is `<project>/data/vector_store`, anchored
  to the package location via `__file__` (like the PDF cache), so it resolves the same
  regardless of which directory you launch from.
- **Distance:** collections are created with cosine distance (`hnsw:space="cosine"`).
  If an older collection used Chroma's L2 default, it is detected and recreated — you'll
  need to re-run `add_documents` to repopulate it.
- **One dimension per collection:** a collection is fixed to a single embedding size.
  If you switch models (all-MiniLM = 384-dim, Nemotron = 2048-dim), use a **different**
  `collection_name` / `persist_directory`, e.g.:
  ```python
  VectorStore(collection_name="pdf_documents_nemotron",
              persist_directory="./data/vector_store_nemotron")
  ```
- **Batching:** `add_documents` inserts in batches sized to Chroma's per-call limit, so
  large corpora (100k+ chunks) don't trip the max-batch error.

## Caching & data layout

- `process_all_pdfs` caches parsed pages to `<project>/data/pdf_documents_cache.pkl`
  (anchored to this package's location via `__file__`, so it resolves the same no matter
  which directory you launch from). Pass `cache_path=` to change it, or `use_cache=False`
  to always re-parse.
- The cache invalidates automatically when the PDF set changes (fingerprinted by each
  file's name + size + modified time).
- `pdfs/` and `data/` are gitignored — regenerate the cache and vector store locally by
  re-running the pipeline against your own copy of the PDFs.

## Requirements

Install into the project virtualenv:

```bash
pip install -r requirements.txt
```

Key packages used here: `langchain-community` (PDF loaders), `langchain-text-splitters`,
`sentence-transformers`, `chromadb`.
