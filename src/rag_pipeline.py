"""Serving-side RAG pipeline: retrieval, fusion, abstention, generation.

Why this module exists
----------------------
All of this previously lived inside a notebook cell, which meant nothing outside a
Jupyter kernel could answer a question — no app, no API, no test. The logic is lifted
here verbatim in behaviour so the notebooks and the Streamlit app share one
implementation and cannot drift apart.

Two things are deliberately pluggable, because the app must run in two very different
places:

  * THE EMBEDDER. Locally, sentence-transformers loads BAAI/bge-m3 (2.3 GB) onto Apple
    MPS. On Streamlit Community Cloud that will not fit in the container, so queries go
    through the HuggingFace Inference API instead — the SAME model, so the 1024-d
    vectors still match the index. Using a different embedding model would silently
    produce meaningless similarities against vectors built by bge-m3.
  * THE GENERATOR. Ollama is unreachable from a hosted container, so the model id is
    read from the environment and any LangChain-supported provider can be named.

The BM25 arm needs the chunk TEXT in memory, which the deployed app does not ship (the
corpus is licensed textbooks). `load_chunks_from_pinecone` rebuilds it from the text
already stored in the index metadata, so keyword retrieval survives deployment without
redistributing the source PDFs.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import requests

from src.pinecone_store import PineconeVectorStore, MAX_TOP_K, TEXT_KEY
from src.keyword_search import BM25Index, content_key

# Abstention floor. Calibrated on the bge-m3 / 1500-300 corpus:
#   cosine: in-corpus min 0.573 | out-of-corpus max 0.493 -> SEPARABLE, midpoint ~0.53
#   bm25:   in-corpus min 4.66  | out-of-corpus max 5.18  -> OVERLAPPING, unusable
# BM25 is excluded from the gate for the reason spelled out in `clears_floor`.
MIN_COSINE = float(os.getenv("RAG_MIN_COSINE", "0.53"))

DEFAULT_INDEX = os.getenv("PINECONE_INDEX", "drkrag-pdf-bge-m3")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-m3")
EMBED_DIM = int(os.getenv("RAG_EMBED_DIM", "1024"))

_HF_URL = "https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"


# --------------------------------------------------------------------------- embedders
class HFInferenceEmbedder:
    """Embed queries through the HuggingFace Inference API.

    For a hosted deployment this replaces a 2.3 GB local model with an HTTP call. It must
    name the SAME model that built the index — a 1024-d vector from a different model is
    still 1024-d and will still return neighbours, just meaningless ones, which is the
    kind of failure that looks like poor retrieval rather than a bug.
    """

    def __init__(self, model: str = EMBED_MODEL, token: Optional[str] = None, timeout: int = 30):
        self.model = model
        self.token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not self.token:
            raise RuntimeError(
                "HF_TOKEN is not set. Create a free token at "
                "https://huggingface.co/settings/tokens and add it to the environment "
                "(the Inference API rejects unauthenticated requests with HTTP 401)."
            )
        self.timeout = timeout

    def embed_query(self, text: str) -> np.ndarray:
        r = requests.post(
            _HF_URL.format(model=self.model),
            headers={"Authorization": f"Bearer {self.token}"},
            json={"inputs": text},
            timeout=self.timeout,
        )
        r.raise_for_status()
        data = r.json()
        # The endpoint returns either [dim] or [[dim]] depending on batching.
        vec = np.array(data[0] if isinstance(data[0], list) else data, dtype=np.float32)
        # The index holds normalised vectors, so normalise here too or cosine is skewed.
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


class LocalEmbedder:
    """Embed queries with a local sentence-transformers model (dev machines only)."""

    def __init__(self, model: str = EMBED_MODEL):
        from src.embeddings import EmbeddingManager
        self._mgr = EmbeddingManager(model_name=model, encode_batch_size=8)

    def embed_query(self, text: str) -> np.ndarray:
        return self._mgr.generate_embeddings([text], is_query=True)[0]


def get_embedder():
    """Pick an embedder: explicit RAG_EMBEDDER wins, else HF when a token exists.

    Defaulting to HF whenever a token is present keeps local runs honest — you exercise
    the same path the deployment will use, rather than discovering an API difference
    only after deploying.
    """
    choice = (os.getenv("RAG_EMBEDDER") or "").lower()
    if choice == "local":
        return LocalEmbedder()
    if choice == "hf":
        return HFInferenceEmbedder()
    return HFInferenceEmbedder() if os.getenv("HF_TOKEN") else LocalEmbedder()


# ------------------------------------------------------------------- corpus for BM25
def load_chunks_from_pinecone(store: PineconeVectorStore, batch: int = 200) -> List[Dict[str, Any]]:
    """Pull every chunk's text + metadata back out of the index.

    The deployed app cannot ship the PDFs (licensed material), but Pinecone already holds
    each chunk's text in metadata, so the keyword index can be rebuilt from what is
    already there. Returns dicts shaped like LangChain documents so BM25Index can consume
    them unchanged.
    """
    docs: List[Dict[str, Any]] = []
    for ids in store.index.list(namespace=store.namespace):
        for start in range(0, len(ids), batch):
            fetched = store.index.fetch(ids=ids[start:start + batch], namespace=store.namespace)
            for rec in (fetched.vectors or {}).values():
                meta = dict(rec.metadata or {})
                text = meta.pop(TEXT_KEY, "")
                if text:
                    docs.append({"page_content": text, "metadata": meta})
    return docs


class _Doc:
    """Minimal duck-typed document so BM25Index sees .page_content / .metadata."""
    __slots__ = ("page_content", "metadata")

    def __init__(self, page_content: str, metadata: dict):
        self.page_content = page_content
        self.metadata = metadata


def build_bm25(docs: List[Dict[str, Any]]) -> BM25Index:
    return BM25Index().build([_Doc(d["page_content"], d["metadata"]) for d in docs])


# ------------------------------------------------------------------------- retrieval
class Retriever:
    """Hybrid retrieval over one Pinecone index and one in-memory BM25 index."""

    def __init__(self, store: PineconeVectorStore, embedder, bm25: Optional[BM25Index] = None):
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25

    # -- arms ---------------------------------------------------------------
    def _vector_search(self, query: str, n: int) -> List[Dict[str, Any]]:
        """Nearest n DISTINCT chunks. `similarity` is Pinecone's cosine score used as
        returned — higher is closer. Chroma reported a distance and needed `1 - dist`;
        applying that here would invert the ranking while the numbers still looked
        plausible."""
        q = self.embedder.embed_query(query)
        total = self.store.count() or (n * 3)
        ceiling = min(total, MAX_TOP_K)
        fetch = min(n * 3, ceiling)
        while True:
            raw = self.store.query(q, n_results=fetch)
            hits, seen = [], set()
            for r in raw:
                key = content_key(r["content"])
                if key in seen:
                    continue
                seen.add(key)
                hits.append({**r, "rank": len(hits) + 1, "content_key": key})
                if len(hits) == n:
                    return hits
            if fetch >= ceiling:
                return hits
            fetch = min(fetch * 5, ceiling)

    def _keyword_search(self, query: str, n: int) -> List[Dict[str, Any]]:
        return self.bm25.search(query, n) if self.bm25 else []

    # -- fusion -------------------------------------------------------------
    @staticmethod
    def _fuse_rrf(vector_hits, keyword_hits, rrf_k: int = 60):
        """Reciprocal Rank Fusion: score = sum over arms of 1 / (rrf_k + rank).

        Rank, not raw score: cosine is bounded 0..1 while BM25 is unbounded and
        corpus-relative, so no fixed weighting of the two means the same thing from one
        query to the next. The consequence is that agreement outranks precision — a chunk
        at ranks 3 and 4 in both arms (1/63 + 1/64 = 0.0315) beats a chunk at rank 1 in
        one arm (1/61 = 0.0164).
        """
        fused: Dict[str, Dict[str, Any]] = {}
        for arm, hits in (("vector", vector_hits), ("keyword", keyword_hits)):
            for h in hits:
                key = h["content_key"]
                e = fused.setdefault(key, {
                    "content": h["content"], "metadata": h["metadata"],
                    "similarity": None, "bm25_score": None,
                    "vector_rank": None, "keyword_rank": None,
                    "fusion_score": 0.0, "content_key": key,
                })
                e["fusion_score"] += 1.0 / (rrf_k + h["rank"])
                if arm == "vector":
                    e["vector_rank"], e["similarity"] = h["rank"], h.get("similarity")
                else:
                    e["keyword_rank"], e["bm25_score"] = h["rank"], h.get("bm25_score")
        return sorted(fused.values(), key=lambda x: x["fusion_score"], reverse=True)

    # -- abstention ---------------------------------------------------------
    @staticmethod
    def arm_scores(vector_hits, keyword_hits):
        best_cos = max((h.get("similarity") or 0.0) for h in vector_hits) if vector_hits else 0.0
        best_bm = max((h.get("bm25_score") or 0.0) for h in keyword_hits) if keyword_hits else 0.0
        return best_cos, best_bm

    @staticmethod
    def clears_floor(best_cos: float) -> bool:
        """Cosine ONLY. BM25 stays a full partner in RANKING but is excluded here.

        Ranking compares scores within one query, where BM25 excels. A floor compares a
        score against a fixed constant across queries, which needs a bounded scale.
        Measured on this corpus: "How do I center a div in CSS?" scored bm25 5.18, HIGHER
        than the genuine clinical query "Therapy for anticholinergic syndrome" at 4.66,
        because words like "center" are common in medical prose. Under the old
        `cos >= MIN_COSINE or bm25 >= MIN_BM25` rule BM25 overrode a correct cosine
        rejection and the bot answered a CSS question from neurology textbooks.
        """
        return best_cos >= MIN_COSINE

    # -- public -------------------------------------------------------------
    def retrieve(self, query: str, k: int = 6, mode: str = "hybrid",
                 candidate_k: int = 20, rrf_k: int = 60) -> Dict[str, Any]:
        """Return {hits, abstained, best_cosine, best_bm25, mode}."""
        n = candidate_k if mode == "hybrid" else k
        vector_hits = self._vector_search(query, n) if mode in ("vector", "hybrid") else []
        keyword_hits = self._keyword_search(query, n) if mode in ("keyword", "hybrid") else []

        best_cos, best_bm = self.arm_scores(vector_hits, keyword_hits)
        # The floor reads the vector arm, so consult it even in keyword-only mode —
        # otherwise keyword mode could never abstain and would answer anything.
        if mode == "keyword":
            best_cos, _ = self.arm_scores(self._vector_search(query, 1), [])

        if not self.clears_floor(best_cos):
            return {"hits": [], "abstained": True, "best_cosine": best_cos,
                    "best_bm25": best_bm, "mode": mode}

        if mode == "vector":
            hits = vector_hits[:k]
        elif mode == "keyword":
            hits = keyword_hits[:k]
        else:
            hits = self._fuse_rrf(vector_hits, keyword_hits, rrf_k=rrf_k)[:k]
        return {"hits": hits, "abstained": False, "best_cosine": best_cos,
                "best_bm25": best_bm, "mode": mode}


# ------------------------------------------------------------------------ generation
REFUSAL = (
    "I could not find this in the source documents, so I am not answering. "
    "These sources are neurology and internal-medicine references."
)

INSTRUCTIONS = """You are assisting a clinician. Answer ONLY from the source documents below.
If the documents do not contain the answer, say you do not know rather than guessing.
Be concise and specific; prefer the wording of the source. Do not invent dosages.

Documents:
{docs}"""


def make_rag_bot(llm, retriever: Retriever, mode: str = "hybrid", k: int = 6):
    """retrieve -> (abstain | generate). Returns {answer, documents, abstained, ...}."""

    def rag_bot(question: str) -> Dict[str, Any]:
        res = retriever.retrieve(question, k=k, mode=mode)
        if res["abstained"]:
            return {"answer": REFUSAL, "documents": [], "abstained": True,
                    "best_cosine": res["best_cosine"], "best_bm25": res["best_bm25"],
                    "retrieval_mode": mode}
        docs_string = "\n\n".join(h["content"] for h in res["hits"])
        msg = llm.invoke([
            {"role": "system", "content": INSTRUCTIONS.format(docs=docs_string)},
            {"role": "user", "content": question},
        ])
        return {"answer": getattr(msg, "text", None) or msg.content,
                "documents": res["hits"], "abstained": False,
                "best_cosine": res["best_cosine"], "best_bm25": res["best_bm25"],
                "retrieval_mode": mode}

    return rag_bot


def get_store(index_name: str = DEFAULT_INDEX) -> PineconeVectorStore:
    return PineconeVectorStore(index_name=index_name, dimension=EMBED_DIM)
