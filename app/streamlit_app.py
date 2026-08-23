"""Clinician-facing front end for the neurology RAG.

Deployment shape (Streamlit Community Cloud):
  * queries are embedded through the HF Inference API with BAAI/bge-m3 — the same model
    that built the index, so the 1024-d vectors match;
  * generation runs on a hosted model (Ollama is unreachable from a container);
  * the BM25 arm is rebuilt from text already stored in Pinecone metadata, so the
    licensed PDFs never have to ship with the app.

Every answer passes through src.guardrails.guard(), which is what that module was written
for: input-injection blocking and PII/size caps on the way in, then HTML sanitisation,
PII redaction, a non-diagnostic disclaimer and citations on the way out.
"""

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from langchain.chat_models import init_chat_model

from src.guardrails import guard, GuardrailConfig
from src.rag_pipeline import (
    MIN_COSINE, Retriever, build_bm25, get_embedder, get_store,
    load_chunks_from_pinecone, make_rag_bot,
)

GENERATOR = os.getenv("RAG_GENERATOR", "google_genai:gemini-flash-latest")

st.set_page_config(page_title="Neurology Reference Assistant", page_icon="🧠", layout="centered")


# ----------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Connecting to the index…")
def _store():
    return get_store()


@st.cache_resource(show_spinner="Loading the query embedder…")
def _embedder():
    return get_embedder()


@st.cache_resource(show_spinner="Rebuilding the keyword index (first run only)…")
def _bm25(enabled: bool):
    """BM25 needs the chunk text in memory; pull it back from Pinecone metadata.

    Cached as a resource so the ~21k-chunk rebuild happens once per container, not once
    per interaction. Returns None when disabled so the app degrades to vector-only
    instead of failing.
    """
    if not enabled:
        return None
    return build_bm25(load_chunks_from_pinecone(_store()))


@st.cache_resource(show_spinner="Starting the model…")
def _llm(model_id: str):
    return init_chat_model(model_id, temperature=0.0)


# ------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Retrieval")
    mode = st.selectbox(
        "Mode", ["hybrid", "vector", "keyword"], index=0,
        help=("hybrid fuses both arms by rank (RRF). vector is semantic similarity only. "
              "keyword is BM25 exact-term matching, which scored highest on correctness "
              "in evaluation."),
    )
    k = st.slider("Passages to use", 3, 10, 6,
                  help="How many retrieved chunks are placed in the model's prompt.")
    use_bm25 = st.toggle(
        "Enable keyword arm", value=True,
        help=("Rebuilds a BM25 index from the text stored in Pinecone. Adds about a "
              "minute on first load. Turn off for vector-only retrieval."),
    )
    st.divider()
    st.caption(
        f"**Answer floor:** cosine ≥ {MIN_COSINE:.2f}\n\n"
        "Questions whose best passage scores below this are declined rather than "
        "answered from weak evidence. Calibrated so in-corpus questions (min 0.573) sit "
        "above it and out-of-corpus ones (max 0.493) below."
    )
    st.caption(f"**Generator:** `{GENERATOR}`")


# ---------------------------------------------------------------------------- main
st.title("Neurology Reference Assistant")
st.caption(
    "Answers are drawn only from four indexed references — Bradley's *Neurology in "
    "Clinical Practice*, *Clinical Neurophysiology*, Harrison's *Neurology in Clinical "
    "Medicine*, and the *Handbook of Emergency Neurology*. Questions outside them are "
    "declined rather than guessed at."
)

question = st.text_area(
    "Clinical question",
    placeholder="e.g. What is the management of GBS if there is no improvement after IVIG?",
    height=90,
)
ask = st.button("Ask", type="primary", disabled=not question.strip())

if ask:
    try:
        retriever = Retriever(_store(), _embedder(), _bm25(use_bm25))
        bot = make_rag_bot(_llm(GENERATOR), retriever, mode=mode, k=k)
        safe_bot = guard(bot, GuardrailConfig())
        with st.spinner("Searching the references…"):
            result = safe_bot(question)
    except Exception as exc:  # surface the cause instead of a blank page
        st.error(f"Could not answer that: {exc}")
        st.stop()

    flags = (result.get("guardrails") or {})
    if flags.get("blocked"):
        st.warning("That request was blocked before reaching the model.")
        st.write(result["answer"])
        st.stop()

    if result.get("abstained"):
        st.info("**Not covered by the indexed references.**")
        st.write(result["answer"])
        st.caption(
            f"Best passage scored cosine {result['best_cosine']:.3f}, below the "
            f"{MIN_COSINE:.2f} answer floor — the closest text in the corpus was not "
            "similar enough to answer from."
        )
        st.stop()

    st.markdown(result["answer"])

    docs = result.get("documents") or []
    if docs:
        st.divider()
        st.subheader("Sources")
        for i, d in enumerate(docs, 1):
            meta = d.get("metadata") or {}
            src = meta.get("source_file", "unknown")
            page = meta.get("page", "?")
            bits = []
            if d.get("similarity") is not None:
                bits.append(f"cosine {d['similarity']:.3f}")
            if d.get("bm25_score") is not None:
                bits.append(f"BM25 {d['bm25_score']:.2f}")
            if d.get("fusion_score") is not None:
                bits.append(f"RRF {d['fusion_score']:.4f}")
            with st.expander(f"{i}. {src} · p.{page}  —  {' · '.join(bits)}"):
                st.write(d["content"])

        with st.popover("How to read these scores"):
            st.markdown(
                "- **cosine** — semantic closeness, 0–1, comparable across questions. "
                "Roughly 1.0 means near-identical meaning.\n"
                "- **BM25** — exact-term match strength. Unbounded and corpus-relative, "
                "so it is only comparable *within* this list, never between questions.\n"
                "- **RRF** — the fusion score used to order this list. Built from rank "
                "position, not relevance, so its absolute value carries no meaning; a "
                "passage found by both arms scores roughly double one found by one."
            )

st.divider()
st.caption(
    "⚕️ Decision support only — not a diagnosis, and not a substitute for clinical "
    "judgement or current local guidelines. Verify against the cited page before acting."
)
