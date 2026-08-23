# RAG_hybrid.ipynb — improvements to review after the 21 Aug 2026 run

Scope: **this notebook only**. `RAG_hybrid.ipynb` retrieves from Pinecone plus an in-memory
BM25 index, and imports no guardrails — anything concerning ChromaDB, the ingest screen, or the
agentic graph belongs to `agentic_rag.ipynb` and is deliberately not listed here.

Written mid-run, from evidence gathered while migrating this notebook's vector store to Pinecone
and executing it end to end. Items are ordered by what they buy you, not by effort. Each states
**what**, **why (with evidence)**, and **how**. Verify against the LangSmith results before
acting — several are judgement calls, and one is listed as explicitly *not* worth doing.

Dataset: `Neurology RAG Eval Comparison5` (10 examples)
LangSmith: https://smith.langchain.com/o/bd470e00-1cf2-461b-a459-0e215d334857/datasets/f7de3047-9197-4fee-9361-a4a7eae0357d

---

## 0. Baselines measured during this run

| Fact | Value |
| --- | --- |
| Corpus | 30,603 vectors, 1000/200 chunking |
| Vector index | Pinecone serverless, cosine, `aws us-east-1`, free Starter tier |
| Keyword index | `bm25s` lucene, k1=1.5, b=0.75, in-memory, rebuilt each kernel start |
| Fusion | RRF, `rrf_k=60`, `candidate_k=20` per arm, returns top 6 |
| Generation time, cloud model | ~3 min for 10 questions |
| Judging time, local `gemma4:12b` | ~60 min for 40 calls (~90 s/call) |
| Wall clock per cell-11 experiment | ~68 min |
| Model swaps per experiment | **1**, not per-question — see item 1 |
| Token counts in LangSmith | captured for all providers incl. Ollama |
| Cost in LangSmith | Mistral only — see item 5 |

---

## 1. Batch cell 11 the way cell 13 already does

**What:** Run cell 11's three generator experiments with no `evaluators` argument, then judge all
three with `evaluate_existing` after a single `unload_ollama_model()`.

**Why:** I initially believed cell 11 thrashed — alternating generate and judge per question,
~20 model swaps per experiment. **That was wrong, and this run's data disproved it.** In
`gen-gemini-flash-latest` the 10 generations ran back-to-back with *zero* gaps (T1 ends 04:52:50,
T2 starts 04:52:50, through T10 at 04:55:20), with all judging afterwards. `client.evaluate`
already batches every target before running any evaluator.

The real cost is therefore **one swap per experiment, three per run** — worth removing, but an
optimisation rather than a rescue. The larger benefit is that judging becomes independently
re-runnable: a judge failure would no longer cost you the generations.

**Also:** set an explicit `keep_alive` on the Ollama chat models so the resident model is not
evicted during idle gaps between experiments.

---

## 2. Drop `retrieval_relevance` from the judge set — or sample it

**What:** Remove `retrieval_relevance` from `evaluators`, or run it on a subset.

**Why:** The notebook's own comment says it is "deliberately lenient, so expect it near 1.0 for
every mode." A metric returning 1.0 for every arm cannot distinguish the three retrieval modes,
which is the entire question cell 13 exists to answer. At ~90 s per judge call that is 10 calls
per experiment, ~15 minutes each, **~90 minutes across the six** spent confirming a known answer.

**Verify first:** check this run's results. If it reads 1.0 across `vector`, `keyword`, and
`hybrid`, cut it. If it moved at all, keep it — that would make it the most interesting metric
in the sweep, not the least.

**Payoff:** ~25% off total judging time, the dominant cost of every run.

---

## 3. Add a retrieval-only evaluation (biggest architectural win)

**What:** A metric scoring retrieval without invoking a generator or judge — recall@k against
known-good chunks per question, or MRR.

**Why:** Currently the only way to learn anything about retrieval is a full generate + judge
cycle costing ~68 minutes. That makes `rrf_k`, `candidate_k`, chunk size, and the
`hybrid_weighted` alpha effectively untunable — you cannot sweep a parameter when each sample
costs an hour. A retrieval-only metric runs in **seconds**, because both arms are already fast:
one Pinecone query plus one BM25 lookup per question.

**How:** Extend the dataset with the source chunk(s) that actually answer each question, then
score retrieval directly. Keep the LLM judge for end-to-end answer quality, but stop using it as
the only instrument for measuring retrieval.

**Payoff:** turns retrieval tuning from an overnight job into an interactive one, and finally
makes `hybrid_weighted` testable — it is implemented in cell 3 but has never been evaluated.

---

## 4. Grow the dataset beyond 10 examples

**What:** Expand `Neurology RAG Eval Comparison5` toward ~50 questions.

**Why:** The notebook already warns that at 10 examples resolution is 0.1 — one flipped question
moves any metric a full step, so only gaps ≥0.2 mean anything. Across four metrics and six
experiments, most differences this run produces will sit inside the noise floor and will not
support a decision.

**Sequence it after items 2 and 3** — judging cost scales linearly with examples, and judging is
already the bottleneck.

**Bias new questions toward rare clinical tokens** (drug names, gene symbols, eponymous criteria).
That is where the two arms disagree and where hybrid either earns its place or does not. The
smoke test showed `tofersen SOD1` scoring only 0.284 on the vector arm while BM25 returned
confident literal matches; more cases like that will actually discriminate between modes.

---

## 5. Make cost visible for the cloud generators

**What:** Pin `gemini-flash-latest` to a concrete version string in cell 6.

**Why:** LangSmith resolves cost from a model-name price map. `ChatMistralAI` reports
`total_cost=0.00029235`; `ChatGoogleGenerativeAI` reports `None` despite being a paid API, most
likely because `-latest` is an alias with no matching price entry. Token counts arrive correctly
either way.

**Note:** Ollama runs will always show `cost=None` — correct, not a gap. Since local models make
most of this run's ~300 calls, dollar cost will never be the useful number here; wall-clock time
is.

---

## 6. Pinecone re-indexing strategy

**What:** Make embedding cost proportional to what changed, and stop orphaned vectors
accumulating.

**Why:** Cell 3 re-embeds all 30,603 chunks on every run and leans on idempotent upsert to absorb
the duplication. Affordable at this size, but it pays full embedding cost to regenerate vectors
byte-identical to the stored ones. The real defect is deletion: ids are content hashes, so an
**edited** chunk mints a new id while the old vector stays in the index forever, still
retrievable.

Note this asymmetry is specific to the vector arm. BM25 is rebuilt from `chunks` in about a
second with no inference and no network, so rebuilding is its cheapest correctness guarantee —
it cannot drift. The vector side has no such luxury.

**How:**
1. **Diff before embedding** — fetch the id set from the index, embed only absent hashes.
2. **Version by namespace** — write generation N+1 to a fresh Pinecone namespace, verify, flip
   reads, drop the old. Atomic cutover, instant rollback.
3. **Sweep orphans** — after ingest, delete ids present in the index but absent from the current
   chunk set. This is what stops edited or re-chunked content lingering.

**Explicitly NOT doing:** a corpus manifest recording chunk params to detect a stale-chunking
mismatch. Per your call — the corpus has been re-indexed at 1000/200 and both arms build from
the same chunk list, so the mismatch it guarded against cannot currently occur.

---

## 7. Smaller items

- **`_vector_search` over-fetch loop (cell 3).** The x5 widening was written to survive a store
  holding ~20 duplicate copies of each chunk. The Pinecone index is clean and deduped, so the
  loop should now exit on the first pass every time. Confirm, then consider simplifying — but
  keep the `content_key` dedup itself, which still does real work across textbooks.
- **Sorting is load-bearing.** `PineconeVectorStore.query()` sorts matches by score descending
  rather than trusting response order, because Pinecone serverless was observed returning them
  unsorted (a 3-vector index came back 0.69, 0.23, 0.42). Callers turn position into `rank` and
  RRF fuses on rank alone, so removing that sort would silently corrupt hybrid results while
  every individual score still looked correct. Do not "simplify" it away.
- **`LANGSMITH_PROJECT` is unset**, so ad-hoc traces outside `client.evaluate` land in `default`.
- **Judge choice is load-bearing.** Scores from `gemma4:12b` are not comparable to the older
  `llama3.1:8b` sweep. The `-gemma4judge` experiment prefix encodes this — keep that convention
  for any future judge change.

---

## Verification checklist for when the run lands

- [ ] All six experiments show 10/10 answers (cell 13 raises on incomplete phase 1; cell 11 does not).
- [ ] `retrieval_relevance` — did it move across the three retrieval modes, or sit at 1.0? Decides item 2.
- [ ] Per-example detail on rare-token questions (tofersen/SOD1, El Escorial, physostigmine):
      does `hybrid` beat `vector` specifically there, as the smoke test predicts?
- [ ] `hybrid` vs `keyword` — is fusion adding anything over BM25 alone on this dataset?
- [ ] Compare against the `retr-*-gemma4judge` experiments from 2026-08-17, which ran the same
      three modes before the Pinecone migration. Caveat: that store held 30,478 chunks against
      Pinecone's 30,603, so treat it as indicative rather than controlled.
- [ ] Any gap <0.2 — record it as noise, not a result.
