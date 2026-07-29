# Notebooks

All project notebooks live here. They run from `drkrag/notebooks/` but operate on the
project root (`drkrag/`) one level up.

## The bootstrap convention (cell 0)

Every notebook starts with a **bootstrap cell** — run it first. It:

1. Finds `PROJECT_ROOT` = the nearest parent folder containing `src/` (i.e. `drkrag/`).
2. Adds `PROJECT_ROOT` to `sys.path` so `from src import …` and `from utils.… import …` resolve.
3. `os.chdir(PROJECT_ROOT)` so relative paths, caches, and the on-disk Chroma store resolve
   exactly as they did when the notebooks lived at the project root.
4. Loads `.env` from `PROJECT_ROOT / ".env"`.

```python
import os, sys
from pathlib import Path
PROJECT_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src').is_dir()),
                    Path.cwd().parent)
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / '.env')
```

After that, reference project files via `PROJECT_ROOT` (e.g. `PROJECT_ROOT / "pdfs"`) rather
than hardcoded absolute paths.

## Project layout

```
drkrag/
├── notebooks/          <- you are here
├── src/                <- process_all_pdfs, EmbeddingManager, VectorStore (importable)
├── utils/              <- pdf_parallel_utils (parallel PyMuPDF loader, importable)
├── pdfs/               <- source PDFs
├── data/               <- Chroma vector store + PDF caches (auto-created)
├── .env                <- API keys (gitignored)
└── requirements.txt
```

## Prerequisites

- Install deps into the venv: `pip install -r ../requirements.txt` (includes `langgraph`).
- **`.env`** at the project root with the keys you use (`MISTRAL_API_KEY`, `GOOGLE_API_KEY`,
  `LANGSMITH_API_KEY`, `GROQ_API_KEY`, …). Never commit it.
- **Ollama** running (`http://localhost:11434`) with the models pulled:
  `ollama pull qwen2.5:14b` and `ollama pull llama3.1:8b`.

## The notebooks

| Notebook | What it does |
|---|---|
| `rag_evaluation.ipynb` | Main RAG eval harness — compares generators with LLM-as-judge metrics via LangSmith. |
| `agentic_rag.ipynb` | Self-correcting agentic RAG (LangGraph) + head-to-head vs the linear pipeline. See [`agentic_rag_security.md`](agentic_rag_security.md). |
| `notebook_parallelized.ipynb` | Parallel PDF loading with PyMuPDF via `utils.pdf_parallel_utils` (ProcessPoolExecutor). |
| `notebook.ipynb` | Earlier single-process PDF loading / experimentation. |
| `rag_semantic_extended.ipynb` | Extended semantic-chunking experiments. |
| `simple_example_loaders.ipynb` | Minimal loader examples. |

> **Tip:** always run the bootstrap cell before the rest, and run cells top-to-bottom so
> `PROJECT_ROOT` (and any models/clients) exist before later cells use them.
