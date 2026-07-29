"""Parallel PDF loading helpers using PyMuPDF (fitz).

Kept in a standalone module (not inline in the notebook) because
concurrent.futures.ProcessPoolExecutor on macOS uses the 'spawn' start
method, which needs to re-import worker functions by module+name in each
child process -- functions defined interactively in a notebook cell can't
be pickled that way.
"""
from pathlib import Path
from typing import List, Tuple

import fitz  # PyMuPDF
from langchain_core.documents import Document


def get_page_count(pdf_path: str) -> int:
    doc = fitz.open(pdf_path)
    try:
        return doc.page_count
    finally:
        doc.close()


def load_page_range(pdf_path: str, start_page: int, end_page: int) -> List[Document]:
    """Extract text for pages [start_page, end_page) of a PDF using PyMuPDF."""
    source_file = Path(pdf_path).name
    doc = fitz.open(pdf_path)
    try:
        total_pages = doc.page_count
        meta = doc.metadata or {}
        end_page = min(end_page, total_pages)
        documents = []
        for i in range(start_page, end_page):
            page = doc[i]
            documents.append(Document(
                page_content=page.get_text(),
                metadata={
                    "source": pdf_path,
                    "source_file": source_file,
                    "file_type": "pdf",
                    "page": i,
                    "total_pages": total_pages,
                    "title": meta.get("title", ""),
                    "producer": meta.get("producer", ""),
                    "creator": meta.get("creator", ""),
                }
            ))
        return documents
    finally:
        doc.close()


def build_page_range_tasks(pdf_files: List[Path], pages_per_chunk: int = 200) -> List[Tuple[str, int, int]]:
    """Split every PDF into (path, start, end) page-range tasks.

    Uniformly handles both across-file and within-file parallelism: a file
    smaller than pages_per_chunk becomes a single task, a huge file becomes
    several tasks that can run on different workers at the same time.
    """
    tasks = []
    for pdf_file in pdf_files:
        try:
            total_pages = get_page_count(str(pdf_file))
        except Exception as e:
            print(f"  ✗ Could not open {pdf_file.name}: {e}")
            continue
        for start in range(0, total_pages, pages_per_chunk):
            end = min(start + pages_per_chunk, total_pages)
            tasks.append((str(pdf_file), start, end))
    return tasks


def load_task(task: Tuple[str, int, int]) -> List[Document]:
    """Wrapper so ProcessPoolExecutor.map can call with a single tuple argument."""
    pdf_path, start, end = task
    try:
        return load_page_range(pdf_path, start, end)
    except Exception as e:
        print(f"  ✗ Error loading {Path(pdf_path).name} pages {start}-{end}: {e}")
        return []
