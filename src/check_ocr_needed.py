"""
Scan every PDF under pdfs/ and flag pages where PyMuPDF extracts little or no
text — a strong signal that page is a scanned image and needs OCR instead of
plain text extraction.

Usage:
    python check_ocr_needed.py
"""

import fitz  # PyMuPDF
from pathlib import Path

PDF_DIR = Path(__file__).parent / "pdfs"
MIN_CHARS_PER_PAGE = 50


def check_needs_ocr(pdf_path: Path, min_chars_per_page: int = MIN_CHARS_PER_PAGE):
    doc = fitz.open(pdf_path)
    suspect_pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if len(text) < min_chars_per_page:
            suspect_pages.append(i + 1)  # 1-indexed for readability
    page_count = doc.page_count
    doc.close()
    ratio = len(suspect_pages) / page_count if page_count else 0
    return suspect_pages, page_count, ratio


def main():
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found under {PDF_DIR}")
        return

    print(f"Scanning {len(pdf_files)} PDFs in {PDF_DIR}\n")

    for pdf_path in pdf_files:
        suspect_pages, page_count, ratio = check_needs_ocr(pdf_path)
        status = (
            "OK - text-based, no OCR needed" if ratio < 0.05 else
            "MOSTLY SCANNED - needs OCR" if ratio > 0.5 else
            "PARTIAL - some pages need OCR"
        )

        print(f"{pdf_path.name}")
        print(f"  Pages: {page_count} | Suspect: {len(suspect_pages)} ({ratio:.1%}) | {status}")
        if suspect_pages and ratio <= 0.5:
            preview = suspect_pages[:15]
            more = f" ... (+{len(suspect_pages) - 15} more)" if len(suspect_pages) > 15 else ""
            print(f"  Suspect page numbers: {preview}{more}")
        print()


if __name__ == "__main__":
    main()
