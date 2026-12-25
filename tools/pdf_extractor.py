"""
tools/pdf_extractor.py — PyMuPDF Page-by-Page Text Extractor (Owned by Member 2)

Extracts text page-by-page from uploaded PDF bytes (for Streamlit `app.py`)
or local PDF file paths, packaging each page into the exact `SourceRecord`
format defined in `state.py`. Wrapped in `try/except` so corrupt, encrypted,
or unreadable PDFs never crash AgentForge.
"""

import os
from typing import List
import pymupdf

# Import the exact shared contract from state.py
from state import SourceRecord


def _clean_text(text: str, max_chars: int = 1200) -> str:
    """
    Removes messy extra line breaks/spaces and trims very long pages so
    AI agents receive clean, readable text without hitting token limits.
    """
    if not text:
        return ""
    cleaned = " ".join(text.split())
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def _extract_pdf_date(doc: pymupdf.Document) -> str:
    """
    Reads the PDF's creation date metadata (usually formatted like 'D:20251015...')
    and converts it into a clean 'YYYY-MM-DD' string, or 'Unknown' if missing.
    """
    try:
        raw_date = (doc.metadata or {}).get("creationDate", "") or ""
        if raw_date.startswith("D:") and len(raw_date) >= 10:
            yyyy = raw_date[2:6]
            mm = raw_date[6:8]
            dd = raw_date[8:10]
            if yyyy.isdigit() and mm.isdigit() and dd.isdigit():
                return f"{yyyy}-{mm}-{dd}"
    except Exception:
        pass
    return "Unknown"


def _extract_pages_from_doc(
    doc: pymupdf.Document,
    filename: str,
    doc_index: int = 1,
    max_pages: int = 15,
) -> List[SourceRecord]:
    """
    Internal helper: loops through each page of an open PyMuPDF document
    and builds one `SourceRecord` per readable page.
    """
    records: List[SourceRecord] = []
    pub_date = _extract_pdf_date(doc)
    total_pages = min(len(doc), max_pages)

    for page_idx in range(total_pages):
        page_num = page_idx + 1  # Humans count pages starting at 1, not 0
        try:
            raw_text = doc[page_idx].get_text("text")
            snippet = _clean_text(raw_text)

            # Skip blank or image-only pages that have almost no selectable text
            if len(snippet) < 20:
                continue

            record: SourceRecord = {
                "id": f"PDF{doc_index}-P{page_num}",
                "title": f"{filename} (Page {page_num})",
                "url_or_file": f"{filename} — Page {page_num}",
                "snippet": snippet,
                "date": pub_date,
            }
            records.append(record)
        except Exception as page_err:
            print(f"[pdf_extractor] Skipping unreadable page {page_num} of '{filename}': {page_err}")
            continue

    return records


def extract_pdf_from_bytes(
    pdf_bytes: bytes,
    filename: str = "uploaded.pdf",
    doc_index: int = 1,
    max_pages: int = 15,
) -> List[SourceRecord]:
    """
    Extracts text page-by-page from raw PDF bytes.
    Used directly by Streamlit's `st.file_uploader` inside `app.py`.
    """
    if not pdf_bytes:
        print(f"[pdf_extractor] Warning: '{filename}' is empty. Returning [].")
        return []

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            if doc.is_encrypted:
                print(f"[pdf_extractor] Warning: '{filename}' is password-protected. Skipping.")
                return []
            return _extract_pages_from_doc(doc, filename, doc_index=doc_index, max_pages=max_pages)
    except Exception as error:
        # Never crash the app on a broken or fake PDF
        print(f"[pdf_extractor] Fallback triggered for '{filename}': {error}")
        return []


def extract_pdf_from_path(
    file_path: str,
    doc_index: int = 1,
    max_pages: int = 15,
) -> List[SourceRecord]:
    """
    Extracts text page-by-page from a local PDF saved on your computer.
    Great for quick terminal testing or loading local sample reports.
    """
    if not file_path or not os.path.exists(file_path):
        print(f"[pdf_extractor] Warning: File not found at '{file_path}'. Returning [].")
        return []

    filename = os.path.basename(file_path)
    try:
        with pymupdf.open(file_path) as doc:
            if doc.is_encrypted:
                print(f"[pdf_extractor] Warning: '{filename}' is password-protected. Skipping.")
                return []
            return _extract_pages_from_doc(doc, filename, doc_index=doc_index, max_pages=max_pages)
    except Exception as error:
        print(f"[pdf_extractor] Fallback triggered for '{filename}': {error}")
        return []


# --- Built-In Self-Test (creates a tiny 2-page sample PDF in memory to test!) ---
if __name__ == "__main__":
    print("--- Test 1: Page-by-Page Extraction (In-Memory Sample PDF) ---")
    sample_doc = pymupdf.open()
    p1 = sample_doc.new_page()
    p1.insert_text(
        (72, 72),
        "India Solar Capacity Brief (2025)\n"
        "Page 1 Summary: Cumulative installed solar power crossed 105 GW in Q3 2025.",
    )
    p2 = sample_doc.new_page()
    p2.insert_text(
        (72, 72),
        "Cost Comparison Table\n"
        "Page 2 Summary: Utility-scale solar LCOE averaged INR 2.60/kWh vs wind at INR 3.30/kWh.",
    )
    sample_bytes = sample_doc.tobytes()
    sample_doc.close()

    extracted = extract_pdf_from_bytes(sample_bytes, filename="MNRE_Brief_2025.pdf", doc_index=1)
    print(f"Extracted {len(extracted)} pages:\n")
    for s in extracted:
        print(f"[{s['id']}] {s['title']}")
        print(f"     File:    {s['url_or_file']}")
        print(f"     Snippet: {s['snippet']}\n")

    print("--- Test 2: Corrupt PDF Fallback Check ---")
    broken_result = extract_pdf_from_bytes(b"this is definitely not a real pdf", filename="corrupt.pdf")
    print("Corrupt PDF returned:", broken_result, "(Expected: [])")