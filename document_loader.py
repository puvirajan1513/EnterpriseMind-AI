import pymupdf


def extract_pdf(file_bytes):
    """Extract non-empty page text from PDF bytes, with one-based page numbers."""
    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")

    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ValueError("The uploaded file is not a readable PDF.") from error

    pages = []
    try:
        if document.needs_pass:
            raise ValueError("This PDF is password protected.")
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_number, "text": text})
    finally:
        document.close()

    return pages


def chunk_pages(pages, chunk_size=900, overlap=150):
    """Split each page's text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []
    step = chunk_size - overlap
    for page in pages:
        text = page.get("text", "").strip()
        if not text:
            continue
        for start in range(0, len(text), step):
            chunk = text[start : start + chunk_size].strip()
            if chunk:
                chunks.append({"page": page["page"], "text": chunk})
            if start + chunk_size >= len(text):
                break
    return chunks
