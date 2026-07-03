from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Splits text into overlapping chunks by character count.
    Overlap preserves context across chunk boundaries.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_len:
            break
        start = end - overlap

    return chunks


def chunk_document(pages, source_name):
    """
    pages: [{"page": int, "text": str}, ...]
    Returns: [{"text": str, "source": str, "page": int, "chunk_id": int}, ...]
    """
    all_chunks = []
    chunk_id = 0
    for page_data in pages:
        page_chunks = chunk_text(page_data["text"])
        for c in page_chunks:
            all_chunks.append({
                "text": c,
                "source": source_name,
                "page": page_data["page"],
                "chunk_id": chunk_id
            })
            chunk_id += 1
    return all_chunks
