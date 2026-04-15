import fitz  # PyMuPDF


# reads the pdf and breaks it into small pieces of text
def get_text_chunks(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    full_text = ""
    for page in doc:
        full_text += page.get_text()
    doc.close()

    # smaller chunks = more precise retrieval
    chunk_size = 300
    overlap = 80
    chunks = []
    start = 0

    while start < len(full_text):
        chunk = full_text[start : start + chunk_size].strip()
        if len(chunk) > 15:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks
