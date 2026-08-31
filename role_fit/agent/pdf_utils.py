"""
Small utility for extracting text from an uploaded PDF.

Kept separate from app.py so the extraction logic is easy to test or swap
out later (e.g. for OCR support) without touching the UI code.
"""

from pypdf import PdfReader


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Takes a Streamlit UploadedFile object (from st.file_uploader) and returns
    its extracted text as a single string.

    Returns an empty string if extraction fails or the PDF has no
    selectable text (e.g. it's a scanned image with no OCR layer).
    """
    try:
        reader = PdfReader(uploaded_file)
        pages_text = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages_text.append(page_text)
        return "\n".join(pages_text).strip()
    except Exception as e:
        raise RuntimeError(f"Could not read PDF: {e}")
