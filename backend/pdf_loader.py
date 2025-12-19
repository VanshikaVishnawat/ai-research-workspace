from pypdf import PdfReader

def load_pdf_text(pdf_path: str) -> str:
    """
    Reads a PDF file and returns all extracted text as a single string.
    """
    reader = PdfReader(pdf_path)
    all_text = []

    for page_num, page in enumerate(reader.pages):
        try:
            text = page.extract_text()
            if text:
                all_text.append(text)
        except Exception as e:
            print(f"Error reading page {page_num}: {e}")

    return "\n".join(all_text)
