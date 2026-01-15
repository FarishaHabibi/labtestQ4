import streamlit as st
from PyPDF2 import PdfReader
import nltk
import os
from nltk.tokenize import sent_tokenize

# =========================
# OPTION 3: Force NLTK data folder in project
# =========================
NLTK_DIR = os.path.join(os.getcwd(), "nltk_data")
os.makedirs(NLTK_DIR, exist_ok=True)

# Add this folder to NLTK search path
if NLTK_DIR not in nltk.data.path:
    nltk.data.path.append(NLTK_DIR)

# Download required tokenizer resources into project folder
nltk.download("punkt", download_dir=NLTK_DIR, quiet=True)
nltk.download("punkt_tab", download_dir=NLTK_DIR, quiet=True)

# =========================
# STREAMLIT UI
# =========================
st.title("Question 4 - PDF Text Chunking (NLTK Sentence Tokenizer)")

pdf_file = st.file_uploader("Upload a PDF", type=["pdf"])

if pdf_file is not None:
    # Step 1 & 2: Extract text from PDF
    reader = PdfReader(pdf_file)
    full_text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + "\n"

    st.subheader("Extracted Text Preview")
    if full_text.strip():
        st.write(full_text[:800])
    else:
        st.warning("Text extraction failed (PDF mungkin scanned image). Cuba PDF lain.")

    # Step 3: Split into sentences
    sentences = sent_tokenize(full_text)

    st.subheader("Sentence Info")
    st.write("Total sentences found:", len(sentences))

    # Step 4: Display sentence index 58 to 68
    start_idx = 58
    end_idx = 68

    st.subheader("Sentences (Index 58 to 68)")
    if len(sentences) > end_idx:
        for i in range(start_idx, end_idx + 1):
            st.write(f"**[{i}]** {sentences[i]}")
    else:
        st.warning("Tak cukup ayat sampai index 68. Cuba PDF yang lebih panjang.")

    # Step 5: Semantic sentence chunking (beginner: each sentence is a chunk)
    st.subheader("Semantic Sentence Chunks (58 to 68)")
    if len(sentences) > end_idx:
        chunks = sentences[start_idx:end_idx + 1]
        for j, c in enumerate(chunks, start=1):
            st.write(f"Chunk {j}: {c}")
