import streamlit as st
import tempfile

from backend.pdf_loader import load_pdf_text
from backend.chunker import chunk_text
from backend.embeddings import VectorStore
from backend.llm import generate_answer
from backend.summarizer import summarize_section
from backend.reviewer import reviewer_feedback
from backend.equations import explain_equation

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Research Paper Explainer",
    layout="wide"
)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📘 AI Research Paper Assistant")
st.sidebar.markdown("""
**What this app does**
- 📄 Analyze research PDFs  
- ❓ Q&A with citations  
- 🧠 Section-wise summaries  
- 🧑‍⚖️ AI reviewer feedback  
- 📐 Equation explanation  

Built using **RAG + LLMs**
""")

# ---------------- MAIN UI ----------------
st.title("AI Research Paper Explainer 📄")

uploaded_file = st.file_uploader(
    "Upload a research paper PDF",
    type=["pdf"]
)

# --------- USER GUIDANCE WHEN NO PDF ----------
if uploaded_file is None:
    st.info("⬆️ Upload a PDF to start analyzing the research paper.")
    st.stop()

# ---------------- PDF PROCESSING ----------------
with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
    tmp_file.write(uploaded_file.read())
    pdf_path = tmp_file.name

st.info("Extracting text from PDF...")
extracted_text = load_pdf_text(pdf_path)
st.success("Text extracted successfully!")

st.info("Chunking text...")
chunks = chunk_text(extracted_text)
st.success(f"Created {len(chunks)} chunks")

st.info("Building vector database (embeddings)...")
vector_store = VectorStore()
vector_store.build_index(chunks)
st.success("Vector database ready!")

st.divider()

# ================= Q&A =================
st.subheader("❓ Ask a Question About the Paper")
user_query = st.text_input("Enter your question")

if user_query:
    st.info("Retrieving relevant sections...")
    retrieved_chunks = vector_store.search(user_query, top_k=5)

    st.info("Generating answer...")
    final_answer = generate_answer(retrieved_chunks, user_query)

    st.markdown("## 📌 Final Answer")
    st.markdown(final_answer)

    with st.expander("Show retrieved context"):
        for c in retrieved_chunks:
            st.markdown(f"### {c['source']}")
            st.text(c["text"][:800])

st.divider()

# ================= SECTION SUMMARY =================
st.subheader("🧠 Section-wise Summary")
st.markdown("Choose a section to summarize:")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Abstract"):
        st.write(summarize_section(chunks, "Abstract"))

with col2:
    if st.button("Methods"):
        st.write(summarize_section(chunks, "Methods"))

with col3:
    if st.button("Results"):
        st.write(summarize_section(chunks, "Results"))

st.divider()

# ================= REVIEWER MODE =================
st.subheader("🧑‍⚖️ AI Reviewer Mode")

review_option = st.selectbox(
    "Select review aspect",
    ["strengths", "weaknesses", "limitations", "future_work"]
)

if st.button("Generate Review"):
    st.info("Analyzing paper like a reviewer...")
    st.write(reviewer_feedback(chunks, review_option))

st.divider()

# ================= EQUATION EXPLAINER =================
st.subheader("📐 Explain an Equation")

equation_input = st.text_area(
    "Paste an equation or mathematical expression from the paper"
)

if st.button("Explain Equation"):
    if equation_input.strip():
        st.info("Explaining equation...")
        st.write(explain_equation(chunks, equation_input))
    else:
        st.warning("Please paste an equation first.")
