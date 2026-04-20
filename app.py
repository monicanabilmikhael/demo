import os
import textwrap
import numpy as np
import faiss
import streamlit as st

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# ── Page config ──
st.set_page_config(
    page_title="Knowledge Assistant",
    page_icon="📚",
    layout="centered",
)

# ── Custom CSS ──
st.markdown("""
<style>
    .main { max-width: 780px; }
    .stChatMessage { border-radius: 12px; }
    .source-box {
        background: #f0f4ff;
        border-left: 3px solid #4361ee;
        padding: 8px 12px;
        border-radius: 4px;
        font-size: 0.82em;
        color: #333;
        margin-top: 4px;
    }
    .badge {
        display: inline-block;
        background: #4361ee;
        color: white;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75em;
        margin-right: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
#  RAG PIPELINE  (your exact code from the notebook)
# ══════════════════════════════════════════════════════════

def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text from each page of a PDF with metadata."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": i + 1, "text": text.strip()})
    return pages


def chunk_text(pages: list[dict],
               chunk_size: int = 1000,
               overlap: int = 250) -> list[dict]:
    """Split page texts into overlapping chunks."""
    chunks = []
    chunk_id = 0

    for page_info in pages:
        text = page_info["text"]
        page_num = page_info["page"]
        start = 0

        while start < len(text):
            end = start + chunk_size

            if end < len(text):
                for sep in ["\n", ". ", "? ", "! "]:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep != -1:
                        end = start + last_sep + len(sep)
                        break

            chunk_content = text[start:end].strip()
            if chunk_content:
                chunks.append({
                    "id": chunk_id,
                    "text": chunk_content,
                    "page": page_num,
                    "char_start": start,
                })
                chunk_id += 1

            start = end - overlap
            if start < 0:
                start = 0
            if end >= len(text):
                break

    return chunks


class VectorStore:
    """Simple vector store using TF-IDF embeddings and FAISS index."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.texts = [c["text"] for c in chunks]

        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        tfidf_matrix = self.vectorizer.fit_transform(self.texts)

        self.embeddings = normalize(
            tfidf_matrix.toarray(), norm="l2"
        ).astype("float32")

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Retrieve the top-k most relevant chunks for a query."""
        query_vec = self.vectorizer.transform([query]).toarray().astype("float32")
        query_vec = normalize(query_vec, norm="l2")

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx == -1:
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(score)
            chunk["rank"] = rank + 1
            results.append(chunk)

        return results


SYSTEM_PROMPT = """You are a helpful Knowledge Assistant for this company.
Your job is to answer employee questions using ONLY the provided context from the
Employee Handbook. Follow these rules strictly:

1. Answer based ONLY on the context provided. Do NOT use outside knowledge.
2. If the context does not contain enough information, say:
   "I could not find this information in the Employee Handbook."
3. Be concise but thorough.
4. Always reference which page(s) your answer came from.
"""


def rag_query(question: str, vector_store: VectorStore, client, top_k: int = 5) -> dict:
    """Full RAG pipeline: Retrieve → Augment → Generate."""
    from google import genai

    retrieved_chunks = vector_store.search(question, top_k=top_k)

    context_parts = []
    for chunk in retrieved_chunks:
        context_parts.append(
            f"[Source: Page {chunk['page']} | "
            f"Relevance Score: {chunk['score']:.2f}]\n"
            f"{chunk['text']}"
        )
    context_string = "\n\n---\n\n".join(context_parts)

    user_message = f"""Context from the Employee Handbook:
---
{context_string}
---

Question: {question}

Please answer the question based only on the context above. Cite the page number(s)."""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_message,
        config=genai.types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=1024,
            temperature=0.3,
        ),
    )

    return {
        "question": question,
        "answer": response.text,
        "sources": retrieved_chunks,
        "model": "gemini-2.5-flash",
    }


# ══════════════════════════════════════════════════════════
#  STREAMLIT UI
# ══════════════════════════════════════════════════════════

st.title("📚 Knowledge Assistant")
st.caption("RAG-powered chatbot · Employee Handbook · TF-IDF + FAISS + Gemini")

# ── Sidebar: API key + PDF upload ──
with st.sidebar:
    st.header("⚙️ Setup")

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="AIza...",
        help="Get a free key at aistudio.google.com",
    )

    uploaded_pdf = st.file_uploader(
        "Upload Employee Handbook PDF",
        type=["pdf"],
        help="Defaults to the bundled handbook if none uploaded.",
    )

    st.divider()
    st.markdown("**Pipeline**")
    st.markdown("- PDF → chunks (1000 chars, 250 overlap)")
    st.markdown("- TF-IDF embeddings (5000 features)")
    st.markdown("- FAISS cosine similarity search")
    st.markdown("- Gemini 2.5 Flash generation")

    st.divider()
    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()

# ── Build / cache the vector store ──
@st.cache_resource(show_spinner="Building vector store...")
def build_vector_store(pdf_bytes: bytes | None):
    import tempfile
    if pdf_bytes:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(pdf_bytes)
            path = f.name
    else:
        path = os.path.join(os.path.dirname(__file__), "Employee_Handbook.pdf")

    pages = extract_text_from_pdf(path)
    chunks = chunk_text(pages, chunk_size=1000, overlap=250)
    return VectorStore(chunks), len(pages), len(chunks)


pdf_bytes = uploaded_pdf.read() if uploaded_pdf else None
vector_store, n_pages, n_chunks = build_vector_store(pdf_bytes)

with st.sidebar:
    st.success(f"✅ Indexed {n_pages} pages · {n_chunks} chunks")

# ── Initialise chat history ──
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Render existing messages ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📌 Source chunks used"):
                for src in msg["sources"]:
                    st.markdown(
                        f'<div class="source-box">'
                        f'<span class="badge">Page {src["page"]}</span>'
                        f'<span class="badge" style="background:#6c757d;">Score {src["score"]:.3f}</span>'
                        f'<br><br>{src["text"][:300]}{"..." if len(src["text"]) > 300 else ""}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# ── Suggested questions (shown only when chat is empty) ──
if not st.session_state.messages:
    st.markdown("##### 💡 Try asking:")
    cols = st.columns(3)
    suggestions = [
        "How many days of annual leave do I get?",
        "What are the remote work requirements?",
        "How do I submit an expense reimbursement?",
    ]
    for col, suggestion in zip(cols, suggestions):
        if col.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()

# ── Handle a suggested question click ──
if "pending_question" in st.session_state:
    prompt = st.session_state.pop("pending_question")
else:
    prompt = st.chat_input("Ask anything about the Employee Handbook...")

# ── Process new question ──
if prompt:
    if not api_key:
        st.warning("⚠️ Please enter your Gemini API key in the sidebar.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching handbook and generating answer..."):
            try:
                from google import genai
                client = genai.Client(api_key=api_key)
                result = rag_query(prompt, vector_store, client)

                st.markdown(result["answer"])

                with st.expander("📌 Source chunks used"):
                    for src in result["sources"]:
                        st.markdown(
                            f'<div class="source-box">'
                            f'<span class="badge">Page {src["page"]}</span>'
                            f'<span class="badge" style="background:#6c757d;">Score {src["score"]:.3f}</span>'
                            f'<br><br>{src["text"][:300]}{"..." if len(src["text"]) > 300 else ""}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })

            except Exception as e:
                err = f"❌ Error: {e}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
