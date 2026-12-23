import os
import numpy as np
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

st.set_page_config(page_title="Chat With Your Documents (RAG)", page_icon="📄", layout="centered")
st.title("📄 Chat With Your Documents (RAG)")
st.caption("Pipeline: Document → Chunking → Embeddings → Vector Store → Retrieval → LLM → Answer | Codomax Module 04")

# Load API key from Streamlit Secrets or environment variable
api_key = st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY not found. Add it to Streamlit Secrets or your environment variables.")
    st.stop()

client = genai.Client(api_key=api_key)
EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"


def extract_text(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    vectors = []
    for t in texts:
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=t,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.append(res.embeddings[0].values)
    return np.array(vectors, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return a_norm @ b_norm


def retrieve_top_k(query: str, chunks: list[str], embeddings: np.ndarray, k: int = 3):
    q_vec = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
    scores = cosine_similarity(embeddings, q_vec)
    top_idx = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top_idx]


# Session state initialization
for key, default in [("chunks", []), ("embeddings", None), ("messages", []), ("doc_name", "")]:
    if key not in st.session_state:
        st.session_state[key] = default

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ RAG Settings")
    uploaded_file = st.file_uploader("Upload a PDF or TXT document", type=["pdf", "txt"])
    chunk_size = st.slider("Chunk Size (characters)", 400, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk Overlap", 50, 300, 150, 25)
    top_k = st.slider("Top-K Retrieved Chunks", 1, 5, 3)

    if uploaded_file and st.button("Process & Index Document"):
        with st.spinner("Extracting, chunking & generating embeddings..."):
            raw_text = extract_text(uploaded_file)
            chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=chunk_overlap)
            if not chunks:
                st.warning("No readable text found in this document.")
            else:
                st.session_state.embeddings = embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")
                st.session_state.chunks = chunks
                st.session_state.doc_name = uploaded_file.name
                st.session_state.messages = []
                st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}")

    if st.session_state.chunks:
        st.info(f"**Active Doc:** {st.session_state.doc_name}\n\n**Indexed Chunks:** {len(st.session_state.chunks)}")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your document..."):
    if not st.session_state.chunks or st.session_state.embeddings is None:
        st.warning("Please upload and process a document in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving relevant context & generating answer..."):
                results = retrieve_top_k(prompt, st.session_state.chunks, st.session_state.embeddings, k=top_k)
                context = "\n\n---\n\n".join(
                    [f"[Chunk {i+1} | Score: {score:.3f}]\n{text}" for i, (text, score) in enumerate(results)]
                )

                rag_prompt = f"""You are a helpful document Q&A assistant.
Answer the user's question strictly using the provided context below.
If the answer is not in the context, say "I could not find this in the uploaded document." to avoid hallucination.

Context:
{context}

Question: {prompt}
Answer:"""

                response = client.models.generate_content(
                    model=LLM_MODEL,
                    contents=rag_prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                answer = response.text or "No response generated."

            st.markdown(answer)
            with st.expander("View Retrieved Source Chunks"):
                for i, (text, score) in enumerate(results):
                    st.markdown(f"**Chunk {i+1}** (Cosine Similarity: `{score:.3f}`)")
                    st.write(text)

            st.session_state.messages.append({"role": "assistant", "content": answer})

        except Exception as e:
            st.error(f"Error: {e}")
