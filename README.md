# Chat With Your Documents — RAG Application (Codomax Module 04)

A Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, and the **Google Gemini API** (`google-genai`) to reduce LLM hallucinations by grounding answers strictly in uploaded documents.

## Architecture Pipeline
`Document (PDF/TXT)` → `Text Chunking (with overlap)` → `Embeddings (gemini-embedding-001)` → `In-Memory Vector Store (NumPy)` → `Cosine Similarity Retrieval (Top-K)` → `LLM (gemini-3.5-flash-lite)` → `Grounded Answer`

## Features
- Upload **PDF** or **TXT** documents
- Configurable **chunk size**, **overlap**, and **Top-K retrieval**
- Semantic vector search using **Gemini Embeddings (`gemini-embedding-001`)** and **cosine similarity**
- Grounded Q&A with prompt constraints to reduce hallucinations
- Expandable **Retrieved Source Chunks** view with similarity scores

## Run Locally
```bash
pip install -r requirements.txt
set GEMINI_API_KEY=your_api_key_here
streamlit run app.py
```
