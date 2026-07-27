# OmniSearch — RAG Pipeline

A retrieval augmented generation pipeline that lets you query PDFs, DOCX files, and web pages using natural language. Built with LangChain and Streamlit — no CrewAI, no multi-agent framework, no Docker.

Two stage retrieval (vector similarity + cross-encoder reranking) and a hallucination guardrail ensure answers are grounded in your documents, not fabricated.

## Features

- **Multi-source ingestion** — upload PDF/DOCX files or paste a URL. Adjustable chunk size and overlap sliders let you tune retrieval behavior.
- **Two-stage retrieval** — fast vector similarity search (top-10) followed by cross encoder reranking (top-4) for precise relevance scoring.
- **Hallucination guardrail** — a configurable cross encoder score threshold prevents the LLM from answering when no chunk meets the relevance bar.
- **Query rewriting** — follow-up questions like "what about its pricing?" are rewritten into standalone, context complete queries using chat history.
- **Source citations** — every answer shows an expandable sources panel with chunk text, source name, and side by side similarity vs. rerank scores.
- **Multi turn chat** — conversation history is preserved (last 10 turns) so you can ask follow ups naturally.

## Quick Start

### 1. Get a Free API Key

| Provider | Get it here | Model |
|----------|-------------|-------|
| Google Gemini | [Google AI Studio](https://aistudio.google.com/apikey) | `gemini-3.6-flash` |
| OpenRouter | [openrouter.ai/keys](https://openrouter.ai/keys) | `openrouter/free` |

No credit card required for Gemini. OpenRouter's free tier provides daily credits with no upfront payment.

### 2. Install

```bash
pip install -r requirements.txt
```

Optional packages for document loading (install only the formats you need):

```bash
pip install pypdf docx2txt beautifulsoup4 lxml
```

| Package | Required for |
|---------|-------------|
| `pypdf` | PDF files |
| `docx2txt` | DOCX (Word) files |
| `beautifulsoup4` + `lxml` | Web page URLs |

> [!NOTE]
> Embedding and reranking models run entirely on your machine via `sentence-transformers`. The first run downloads ~450 MB of model weights (cached locally afterward).

### 3. Run

```bash
streamlit run app.py
```

Enter your API key in the sidebar at runtime (password-masked input). The key lives only in `st.session_state` — never written to a `.env` file, never logged, never saved to disk.

## Architecture

The pipeline spans four files, each responsible for one phase of the RAG lifecycle.

```
ingest.py          retrieval.py        chain.py
┌──────────────┐   ┌───────────────┐   ┌──────────────────┐
│ LOAD         │   │ RETRIEVE      │   │ QUERY REWRITING  │
│   ↓          │   │   ↓           │   │   ↓              │
│ SPLIT        │   │ RERANK        │   │ CONTEXT ASSEMBLY │
│   ↓          │   │   ↓           │   │   ↓              │
│ EMBED        │   │ GUARDRAIL     │   │ LLM CALL         │
│   ↓          │   └───────────────┘   │   ↓              │
│ STORE        │                      │ CITATION MAPPING  │
└──────────────┘                      └──────────────────┘
                                              │
                                       app.py │
                                       ┌──────┴──────┐
                                       │  Streamlit   │
                                       │    UI        │
                                       └─────────────┘
```

### Phase I — Ingestion (`ingest.py`)

1. **LOAD** — LangChain source-specific loaders parse PDFs (`PyPDFLoader`), DOCX files (`Docx2txtLoader`), and web pages (`WebBaseLoader`) into `Document` objects with source metadata.
2. **SPLIT** — `RecursiveCharacterTextSplitter` breaks documents into chunks using configurable size and overlap sliders. Chunking is necessary because embeddings perform best on focused, single-topic passages.
3. **EMBED** — Each chunk is converted into a 384-dimensional vector using `all-MiniLM-L6-v2` (sentence-transformers). Semantically similar content maps to nearby points in vector space.
4. **STORE** — Vectors, original text, and metadata are persisted to disk via ChromaDB.

### Phase II — Retrieval (`retrieval.py`)

5. **RETRIEVE** — The query is embedded using the same model, and ChromaDB returns the top-10 nearest neighbors via cosine similarity. Fast broad recall — finds chunks on the right topic.
6. **RERANK** — A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) jointly scores each (query, chunk) pair. Unlike the bi-encoder, the cross-encoder reads both texts together with full attention, producing much finer-grained relevance scores. Top-4 chunks are kept.
7. **GUARDRAIL** — If the top chunk's rerank score falls below a user-adjustable threshold, the pipeline returns "I couldn't find this in the uploaded documents" instead of letting the LLM guess.

### Phase III — Answer Generation (`chain.py`)

8. **QUERY REWRITING** — The LLM rewrites ambiguous follow-up questions into standalone, context-complete form using recent chat history. Both original and rewritten queries are shown in the UI.
9. **CONTEXT ASSEMBLY** — The top reranked chunks are formatted into a prompt block with `[Source N]` labels for traceable citations.
10. **LLM CALL** — The LLM (Gemini or OpenRouter) generates an answer constrained to the provided context.
11. **CITATION MAPPING** — `[Source N]` references in the answer are linked back to their source chunks with metadata and both scores.

### UI (`app.py`)

Streamlit sidebar for configuration (provider, API key, file upload, chunk parameters, guardrail threshold) and main area for multi-turn chat with expandable source citations and scores.

## File Structure

```
├── app.py            Streamlit entry point — UI and pipeline orchestration
├── chain.py          LLM wrapper (Gemini / OpenRouter) + rewrite/assemble/call/cite
├── ingest.py         Document loading, chunking, embedding, and ChromaDB storage
├── retrieval.py      Vector similarity search, cross-encoder reranking, guardrail
├── requirements.txt  Dependency manifest (exactly 5 packages)
└── README.md         This file
```

## Design Decisions

- **No CrewAI / no multi-agent** — the pipeline is orchestrated with plain Python functions. No agent framework overhead.
- **5 packages only** — `langchain`, `langchain-community`, `chromadb`, `sentence-transformers`, `streamlit`. API calls use `requests` (standard-library-adjacent).
- **Two-stage retrieval** — vector similarity for fast recall, cross-encoder for precise ranking. Both run locally.
- **Hallucination guardrail** — a cross-encoder score threshold prevents the LLM from inventing answers when retrieval is weak.
- **Query rewriting** — the same LLM that answers questions also rewrites ambiguous follow-ups, keeping the retrieval focused.
- **No .env file** — the API key is entered at runtime in the sidebar and exists only in session state.

## Out of Scope

Hybrid BM25 search, web search fallback agent, RAGAS evaluation, authentication, multi user concurrency, and any GPU heavy or paid services are deliberately omitted to keep the project focused and dependency light.
