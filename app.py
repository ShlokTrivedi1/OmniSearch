"""
app.py — OmniSearch - RAG Pipeline (Streamlit UI)
===========================================
This is the entry point. Run it with:  streamlit run app.py

How the UI maps to the RAG pipeline:
  ┌─ Sidebar ─────────────────────────────────────────────────────┐
  │  1. LLM Provider dropdown + API key input                     │
  │     → builds the LLM object (stored in session_state)          │
  │  2. File uploader + URL input                                 │
  │     → triggers ingest.py: LOAD → SPLIT → EMBED → STORE        │
  │  3. Chunk size/overlap sliders                                │
  │     → passed to split_documents() at ingest time               │
  │  4. Guardrail threshold slider                                │
  │     → passed to check_guardrail() at query time                │
  │  5. "Clear Knowledge Base" button                             │
  │     → deletes ChromaDB directory + resets session state        │
  └────────────────────────────────────────────────────────────────┘
  ┌─ Main area ───────────────────────────────────────────────────┐
  │  1. Chat history display (multi-turn)                         │
  │  2. Chat input box                                            │
  │     → triggers chain.py:                                      │
  │       REWRITE → RETRIEVE → RERANK → GUARDRAIL →              │
  │       ASSEMBLE → CALL → CITE                                  │
  │  3. Answer display (or guardrail "not found" message)         │
  │  4. "Query Details" expander (original + rewritten)           │
  │  5. "Sources" expander (highlighted chunks + scores)          │
  └────────────────────────────────────────────────────────────────┘
"""

import gc
import os
import shutil
from pathlib import Path

import streamlit as st

from ingest import load_documents, split_documents, embed_and_store
from chain import LLM, run_pipeline

# ---------------------------------------------------------------------------
# PAGE SETUP — must be the very first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Smart Document Q&A", page_icon="📄", layout="wide")
st.title("OmniSearch - RAG Pipeline")

# ---------------------------------------------------------------------------
# SESSION STATE — survives every Streamlit rerun; cleared only on browser
# refresh or explicit "Clear" action. Never written to disk.
#
# We store:
#   messages      — chat history list of {"role", "content"} dicts (max 20)
#   vectorstore   — ChromaDB object (or None if no data ingested)
#   llm           — LLM wrapper instance (or None if no key entered)
#   ingested_sources — human-readable list of filenames/URLs ingested
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "ingested_sources" not in st.session_state:
    st.session_state.ingested_sources = []

PERSIST_DIR = "./chroma_db"

# On startup, try to reload a previously persisted ChromaDB so the knowledge
# base survives app restarts.
if st.session_state.vectorstore is None and os.path.isdir(PERSIST_DIR):
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_chroma import Chroma
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        st.session_state.vectorstore = Chroma(
            persist_directory=PERSIST_DIR, embedding_function=embeddings
        )
    except Exception:
        pass  # Corrupt or empty directory — will be overwritten on next ingest

# ============================================================================
# SIDEBAR — Configuration & Ingestion
# ============================================================================
with st.sidebar:
    st.header("⚙️ Configuration")

    # --- LLM PROVIDER + API KEY ---
    # The API key is typed into a password-masked input, stored in
    # st.session_state, and NEVER written to a .env file, log, or disk.
    # It lives for the duration of the browser session only.
    provider = st.selectbox("LLM Provider", ["Google Gemini", "OpenRouter"])

    api_key = st.text_input(
        "API Key",
        type="password",
        help=(
            "Your key lives only in this browser session — never saved to disk.\n\n"
            "  • Gemini: get a free key at https://aistudio.google.com/apikey\n"
            "  • OpenRouter: get a free key at https://openrouter.ai/keys"
        ),
    )

    if api_key:
        model_map = {
            "Google Gemini": "gemini-3.6-flash",
            "OpenRouter": "openrouter/free",
        }
        st.session_state.llm = LLM(
            provider="gemini" if provider == "Google Gemini" else "openrouter",
            api_key=api_key,
            model=model_map[provider],
        )
        st.success(f"LLM ready: {model_map[provider]}")

    st.divider()

    # --- DOCUMENT INGESTION ---
    st.subheader("📂 Add Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )

    url = st.text_input("Or paste a URL to ingest")

    # Chunking parameters — adjustable sliders so users can experiment with
    # how chunk size and overlap affect retrieval quality in real time
    # (re-ingest is needed after changing these).
    chunk_size = st.slider(
        "Chunk Size",
        min_value=200, max_value=2000, value=1000, step=100,
        help="Characters per chunk. Larger = more context but less precise retrieval.",
    )
    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=0, max_value=500, value=200, step=50,
        help="Overlap between adjacent chunks. Prevents context loss at boundaries.",
    )

    # --- INGEST BUTTON ---
    # Clicking this triggers the full LOAD → SPLIT → EMBED → STORE pipeline.
    # Progress spinners give the user visibility into each phase.
    if st.button("📥 Ingest", use_container_width=True):
        if not (uploaded_files or url):
            st.error("Please upload files or enter a URL first.")
        else:
            try:
                with st.spinner("LOADING documents..."):
                    docs = load_documents(uploaded_files, url)
                if not docs:
                    st.warning("No documents could be loaded. Check file types and URLs.")
                else:
                    with st.spinner(f"SPLITTING {len(docs)} document(s) into chunks..."):
                        chunks = split_documents(docs, chunk_size, chunk_overlap)
                    with st.spinner(f"EMBEDDING {len(chunks)} chunks → STORING in ChromaDB..."):
                        st.session_state.vectorstore = embed_and_store(chunks, PERSIST_DIR)
                    for doc in docs:
                        src = doc.metadata.get("source", "Unknown")
                        if src not in st.session_state.ingested_sources:
                            st.session_state.ingested_sources.append(src)
                    st.success(f"✅ Ingested {len(chunks)} chunks from {len(docs)} document(s).")
            except ImportError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.divider()

    # --- GUARDRAIL THRESHOLD ---
    # Controls how strictly the cross-encoder score must meet the bar before
    # the LLM is allowed to answer. Adjusted in real time — no re-ingest needed.
    guardrail_threshold = st.slider(
        "Guardrail Threshold",
        min_value=0.0, max_value=1.0, value=0.3, step=0.05,
        help=(
            "Low = more answers but higher hallucination risk. "
            "High = fewer, safer answers. "
            "The score is the top cross-encoder relevance (0-1)."
        ),
    )

    st.divider()

    # --- INGESTED SOURCES LIST + CLEAR BUTTON ---
    if st.session_state.ingested_sources:
        st.subheader("📚 Ingested Sources")
        for src in st.session_state.ingested_sources:
            st.caption(f"- {src}")

        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.ingested_sources = []
            st.session_state.messages = []
            gc.collect()
            if os.path.isdir(PERSIST_DIR):
                shutil.rmtree(PERSIST_DIR)
            st.success("Knowledge base cleared.")

# ============================================================================
# MAIN AREA — Chat Interface
# ============================================================================

# Guard: no LLM configured
if not api_key:
    st.info("👈 Enter your API key in the sidebar to begin.")
    st.stop()

# Guard: no documents ingested
if st.session_state.vectorstore is None:
    st.info("👈 Upload documents in the sidebar and click **Ingest** to build your knowledge base.")
    st.stop()

# ---------------------------------------------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# CHAT INPUT — triggers the full RAG pipeline
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask a question about your documents..."):
    # Append user message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # ---- PIPELINE EXECUTION ----
    # Each call runs: REWRITE → RETRIEVE → RERANK → GUARDRAIL → ASSEMBLE → CALL → CITE
    with st.chat_message("assistant"):
        with st.spinner("Searching, reranking, and generating answer..."):
            try:
                result = run_pipeline(
                    llm=st.session_state.llm,
                    query=prompt,
                    chat_history=st.session_state.messages[:-1],
                    vectorstore=st.session_state.vectorstore,
                    k=10,
                    n=4,
                    guardrail_threshold=guardrail_threshold,
                )
            except RuntimeError as e:
                result = {
                    "answer": f"⚠️ API Error: {e}",
                    "original_query": prompt,
                    "rewritten_query": prompt,
                    "citations": [],
                    "top_score": 0.0,
                    "guardrail_triggered": True,
                }

        # ---- ANSWER DISPLAY ----
        # Two possible paths:
        #   1. guardrail_triggered=True  → show "I couldn't find this..." message
        #   2. guardrail_triggered=False → show the LLM-generated answer
        st.markdown(result["answer"])

        # Show the query rewrite transformation so the user can see how
        # their follow-up question was clarified before retrieval.
        with st.expander("📝 Query Details"):
            st.caption(f"**Original:** {result['original_query']}")
            st.caption(f"**Rewritten (standalone):** {result['rewritten_query']}")
            if result["guardrail_triggered"]:
                st.caption(
                    f"⛔ Guardrail fired — top cross-encoder score "
                    f"{result['top_score']:.4f} < threshold"
                )

        # ---- SOURCES DISPLAY ----
        # Shows every chunk that was passed to the LLM with its metadata,
        # both scores (similarity + rerank side by side), and which were
        # explicitly cited in the answer text.
        if result["citations"]:
            with st.expander(f"📚 Sources ({len(result['citations'])} chunks)"):
                for i, cit in enumerate(result["citations"], 1):
                    cited_badge = "✅ Cited" if cit["cited"] else ""
                    st.markdown(f"**Source {i}:** `{cit['source']}` {cited_badge}")
                    if cit["page"] is not None:
                        st.caption(f"Page: {cit['page']}  |  Chunk: {cit['chunk_index']}")
                    else:
                        st.caption(f"Chunk: {cit['chunk_index']}")

                    # Side-by-side score cards — lets the user compare the
                    # fast vector-similarity signal vs. the deeper cross-encoder signal.
                    col1, col2 = st.columns(2)
                    col1.metric("Similarity Score", cit["similarity_score"],
                                help="From vector embedding cosine similarity (0-1)")
                    col2.metric("Rerank Score", cit["rerank_score"],
                                help="From cross-encoder joint relevance scoring (0-1)")

                    st.markdown(f"> {cit['text']}")
                    st.divider()

    # Append the assistant's response to history for multi-turn continuity
    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})

    # Keep only the last 20 messages (10 user-assistant turns) to avoid
    # blowing up the LLM context window and to keep query rewriting focused.
    if len(st.session_state.messages) > 20:
        st.session_state.messages = st.session_state.messages[-20:]
