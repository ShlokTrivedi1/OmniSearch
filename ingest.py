"""
ingest.py — Document Ingestion Pipeline
========================================
Phases:
  1. LOAD   — Load raw text from PDF/DOCX/URL sources via LangChain loaders
  2. SPLIT  — Chunk documents into smaller pieces for embedding
  3. EMBED  — Convert each chunk into a dense vector using sentence-transformers
  4. STORE  — Persist vectors + text + metadata in ChromaDB on disk

Each phase is a separate function so the calling code (app.py) can show
granular progress spinners and users can see what step is happening.
"""

import os
import tempfile
from typing import List, Optional

# ---------------------------------------------------------------------------
# LOAD PHASE — Document Loaders
# ---------------------------------------------------------------------------
# LangChain provides source-specific loaders that each return a list of
# Document objects. A Document holds the raw text (.page_content) plus
# metadata (.metadata dict) that we will later use for source citations.
#
# We try to import each loader and fall back gracefully if the required
# underlying package (pypdf, docx2txt, beautifulsoup4) isn't installed.

try:
    from langchain_community.document_loaders import PyPDFLoader
except ImportError:
    PyPDFLoader = None

try:
    from langchain_community.document_loaders import Docx2txtLoader
except ImportError:
    Docx2txtLoader = None

try:
    from langchain_community.document_loaders import WebBaseLoader
except ImportError:
    WebBaseLoader = None


def load_documents(
    uploaded_files: Optional[List] = None,
    url: Optional[str] = None,
):
    """
    LOAD PHASE
    ==========
    Convert raw files/URLs into LangChain Document objects. Each document
    gets metadata attached — specifically "source" (filename or URL) — which
    is what powers the citation display later.

    Streamlit's file_uploader gives us bytes, but LangChain loaders expect
    file paths, so we write to temp files first and clean up afterward.
    """
    docs = []

    if uploaded_files:
        for uploaded_file in uploaded_files:
            ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                if ext == "pdf":
                    if PyPDFLoader is None:
                        raise ImportError(
                            "pypdf is required for PDF files. Install it with: pip install pypdf"
                        )
                    loader = PyPDFLoader(tmp_path)
                elif ext == "docx":
                    if Docx2txtLoader is None:
                        raise ImportError(
                            "docx2txt is required for DOCX files. Install it with: pip install docx2txt"
                        )
                    loader = Docx2txtLoader(tmp_path)
                else:
                    os.unlink(tmp_path)
                    continue

                file_docs = loader.load()
                for d in file_docs:
                    d.metadata["source"] = uploaded_file.name
                    d.metadata["type"] = "file"
                docs.extend(file_docs)
            finally:
                os.unlink(tmp_path)

    if url:
        if WebBaseLoader is None:
            raise ImportError(
                "beautifulsoup4 and lxml are required for URL loading. "
                "Install them with: pip install beautifulsoup4 lxml"
            )
        loader = WebBaseLoader(url)
        web_docs = loader.load()
        for d in web_docs:
            d.metadata["source"] = url
            d.metadata["type"] = "url"
        docs.extend(web_docs)

    return docs


# ---------------------------------------------------------------------------
# SPLIT PHASE — Text Chunking
# ---------------------------------------------------------------------------
# Documents (especially PDF pages and web articles) are often too long to
# embed effectively. A single vector for a whole page can't capture all the
# different concepts on that page. Chunking solves this by breaking text
# into smaller, semantically coherent pieces.
#
# RecursiveCharacterTextSplitter splits on paragraph boundaries first, then
# sentences, then characters — this keeps related text together as much as
# possible. The overlap ensures that an idea that straddles two chunks isn't
# lost entirely.
#
# Why chunking matters for retrieval:
#   - Too large: chunks contain multiple topics, the vector becomes a blur
#   - Too small: chunks lack enough context for the LLM to understand them
#   - Correct overlap: preserves continuity across chunk boundaries
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(docs: List, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)

    # Attach chunk_index to every chunk so the UI can cite "chunk 3 of document X"
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    return chunks


# ---------------------------------------------------------------------------
# EMBED PHASE — Vector Embeddings
# ---------------------------------------------------------------------------
# Embeddings convert text into fixed-size dense vectors (semantic encodings).
# "all-MiniLM-L6-v2" maps each chunk to a 384-dimensional vector where
# semantically similar texts are close together in vector space.
#
# This is what powers the "similarity search" step: when a user asks a
# question, we embed the question the same way and find nearest neighbors
# in vector space. That's fast (millions of chunks in milliseconds) because
# it's a simple distance calculation — no model inference at query time for
# the stored chunks.
#
# HuggingFaceEmbeddings is a LangChain wrapper around sentence-transformers.
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------------------------------------------------------------------
# STORE PHASE — ChromaDB Persistence
# ---------------------------------------------------------------------------
# ChromaDB stores the embeddings alongside the original text and metadata.
# We use persistent mode (a directory on disk) so the knowledge base
# survives app restarts — no need to re-embed every time you launch.
from langchain_chroma import Chroma


def embed_and_store(chunks: List, persist_directory: str) -> Chroma:
    """
    EMBED + STORE in a single call:
      - HuggingFaceEmbeddings creates the embedding model
      - Chroma.from_documents runs every chunk through the embedder
        and writes the vectors + text + metadata to disk
      - persist() flushes the write buffer to disk
    """
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    # ChromaDB 1.x persists automatically — no explicit persist() call needed.

    return vectorstore
