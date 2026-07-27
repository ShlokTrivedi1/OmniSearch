"""
retrieval.py — Retrieval & Reranking Pipeline
==============================================
Phases:
  1. RETRIEVE  — Fast vector similarity search via ChromaDB (top-k)
  2. RERANK    — Precise cross-encoder re-scoring of candidates (top-n)
  3. GUARDRAIL — Threshold check to prevent hallucination on low-confidence hits

Why two scoring stages?
  - Vector search (cosine similarity on embeddings) is fast but shallow.
    It finds chunks in the right *neighborhood* — same topic area.
  - Cross-encoder scoring is slower (runs on every candidate) but much deeper.
    It jointly attends to the query AND each chunk's text at once, so it can
    tell that a chunk mentions "pricing" but doesn't actually *answer* "What
    does it cost?" while another chunk gives the specific numbers.
"""

import math
from typing import List, Tuple

from sentence_transformers import CrossEncoder

# ---------------------------------------------------------------------------
# Cross-encoder cache — loaded once at import and reused across all queries.
# The first import downloads the model (≈ 350 MB) which is cached locally
# afterward. Subsequent imports reuse the cached weights immediately.
# ---------------------------------------------------------------------------
_CROSS_ENCODER = None


def _get_cross_encoder() -> CrossEncoder:
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        # cross-encoder/ms-marco-MiniLM-L-6-v2 is a lightweight ranking model
        # trained on MS MARCO passage ranking. It outputs a relevance logit
        # for each (query, passage) pair.
        _CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _CROSS_ENCODER


# ---------------------------------------------------------------------------
# RETRIEVE PHASE — Vector Similarity Search
# ---------------------------------------------------------------------------
# ChromaDB's similarity_search_with_score embeds the query using the same
# HuggingFaceEmbeddings model we used during ingestion, then finds the k
# nearest neighbors in vector space via cosine (or L2) distance.
#
# The returned distance score is a raw distance (lower = more similar).
# We convert it to a 0-1 similarity score where higher = more relevant
# so it displays intuitively alongside the rerank score.
def retrieve(vectorstore, query: str, k: int = 10) -> List[Tuple]:
    raw_results = vectorstore.similarity_search_with_score(query, k=k)
    results = []
    for doc, dist in raw_results:
        sim = 1.0 / (1.0 + dist)
        results.append((doc, sim))
    return results


# ---------------------------------------------------------------------------
# RERANK PHASE — Cross-Encoder Re-scoring
# ---------------------------------------------------------------------------
# The cross-encoder takes each candidate chunk and the query together as a
# single input pair and computes a relevance score. Unlike the bi-encoder
# (embedding model) which encodes query and chunk independently, the
# cross-encoder can use attention across both texts — it "reads" them
# together to decide relevance.
#
# Trade-off: the cross-encoder runs on every candidate chunk separately,
# so it's O(n) model calls vs O(1) for the vector search. That's why we
# use it as a second stage: vector search narrows the pool to k candidates,
# then the cross-encoder refines to the top n.
#
# The cross-encoder outputs raw logits. We apply sigmoid to map them to
# a 0-1 score that's comparable to the similarity score.
def rerank(query: str, results: List[Tuple], n: int = 4) -> List[Tuple]:
    cross_encoder = _get_cross_encoder()

    pairs = [(query, doc.page_content) for doc, _ in results]
    logits = cross_encoder.predict(pairs)

    combined = []
    for (doc, sim_score), logit in zip(results, logits):
        rerank_score = 1.0 / (1.0 + math.exp(-float(logit)))
        combined.append((doc, sim_score, rerank_score))

    combined.sort(key=lambda x: x[2], reverse=True)
    return combined[:n]


# ---------------------------------------------------------------------------
# GUARDRAIL CHECK PHASE — Hallucination Prevention
# ---------------------------------------------------------------------------
# Even the best retrieval pipeline can return chunks that are vaguely related
# but don't actually answer the question. If we feed those to an LLM, the
# LLM will often try to "fill in the blanks" with plausible-sounding but
# incorrect information (hallucination).
#
# Solution: check the best cross-encoder score against a minimum threshold.
# If even the top chunk doesn't meet the bar, we skip the LLM call entirely
# and return a "not found" response instead.
#
# The threshold is user-adjustable (sidebar slider) so you can tune the
# precision-recall trade-off:
#   - High threshold: fewer answers but more reliable
#   - Low threshold: more answers but higher hallucination risk
def check_guardrail(reranked: List[Tuple], threshold: float) -> Tuple[bool, float]:
    if not reranked:
        return False, 0.0
    top_score = reranked[0][2]
    return top_score >= threshold, top_score
