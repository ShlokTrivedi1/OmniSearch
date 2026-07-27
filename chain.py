"""
chain.py — Answer Generation Pipeline
======================================
Phases:
  1. QUERY REWRITING  — Use the LLM to turn follow-up questions into
                        standalone, context-complete queries
  2. RETRIEVE + RERANK — Delegated to retrieval.py (vector search → cross-encoder)
  3. GUARDRAIL         — Check confidence before invoking the LLM
  4. CONTEXT ASSEMBLY  — Format reranked chunks into a prompt context block
  5. LLM CALL          — Generate the answer using context + question
  6. CITATION MAPPING  — Link [Source N] references in the answer back to chunks

This file also defines the LLM wrapper class that supports both Gemini
(direct REST API) and OpenRouter (OpenAI-compatible API) without adding
extra LangChain provider packages to the 5-package dependency list.
"""

import json
from typing import Dict, List, Optional, Tuple

import requests

from retrieval import retrieve, rerank, check_guardrail


# ============================================================================
# LLM WRAPPER
# ============================================================================
# A minimal LLM interface that talks to cloud APIs over HTTP. We avoid
# LangChain-specific LLM classes (ChatOpenAI, ChatGoogleGenerativeAI, etc.)
# to stay within our 5-package limit — those require extra provider packages.
#
# Instead, we call the REST APIs directly via `requests` (standard-library-
# adjacent, not counted as a "package"). Both Gemini and OpenRouter use
# straightforward JSON request/response formats.
# ============================================================================

class LLM:
    def __init__(self, provider: str, api_key: str, model: Optional[str] = None):
        self.provider = provider.lower()
        self.api_key = api_key

        if self.provider == "gemini":
            self.model = model or "gemini-3.6-flash"
            self.api_base = "https://generativelanguage.googleapis.com/v1beta/models"
        elif self.provider == "openrouter":
            self.model = model or "openrouter/free"
            self.api_base = "https://openrouter.ai/api/v1"
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    # -----------------------------------------------------------------------
    # LLM CALL — the actual API invocation, reused everywhere in this file
    # -----------------------------------------------------------------------
    def invoke(self, prompt: str, system: Optional[str] = None) -> str:
        if self.provider == "gemini":
            return self._call_gemini(prompt, system)
        return self._call_openrouter(prompt, system)

    def _call_gemini(self, prompt: str, system: Optional[str] = None) -> str:
        url = f"{self.api_base}/{self.model}:generateContent?key={self.api_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        if system:
            payload["system_instruction"] = {"parts": [{"text": system}]}
        resp = requests.post(url, json=payload, timeout=90)
        try:
            resp.raise_for_status()
        except requests.HTTPError:
            raise RuntimeError(
                f"Gemini API error {resp.status_code}: {resp.text[:500]}"
            )
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openrouter(self, prompt: str, system: Optional[str] = None) -> str:
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model, "messages": messages}
        resp = requests.post(url, json=payload, headers=headers, timeout=90)
        try:
            resp.raise_for_status()
        except requests.HTTPError:
            raise RuntimeError(
                f"OpenRouter API error {resp.status_code}: {resp.text[:500]}"
            )
        data = resp.json()
        return data["choices"][0]["message"]["content"]


# ============================================================================
# PHASE 1 — QUERY REWRITING
# ============================================================================
# In a multi-turn conversation, the user's latest question may be ambiguous
# without context. For example, after asking "What is FooCorp's pricing?",
# the user follows up with "What about their refund policy?" — "their" refers
# to FooCorp.
#
# We ask the LLM to rewrite the user's latest message into a standalone,
# context-complete question by looking at the recent chat history. This
# rewritten query is what gets sent to the retrieval system, ensuring we
# search for the right thing even with ambiguous references.
#
# The rewrite uses the SAME LLM object the user configured — no separate
# model or extra API keys needed. Both the original and rewritten queries
# are returned to the UI so the user can see the transformation happening.
def rewrite_query(llm: LLM, query: str, chat_history: List[Dict]) -> str:
    if not chat_history:
        return query

    history_lines = []
    for msg in chat_history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_lines.append(f"{role}: {msg['content']}")
    history_text = "\n".join(history_lines)

    system_prompt = (
        "You rewrite a user's follow-up question into a standalone, self-contained query "
        "that doesn't need the conversation history to be understood. "
        "Output ONLY the rewritten question — no explanation, no prefix."
    )

    user_prompt = (
        f"Conversation history:\n{history_text}\n\n"
        f"Follow-up question: {query}\n\n"
        f"Rewritten standalone question:"
    )

    rewritten = llm.invoke(user_prompt, system=system_prompt)
    return rewritten.strip()


# ============================================================================
# PHASE 4 — CONTEXT ASSEMBLY
# ============================================================================
# Take the top reranked chunks and format them into a single text block
# with [Source N] labels. The LLM sees these labels and can reference them
# in its answer, which lets us trace exactly which chunk each claim came from.
def assemble_context(chunks: List[Tuple]) -> str:
    parts = []
    for i, (doc, sim_score, rerank_score) in enumerate(chunks, 1):
        source = doc.metadata.get("source", "Unknown")
        parts.append(f"[Source {i}: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


# ============================================================================
# PHASE 5 — LLM CALL
# ============================================================================
# Feed the assembled context + the user's question to the LLM with a
# system prompt that constrains it to answer ONLY from the provided context.
# This is the second LLM call (first was query rewriting). Both use the
# same LLM object — no new API calls beyond what's necessary.
def generate_answer(llm: LLM, query: str, context: str) -> str:
    system_prompt = (
        "You are a precise document Q&A assistant. Answer ONLY from the "
        "context passages below. If the context doesn't contain enough "
        "information, say so clearly — do not make up an answer.\n\n"
        "When you use information from a passage, cite it by [Source N]."
    )
    user_prompt = (
        f"Context passages:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer based on the context above:"
    )
    return llm.invoke(user_prompt, system=system_prompt)


# ============================================================================
# PHASE 6 — CITATION MAPPING
# ============================================================================
# After the LLM generates an answer, scan it for [Source N] references.
# For each reference found, look up the corresponding chunk's metadata,
# text, and both scores (similarity + rerank) so the UI can display them.
#
# Even for chunks not explicitly cited by the LLM, we include all top-n
# chunks as "retrieved sources" so the user can see what the LLM had
# available when it wrote the answer.
def map_citations(answer: str, chunks: List[Tuple]) -> List[Dict]:
    cited = []
    for i, (doc, sim_score, rerank_score) in enumerate(chunks, 1):
        tag = f"[Source {i}]"
        entry = {
            "source": doc.metadata.get("source", "Unknown"),
            "chunk_index": doc.metadata.get("chunk_index", "N/A"),
            "page": doc.metadata.get("page", None),
            "text": doc.page_content,
            "similarity_score": round(sim_score, 4),
            "rerank_score": round(rerank_score, 4),
            "cited": tag in answer,
        }
        cited.append(entry)
    return cited


# ============================================================================
# PIPELINE ORCHESTRATOR
# ============================================================================
# The full RAG pipeline, called when the user sends a chat message.
# Returns a dict with all the pieces the UI needs to render the response:
#   - answer (or guardrail "not found" message)
#   - original_query and rewritten_query (for the "Query Details" expander)
#   - citations (for the "Sources" expander with scores)
#   - top_score and guardrail_triggered (for the guardrail status display)
def run_pipeline(
    llm: LLM,
    query: str,
    chat_history: List[Dict],
    vectorstore,
    k: int = 10,
    n: int = 4,
    guardrail_threshold: float = 0.3,
) -> Dict:
    # Step 1 — Rewrite the query into standalone form using chat history
    rewritten = rewrite_query(llm, query, chat_history)

    # Step 2 — Retrieve top-k via vector similarity
    raw_results = retrieve(vectorstore, rewritten, k=k)

    if not raw_results:
        return {
            "answer": "I couldn't find this in the uploaded documents.",
            "original_query": query,
            "rewritten_query": rewritten,
            "citations": [],
            "top_score": 0.0,
            "guardrail_triggered": True,
        }

    # Step 3 — Rerank with cross-encoder, keep top-n
    reranked = rerank(rewritten, raw_results, n=n)

    # Step 4 — Guardrail threshold check
    passed, top_score = check_guardrail(reranked, guardrail_threshold)

    if not passed:
        return {
            "answer": "I couldn't find this in the uploaded documents.",
            "original_query": query,
            "rewritten_query": rewritten,
            "citations": [],
            "top_score": top_score,
            "guardrail_triggered": True,
        }

    # Step 5 — Assemble context from top chunks
    context = assemble_context(reranked)

    # Step 6 — Generate answer
    answer = generate_answer(llm, rewritten, context)

    # Step 7 — Map citations from the answer text
    citations = map_citations(answer, reranked)

    return {
        "answer": answer,
        "original_query": query,
        "rewritten_query": rewritten,
        "citations": citations,
        "top_score": top_score,
        "guardrail_triggered": False,
    }
