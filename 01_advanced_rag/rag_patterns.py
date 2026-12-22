"""
Extended RAG Patterns (100% Function-Based, Offline-Ready).
Covers the 5 classic production RAG architectures beyond Naive & Hybrid RAG:
  1. Query-Transformation RAG (Multi-Query / Expansion)
  2. Corrective RAG (CRAG — Grade, Rewrite & Fallback)
  3. Self-RAG (Draft -> Support & Relevance Critique -> Retry)
  4. Adaptive / Router RAG (Route Direct vs Simple RAG vs Complex Multi-Query CRAG)
  5. Lightweight GraphRAG (Entity Extraction + Multi-Hop Traversal)
"""

import re
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    from .hybrid_retriever import hybrid_search
    from .reranker import rerank_candidates, extract_citations
    from .llm_generator import generate_grounded_response
except ImportError:
    from hybrid_retriever import hybrid_search
    from reranker import rerank_candidates, extract_citations
    from llm_generator import generate_grounded_response

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "and", "or", "but", "if", "not", "no", "can", "could", "should", "would",
    "do", "does", "did", "what", "when", "where", "which", "who", "how", "why",
    "my", "our", "your", "their", "this", "that", "these", "those", "it", "its",
    "me", "about", "policy", "tell", "give", "show", "explain", "list",
}

_SYNONYM_MAP: Dict[str, List[str]] = {
    "return": ["refund", "exchange", "send back"],
    "returns": ["refund", "exchange", "return window"],
    "refund": ["return", "reimbursement", "money back"],
    "laptop": ["computer", "electronics", "high-value"],
    "laptops": ["computer", "electronics", "high-value"],
    "ship": ["shipping", "delivery", "freight"],
    "shipping": ["delivery", "transit", "customs"],
    "warranty": ["guarantee", "coverage", "defect"],
    "cancel": ["cancellation", "terminate", "stop order"],
    "fee": ["charge", "cost", "restocking"],
    "broken": ["damaged", "defective", "faulty"],
    "late": ["delayed", "overdue", "missing"],
}


def _tokenize(text: str) -> Set[str]:
    return {
        t for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) > 1 and t not in _STOPWORDS
    }


def _grade_chunks(
    question: str, chunks: List[Dict[str, Any]], min_coverage: float = 0.4
) -> Tuple[str, float]:
    """
    Lightweight CRAG grader: checks what fraction of meaningful query tokens
    appear across the retrieved chunks.
    Returns (verdict, best_score) where verdict is 'correct', 'ambiguous', or 'incorrect'.
    """
    q_tokens = _tokenize(question)
    if not q_tokens or not chunks:
        return "incorrect", 0.0

    best_overlap = 0.0
    combined_tokens: Set[str] = set()
    for c in chunks:
        c_tokens = _tokenize(c.get("text", ""))
        combined_tokens.update(c_tokens)
        overlap = len(q_tokens & c_tokens) / len(q_tokens)
        if overlap > best_overlap:
            best_overlap = overlap

    combined_overlap = len(q_tokens & combined_tokens) / len(q_tokens)
    score = round(max(best_overlap, combined_overlap * 0.9), 3)

    if score >= min_coverage:
        return "correct", score
    if score >= min_coverage * 0.5:
        return "ambiguous", score
    return "incorrect", score


def _rewrite_query(question: str) -> str:
    """Strips filler terms and appends domain synonyms to recover missed hits."""
    q_tokens = [
        t for t in re.findall(r"[a-z0-9-]+", question.lower())
        if t not in _STOPWORDS
    ]
    extras: List[str] = []
    for tok in q_tokens:
        for syn in _SYNONYM_MAP.get(tok, []):
            if syn not in q_tokens and syn not in extras:
                extras.append(syn)
    return " ".join(q_tokens + extras[:4]) or question


# ---------------------------------------------------------------------------
# 1. Query-Transformation RAG (Multi-Query / Expansion)
# ---------------------------------------------------------------------------
def expand_queries(question: str, max_variants: int = 3) -> List[str]:
    """Generates the original query plus synonym-expanded & keyword-focused variants."""
    variants = [question.strip()]
    rewritten = _rewrite_query(question)
    if rewritten.lower() != question.strip().lower():
        variants.append(rewritten)

    core_terms = [t for t in re.findall(r"[a-z0-9-]+", question.lower()) if t not in _STOPWORDS]
    if core_terms:
        focused = " ".join(core_terms[:5])
        if focused.lower() not in {v.lower() for v in variants}:
            variants.append(focused)

    return variants[:max_variants]


def query_transform_rag(
    question: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 4,
    rerank_top_n: int = 2,
) -> Dict[str, Any]:
    """Multi-Query RAG: expands question into variants, merges unique hits, re-ranks."""
    start = time.time()
    variants = expand_queries(question)
    merged: Dict[str, Dict[str, Any]] = {}

    for v in variants:
        hits = hybrid_search(v, chunks, top_k=top_k)
        for h in hits:
            cid = h["chunk_id"]
            if cid not in merged or h.get("rrf_score", 0) > merged[cid].get("rrf_score", 0):
                merged[cid] = h

    pool = sorted(merged.values(), key=lambda x: x.get("rrf_score", 0), reverse=True)
    reranked = rerank_candidates(question, pool, top_n=rerank_top_n)
    citations = extract_citations(question, reranked)
    answer = generate_grounded_response(question, reranked, citations)

    return {
        "pattern": "query_transform_rag",
        "query": question,
        "expanded_queries": variants,
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": reranked,
        "latency_ms": round((time.time() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 2. Corrective RAG (CRAG)
# ---------------------------------------------------------------------------
def corrective_rag(
    question: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 4,
    rerank_top_n: int = 2,
    min_coverage: float = 0.4,
    fallback_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """
    Corrective RAG (CRAG):
      1. Retrieve initial chunks and grade relevance.
      2. If 'ambiguous' or 'incorrect', rewrite query and re-retrieve.
      3. If still weak and fallback_fn is provided, invoke external fallback (e.g. web search).
    """
    start = time.time()
    initial = hybrid_search(question, chunks, top_k=top_k)
    grade, score = _grade_chunks(question, initial, min_coverage=min_coverage)
    actions = [f"initial_grade={grade}({score})"]

    active_chunks = initial
    rewritten_query = None
    used_fallback = False

    if grade != "correct":
        rewritten_query = _rewrite_query(question)
        retried = hybrid_search(rewritten_query, chunks, top_k=top_k)
        retry_grade, retry_score = _grade_chunks(rewritten_query, retried, min_coverage=min_coverage)
        actions.append(f"rewritten_grade={retry_grade}({retry_score})")

        if retry_score >= score:
            active_chunks, grade, score = retried, retry_grade, retry_score

    reranked = rerank_candidates(rewritten_query or question, active_chunks, top_n=rerank_top_n)
    citations = extract_citations(rewritten_query or question, reranked)

    if grade == "incorrect" and fallback_fn is not None:
        used_fallback = True
        actions.append("invoked_fallback")
        answer = fallback_fn(question)
    elif grade == "incorrect":
        actions.append("abstained_low_relevance")
        answer = (
            "I could not find strong enough matching evidence in the knowledge base "
            f"to answer confidently (relevance score: {score})."
        )
    else:
        answer = generate_grounded_response(question, reranked, citations)

    return {
        "pattern": "corrective_rag",
        "query": question,
        "rewritten_query": rewritten_query,
        "grade": grade,
        "relevance_score": score,
        "used_fallback": used_fallback,
        "actions": actions,
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": reranked,
        "latency_ms": round((time.time() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 3. Self-RAG (Draft -> Support & Relevance Critique -> Retry)
# ---------------------------------------------------------------------------
def _critique_answer(
    question: str, answer: str, chunks: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Checks grounding (answer terms backed by retrieved text) and query coverage."""
    ans_tokens = _tokenize(answer)
    ctx_tokens = set().union(*(_tokenize(c.get("text", "")) for c in chunks)) if chunks else set()
    q_tokens = _tokenize(question)

    grounded = (len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens else 0.0
    relevant = (len(q_tokens & ans_tokens) / len(q_tokens)) if q_tokens else 1.0

    passed = grounded >= 0.4 and relevant >= 0.35
    return {
        "passed": passed,
        "grounded_ratio": round(grounded, 3),
        "relevance_ratio": round(relevant, 3),
    }


def self_rag(
    question: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 3,
    rerank_top_n: int = 2,
    max_retries: int = 1,
) -> Dict[str, Any]:
    """Self-RAG: generates draft answer, critiques support & relevance, widens search on fail."""
    start = time.time()
    attempts = 0
    current_k = top_k
    current_n = rerank_top_n
    critique: Dict[str, Any] = {}
    answer = ""
    reranked: List[Dict[str, Any]] = []
    citations: List[Dict[str, Any]] = []

    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        retrieved = hybrid_search(question, chunks, top_k=current_k)
        reranked = rerank_candidates(question, retrieved, top_n=current_n)
        citations = extract_citations(question, reranked)
        answer = generate_grounded_response(question, reranked, citations)
        critique = _critique_answer(question, answer, reranked)
        if critique["passed"]:
            break
        current_k = min(len(chunks), current_k * 2)
        current_n = min(len(reranked) + 2, current_n + 2)

    return {
        "pattern": "self_rag",
        "query": question,
        "attempts": attempts,
        "critique": critique,
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": reranked,
        "latency_ms": round((time.time() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 4. Adaptive / Router RAG
# ---------------------------------------------------------------------------
def route_query(question: str) -> str:
    """Classifies query complexity into 'direct', 'simple_rag', or 'complex_rag'."""
    q = question.strip().lower()
    greetings = {"hi", "hello", "hey", "thanks", "thank you", "bye"}
    if q.strip("!.? ") in greetings:
        return "direct"

    complex_signals = ("compare", "difference", "between", "and also", "versus", "vs", "both", "multi")
    if len(_tokenize(q)) >= 7 or any(sig in q for sig in complex_signals):
        return "complex_rag"

    return "simple_rag"


def adaptive_rag(
    question: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 4,
    rerank_top_n: int = 2,
) -> Dict[str, Any]:
    """Adaptive RAG: picks the cheapest effective strategy per query complexity."""
    start = time.time()
    route = route_query(question)

    if route == "direct":
        return {
            "pattern": "adaptive_rag",
            "route": "direct",
            "query": question,
            "answer": "Hello! Ask me a question about policies, orders, shipping, or warranties.",
            "citations": [],
            "retrieved_chunks": [],
            "latency_ms": round((time.time() - start) * 1000, 2),
        }

    if route == "complex_rag":
        res = query_transform_rag(question, chunks, top_k=top_k, rerank_top_n=rerank_top_n)
        res["pattern"] = "adaptive_rag"
        res["route"] = "complex_rag"
        return res

    # simple_rag
    retrieved = hybrid_search(question, chunks, top_k=top_k)
    reranked = rerank_candidates(question, retrieved, top_n=rerank_top_n)
    citations = extract_citations(question, reranked)
    answer = generate_grounded_response(question, reranked, citations)
    return {
        "pattern": "adaptive_rag",
        "route": "simple_rag",
        "query": question,
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": reranked,
        "latency_ms": round((time.time() - start) * 1000, 2),
    }


# ---------------------------------------------------------------------------
# 5. Lightweight GraphRAG (Entity Graph + Multi-Hop Traversal)
# ---------------------------------------------------------------------------
def _extract_entities(text: str) -> Set[str]:
    """Extracts salient capitalized phrases / codes (e.g. 'SECTION 1', 'ERR-9021', 'Laptop')."""
    codes = set(re.findall(r"\b[A-Z]{2,}-\d+[A-Z0-9-]*\b", text))
    words = {
        w.lower() for w in re.findall(r"\b[A-Z][a-z]{3,}\b", text)
        if w.lower() not in _STOPWORDS
    }
    return {c.lower() for c in codes} | words


def build_entity_graph(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Builds an in-memory bipartite graph mapping:
      - entity_to_chunks: entity -> set of chunk_ids mentioning it
      - chunk_entities: chunk_id -> set of entities in that chunk
      - adjacency: entity -> set of co-occurring neighbor entities
    """
    entity_to_chunks: Dict[str, Set[str]] = defaultdict(set)
    chunk_entities: Dict[str, Set[str]] = {}
    adjacency: Dict[str, Set[str]] = defaultdict(set)

    for c in chunks:
        cid = c["chunk_id"]
        ents = _extract_entities(c.get("text", "")) | _tokenize(c.get("section_title", ""))
        chunk_entities[cid] = ents
        for e in ents:
            entity_to_chunks[e].add(cid)
        for e1 in ents:
            for e2 in ents:
                if e1 != e2:
                    adjacency[e1].add(e2)

    return {
        "entity_to_chunks": dict(entity_to_chunks),
        "chunk_entities": chunk_entities,
        "adjacency": dict(adjacency),
    }


def graph_rag(
    question: str,
    chunks: List[Dict[str, Any]],
    graph: Optional[Dict[str, Any]] = None,
    max_hops: int = 1,
    rerank_top_n: int = 3,
) -> Dict[str, Any]:
    """
    Lightweight GraphRAG: starts at query entities, walks up to `max_hops` edges
    across co-occurring entities to surface multi-hop connected chunks across docs.
    """
    start = time.time()
    g = graph if graph is not None else build_entity_graph(chunks)
    chunk_map = {c["chunk_id"]: c for c in chunks}

    seed_entities = _tokenize(question) & set(g["entity_to_chunks"].keys())
    visited: Set[str] = set(seed_entities)
    frontier: Set[str] = set(seed_entities)

    for _ in range(max_hops):
        next_frontier: Set[str] = set()
        for e in frontier:
            for nbr in g["adjacency"].get(e, set()):
                if nbr not in visited:
                    visited.add(nbr)
                    next_frontier.add(nbr)
        frontier = next_frontier

    candidate_ids: Set[str] = set()
    for e in visited:
        candidate_ids.update(g["entity_to_chunks"].get(e, set()))

    candidates = [chunk_map[cid] for cid in candidate_ids if cid in chunk_map]
    if not candidates:
        candidates = hybrid_search(question, chunks, top_k=max(rerank_top_n, 2))

    reranked = rerank_candidates(question, candidates, top_n=rerank_top_n)
    citations = extract_citations(question, reranked)
    answer = generate_grounded_response(question, reranked, citations)

    return {
        "pattern": "graph_rag",
        "query": question,
        "seed_entities": sorted(seed_entities),
        "traversed_entities_count": len(visited),
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": reranked,
        "latency_ms": round((time.time() - start) * 1000, 2),
    }
