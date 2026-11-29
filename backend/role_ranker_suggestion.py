from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import json


def _role_record_hash(document):
    payload = {"text": document.page_content, "metadata": document.metadata}
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _role_embedding_identity(embedding):
    return {
        "model": getattr(embedding, "model_name", None),
        "revision": getattr(embedding, "model_kwargs", {}).get("revision"),
        "encode_kwargs": getattr(embedding, "encode_kwargs", {}),
        "query_encode_kwargs": getattr(embedding, "query_encode_kwargs", {}),
    }


@lru_cache(maxsize=1)
def _role_manifest():
    path = Path(__file__).resolve().parent / "faiss_index" / "role_manifest_suggestion.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    digest = payload.pop("digest")
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    if payload.get("schema_version") != 1 or sha256(encoded).hexdigest() != digest:
        raise ValueError("Role-retrieval manifest integrity/schema failure.")
    return payload


def assert_policy_index_current(store):
    expected = _role_manifest()
    children = [store.docstore.search(key) for key in store.index_to_docstore_id.values()]
    actual = sorted({_role_record_hash(child) for child in children})
    if actual != expected["child_hashes"] or store.index.ntotal != len(actual):
        raise ValueError("Deployed child index differs from the role-retrieval export.")
    if any("retrieval_role" not in child.metadata for child in children):
        raise ValueError("Rebuild/export the role-tagged index before using role-aware deployment.")
    identity = json.loads(json.dumps(_role_embedding_identity(store.embedding_function), default=str))
    if identity != expected["embedding_identity"]:
        raise ValueError("Deployment embedding model/settings differ from notebook export.")
    if expected.get("retrieval_config") != policy_hybrid_config_suggestion():
        raise ValueError("Deployment retrieval configuration differs from notebook export.")
    return True




# Shared notebook/deployment implementation; no model is loaded on import.
HYBRID_RETRIEVAL_VERSION = "bm25_cross_encoder_v2"
HYBRID_SEMANTIC_CANDIDATES = 30
HYBRID_BM25_CANDIDATES = 30
HYBRID_RERANK_CANDIDATES = 30
HYBRID_EXHAUSTIVE_CANDIDATE_LIMIT = 300  # Rerank every indexed chunk for small POCs.
HYBRID_BM25_K1 = 1.2
HYBRID_BM25_B = 0.25  # Experimental mild length normalization; compare on evaluation data.
HYBRID_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
HYBRID_RERANKER_REVISION = None  # Optionally set a verified HF commit before loading/export.
HYBRID_RERANKER_MAX_LENGTH = 512
if "_HYBRID_RERANKER" not in globals():
    _HYBRID_RERANKER = None
    _HYBRID_RERANKER_SETTINGS = None


def policy_hybrid_config_suggestion():
    return {"version": HYBRID_RETRIEVAL_VERSION,
            "semantic_candidates": HYBRID_SEMANTIC_CANDIDATES,
            "bm25_candidates": HYBRID_BM25_CANDIDATES,
            "rerank_candidates": HYBRID_RERANK_CANDIDATES,
            "exhaustive_candidate_limit": HYBRID_EXHAUSTIVE_CANDIDATE_LIMIT,
            "bm25_k1": HYBRID_BM25_K1, "bm25_b": HYBRID_BM25_B,
            "reranker_model": HYBRID_RERANKER_MODEL,
            "reranker_revision": HYBRID_RERANKER_REVISION,
            "reranker_max_length": HYBRID_RERANKER_MAX_LENGTH}


def load_policy_reranker_suggestion(allow_download=False):
    global _HYBRID_RERANKER, _HYBRID_RERANKER_SETTINGS
    settings = (HYBRID_RERANKER_MODEL, HYBRID_RERANKER_REVISION, HYBRID_RERANKER_MAX_LENGTH)
    if _HYBRID_RERANKER is not None and _HYBRID_RERANKER_SETTINGS == settings:
        return _HYBRID_RERANKER
    from sentence_transformers import CrossEncoder
    _HYBRID_RERANKER = CrossEncoder(
        HYBRID_RERANKER_MODEL, revision=HYBRID_RERANKER_REVISION, device="cpu",
        max_length=HYBRID_RERANKER_MAX_LENGTH, local_files_only=not allow_download,
    )
    _HYBRID_RERANKER_SETTINGS = settings
    resolved = getattr(getattr(getattr(_HYBRID_RERANKER, "model", None), "config", None), "_commit_hash", None)
    print("Loaded local CPU reranker:", HYBRID_RERANKER_MODEL, "resolved revision:", resolved)
    return _HYBRID_RERANKER


def rank_policy_hits_by_role_suggestion(query, k=7, vectorstore=None):
    import math
    import re
    from collections import Counter, defaultdict
    import numpy as np
    assert_policy_index_current(vectorstore)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be nonempty text.")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")
    expected_settings = (HYBRID_RERANKER_MODEL, HYBRID_RERANKER_REVISION, HYBRID_RERANKER_MAX_LENGTH)
    if _HYBRID_RERANKER is None or _HYBRID_RERANKER_SETTINGS != expected_settings:
        raise RuntimeError("Run the 'Load generic cross-encoder reranker' cell first. No silent fallback to the old ranking.")
    docs = [vectorstore.docstore.search(key) for key in vectorstore.index_to_docstore_id.values()]
    count = len(docs)
    if count == 0:
        raise ValueError("The index is empty.")
    stopwords = {"a", "an", "the", "i", "my", "me", "is", "are", "was", "were", "to", "of", "for", "and", "or", "in", "on", "at", "it", "this", "that", "can", "do", "does", "what", "how", "with", "from", "be", "have", "has"}
    def terms(text):
        return [term for term in re.findall(r"[a-z0-9]+", text.casefold()) if term not in stopwords]
    def body_text(doc):
        headings = {str(doc.metadata[key]).strip().casefold() for key in ["h1", "h2", "h3", "h4"] if key in doc.metadata}
        lines = [line for line in doc.page_content.splitlines() if line.strip()]
        body = [line for line in lines if not re.match(r"^#{1,6}\s", line.strip()) and line.strip().casefold() not in headings]
        if len(body) > 1 and body[0] in body[1:]:
            body = body[1:]
        # Titles remain searchable. No record or content is removed from the index.
        return "\n".join(body) if body else doc.page_content
    query_terms = set(terms(query))
    frequencies = [Counter(terms(body_text(doc))) for doc in docs]
    lengths = [sum(freq.values()) for freq in frequencies]
    avg_length = max(sum(lengths) / count, 1)
    chunk_df = Counter(term for freq in frequencies for term in freq)
    source_terms = defaultdict(set)
    for doc, freq in zip(docs, frequencies):
        source_terms[str(doc.metadata.get("source", "unknown"))].update(freq)
    source_df = Counter(term for vocabulary in source_terms.values() for term in vocabulary)
    source_count = len(source_terms)
    contribution_rows = []
    bm25 = []
    for freq, length in zip(frequencies, lengths):
        contributions = {}
        for term in query_terms & set(freq):
            idf = math.log(1 + (count - chunk_df[term] + 0.5) / (chunk_df[term] + 0.5))
            # Smoothly reduce terms ubiquitous across source documents, rather than
            # hardcoding organization names or adding question-specific synonyms.
            source_weight = math.log(1 + (source_count + 1) / (source_df[term] + 1)) / math.log(source_count + 2)
            tf = freq[term]
            normalization = HYBRID_BM25_K1 * (1 - HYBRID_BM25_B + HYBRID_BM25_B * length / avg_length)
            contributions[term] = idf * source_weight * tf * (HYBRID_BM25_K1 + 1) / (tf + normalization)
        contribution_rows.append(contributions)
        bm25.append(sum(contributions.values()))
    ids = [doc.metadata["chunk_id"] for doc in docs]
    if len(set(ids)) != count:
        raise ValueError("Duplicate chunk identifiers; review the indexed corpus.")
    positions = {key: index for index, key in enumerate(ids)}
    semantic_limit = min(count, max(k, HYBRID_SEMANTIC_CANDIDATES))
    semantic_hits = vectorstore.similarity_search(query, k=semantic_limit)
    semantic_ranks = {positions[doc.metadata["chunk_id"]]: rank for rank, doc in enumerate(semantic_hits, start=1)}
    lexical_order = sorted(range(count), key=lambda index: (-bm25[index], ids[index]))
    lexical_ranks = {index: rank for rank, index in enumerate(lexical_order, start=1) if bm25[index] > 0}
    lexical_candidates = [index for index in lexical_order if bm25[index] > 0][:max(k, HYBRID_BM25_CANDIDATES)]
    exhaustive = count <= HYBRID_EXHAUSTIVE_CANDIDATE_LIMIT
    candidate_union = set(range(count)) if exhaustive else set(semantic_ranks) | set(lexical_candidates)
    candidate_mode = "full_corpus" if exhaustive else "hybrid_candidate_pool"
    administrative = bool(re.search(r"\b(effective date|review date|policy code|policy version|policy owner|scope|applies to)\b", query, re.I))
    navigation = bool(re.search(r"\b(document map|table of contents|section list|policy navigation)\b", query, re.I))
    def role_weight(doc):
        role = doc.metadata.get("retrieval_role", "ambiguous")
        if administrative or navigation:
            return 1.0
        return {"title_only": 0.80, "heading_only": 0.90, "navigation": 0.95}.get(role, 1.0)
    fusion = {
        index: role_weight(docs[index]) * (
            (1 / (60 + semantic_ranks[index]) if index in semantic_ranks else 0)
            + (1 / (60 + lexical_ranks[index]) if index in lexical_ranks else 0)
        ) for index in candidate_union
    }
    candidates = sorted(candidate_union, key=lambda index: (-fusion[index], ids[index]))
    if not exhaustive:
        candidates = candidates[:max(k, HYBRID_RERANK_CANDIDATES)]
    pairs = [(query, docs[index].page_content) for index in candidates]
    for pair in pairs:
        pair_tokens = _HYBRID_RERANKER.tokenizer(*pair, truncation=False, add_special_tokens=True)["input_ids"]
        if len(pair_tokens) > HYBRID_RERANKER_MAX_LENGTH:
            raise ValueError("Question/chunk pair exceeds reranker input length; review instead of silently truncating.")
    scores = np.asarray(_HYBRID_RERANKER.predict(pairs, batch_size=16, show_progress_bar=False), dtype=float).reshape(-1)
    if len(scores) != len(candidates) or not np.isfinite(scores).all():
        raise ValueError("Reranker returned invalid scores.")
    reranker_scores = {index: float(score) for index, score in zip(candidates, scores)}
    reranked = sorted(candidates, key=lambda index: (-reranker_scores[index], -fusion[index], ids[index]))
    final_ranks = {index: rank for rank, index in enumerate(reranked, start=1)}
    audit = []
    for index, doc in enumerate(docs):
        audit.append({
            "chunk_id": ids[index], "source": doc.metadata.get("source"),
            "retrieval_role": doc.metadata.get("retrieval_role", "ambiguous"),
            "semantic_rank": semantic_ranks.get(index), "bm25_rank": lexical_ranks.get(index),
            "bm25_score": bm25[index], "matched_query_terms": sorted(contribution_rows[index]),
            "term_contributions": contribution_rows[index], "role_weight": role_weight(doc),
            "candidate_union": index in candidate_union, "candidate_mode": candidate_mode,
            "corpus_size": count, "reranked_count": len(candidates), "reranked": index in reranker_scores,
            "hybrid_score": fusion.get(index), "cross_encoder_score": reranker_scores.get(index),
            "final_rank": final_ranks.get(index), "selected_for_context": final_ranks.get(index, count + 1) <= k,
            "index_retention": "retained",
        })
    audit.sort(key=lambda row: (row["final_rank"] is None, row["final_rank"] or 0, row["chunk_id"]))
    return [docs[index] for index in reranked[:k]], audit



