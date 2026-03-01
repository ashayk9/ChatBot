"""
retriever.py — Hybrid search: Exact ID + BM25 FTS + Dense Vector + Cross-Encoder Re-rank.

This is the core search component. It combines three search strategies to handle
different query types (part numbers, keywords, natural language descriptions),
then uses a cross-encoder to produce a final relevance ranking.
"""

import re
import sqlite3
import logging
from pathlib import Path

logger = logging.getLogger("retriever")

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

from . import config

# ---------- Regex patterns for extracting identifiers from queries ----------
PS_RE = re.compile(r"\bPS\d+\b", re.I)
MODEL_RE = re.compile(r"\b[A-Z0-9]{4,}[-A-Z0-9]*\b", re.I)
MPN_RE = re.compile(r"\b[A-Z0-9]{3,}[-]?[A-Z0-9]{3,}\b", re.I)


def _normalize_id(s: str) -> str:
    """Uppercase alphanumeric only — matches keymap normalization in ingest.py."""
    return "".join(ch for ch in s.upper() if ch.isalnum())


def _route_appliance(query: str) -> str:
    """Guess appliance type from query text. Used when guardrail hint is 'unknown'."""
    q = (query or "").lower()
    if "dishwasher" in q:
        return "dishwasher"
    if "refrigerator" in q or "fridge" in q:
        return "refrigerator"
    return "unknown"


class HybridRetriever:
    """
    Combines three search strategies with cross-encoder re-ranking.

    Unlike the reference (module-level globals), this is a class that takes
    config in __init__ — making it testable and configurable.
    """

    def __init__(
        self,
        chroma_dir: str = None,
        fts_db_path: str = None,
        dense_model: str = None,
        reranker_model: str = None,
    ):
        chroma_dir = chroma_dir or config.CHROMA_DIR
        fts_db_path = fts_db_path or config.FTS_DB_PATH
        dense_model = dense_model or config.DENSE_MODEL
        reranker_model = reranker_model or config.RERANKER_MODEL

        # ChromaDB collections
        self._chroma = chromadb.PersistentClient(path=chroma_dir)
        self._ref_col = self._chroma.get_collection(config.REFRIGERATOR_COLLECTION)
        self._dish_col = self._chroma.get_collection(config.DISHWASHER_COLLECTION)

        # FTS database path
        self._fts_path = Path(fts_db_path)

        # ML models
        self._embedder = SentenceTransformer(dense_model)
        self._reranker = CrossEncoder(reranker_model)

    def search(self, query: str, appliance_hint: str = "unknown", k: int = 8) -> list[dict]:
        """
        Main entry point. Runs all three search methods, merges results,
        enriches FIRST (so re-ranker has full context), then re-ranks, returns top-k.
        """
        query = str(query or "")
        if not query.strip():
            return []

        # Run all three search strategies with reduced candidate pools
        exact_results = self._exact_lookup(query)
        bm25_results = self._bm25_search(query, appliance_hint, top_n=30)
        dense_results = self._dense_search(query, appliance_hint, top_n=30)

        # Merge into a single candidate pool by product ID
        pool = {}

        def add(pid, score, source, meta=None):
            if not pid:
                return
            if pid not in pool:
                pool[pid] = {"id": pid, "score": 0.0, "sources": [], "meta": meta or {}}
            pool[pid]["score"] = max(pool[pid]["score"], score)
            pool[pid]["sources"].append(source)
            if meta:
                pool[pid]["meta"].update(meta)

        for pid, score in exact_results:
            add(pid, score, "exact")

        for pid, score in bm25_results:
            add(pid, score, "bm25")

        for pid, score, meta in dense_results:
            add(pid, score, "dense", meta)

        if not pool:
            return []

        # Hard-filter by appliance type (BM25 FTS filtering can be unreliable)
        if appliance_hint in ("refrigerator", "dishwasher"):
            filtered = {}
            for pid, item in pool.items():
                if "exact" in item["sources"]:
                    filtered[pid] = item
                    continue
                item_app = (item["meta"].get("appliance") or "").lower()
                if not item_app:
                    item_app = self._get_appliance(pid)
                if item_app == appliance_hint or item_app == "":
                    filtered[pid] = item
            pool = filtered if filtered else pool

        if not pool:
            return []

        # ENRICH BEFORE re-ranking so the cross-encoder has full product context
        enriched_pool = {}
        for pid, item in pool.items():
            enriched_pool[pid] = self._enrich(item)

        # Cross-encoder re-ranking with RICH text (title + description + symptoms)
        pairs = []
        pids = []
        for pid, item in enriched_pool.items():
            text = " | ".join(filter(None, [
                item.get("title", ""),
                item.get("brand", ""),
                (item.get("description") or "")[:300],
                (item.get("symptoms") or "")[:200],
            ])) or str(pid)
            pairs.append([query, text])
            pids.append(pid)

        import math
        raw_rerank = self._reranker.predict(pairs).tolist()
        rerank_scores = [1.0 / (1.0 + math.exp(-s)) for s in raw_rerank]

        # Normalize initial scores to [0, 1]
        initial_scores = [pool[pid]["score"] for pid in pids]
        max_init = max(initial_scores) if initial_scores else 1.0
        norm_initial = [s / (max_init or 1.0) for s in initial_scores]

        # Weighted combination: 40% initial retrieval, 60% re-ranker
        ranked = []
        for pid, norm_init, rerank_score in zip(pids, norm_initial, rerank_scores):
            enriched = enriched_pool[pid]
            enriched["score"] = pool[pid]["score"]
            enriched["rerank_score"] = rerank_score
            enriched["combined"] = 0.4 * norm_init + 0.6 * rerank_score
            enriched["sources"] = pool[pid]["sources"]
            ranked.append(enriched)

        ranked.sort(key=lambda x: x["combined"], reverse=True)
        results = ranked[:k]

        logger.info(f"RETRIEVAL for '{query}' (hint={appliance_hint}):")
        logger.info(f"  Exact: {len(exact_results)} | BM25: {len(bm25_results)} | Dense: {len(dense_results)} | Pool: {len(pool)} | After filter: {len(enriched_pool)}")
        for i, r in enumerate(results):
            logger.info(f"  [{i+1}] {r.get('title', '?')[:50]} | PS:{r.get('partselect_number')} | score:{r.get('combined', 0):.3f} | sources:{r.get('sources')}")

        return results

    def _get_appliance(self, pid: str) -> str:
        """Quick lookup of appliance type from SQLite for hard filtering."""
        if not self._fts_path.exists():
            return ""
        con = sqlite3.connect(self._fts_path)
        try:
            row = con.execute("SELECT appliance FROM products WHERE id=?", (pid,)).fetchone()
            return (row[0] or "").lower() if row else ""
        finally:
            con.close()


    # ---------- Strategy 1: Exact ID Lookup ----------

    def _exact_lookup(self, query: str) -> list[tuple[str, float]]:
        """
        Extract PS numbers, model numbers, and MPNs from the query via regex.
        Look them up in the SQLite keymap table for instant exact matches.
        Returns list of (product_id, score) tuples.
        """
        ps_matches = PS_RE.findall(query)
        model_matches = MODEL_RE.findall(query)
        mpn_matches = MPN_RE.findall(query)
        keys = {_normalize_id(x) for x in (ps_matches + model_matches + mpn_matches)}

        if not keys or not self._fts_path.exists():
            return []

        results = {}
        con = sqlite3.connect(self._fts_path)
        try:
            for k in keys:
                for row in con.execute("SELECT id FROM keymap WHERE ps=? OR mpn=?", (k, k)):
                    results[row[0]] = config.EXACT_SCORE
        finally:
            con.close()

        return list(results.items())

    # ---------- Strategy 2: BM25 Full-Text Search ----------

    def _bm25_search(self, query: str, appliance_hint: str, top_n: int = 30) -> list[tuple[str, float]]:
        """
        Run FTS5 MATCH query against the products_fts table.
        Searches across all text fields (title, brand, specs, description, etc.).
        Returns list of (product_id, normalized_score) tuples.
        """
        if not self._fts_path.exists():
            return []

        # Clean query for FTS5 MATCH safety
        q_clean = self._sanitize_fts_query(query)
        if not q_clean:
            return []

        # Build MATCH expression
        fields = ["title", "brand", "partselect_number", "manufacturer_part_number",
                   "specs", "description", "compatible_models", "replaces", "symptoms"]
        field_clauses = " OR ".join(f"{f}:{q_clean}" for f in fields)
        match_expr = f"({field_clauses})"

        if appliance_hint in ("refrigerator", "dishwasher"):
            app_val = appliance_hint.capitalize()
            match_expr = f"(appliance:{app_val}) AND {match_expr}"

        # Escape single quotes for SQL
        match_sql = match_expr.replace("'", "''")

        sql = f"""
            SELECT id, bm25(products_fts) AS rank
            FROM products_fts
            WHERE products_fts MATCH '{match_sql}'
            ORDER BY rank LIMIT {int(top_n)}
        """

        con = sqlite3.connect(self._fts_path)
        try:
            rows = list(con.execute(sql))
        except sqlite3.OperationalError:
            return []
        finally:
            con.close()

        if not rows:
            return []

        # BM25: lower = better → normalize to [0,1] where higher = better
        ranks = [r[1] for r in rows]
        max_rank = max(ranks) or 1.0
        return [
            (pid, config.BM25_BASE + config.BM25_SCALE * (1.0 - (rank / (max_rank + 1e-9))))
            for pid, rank in rows
        ]

    def _sanitize_fts_query(self, query: str) -> str:
        """Remove characters that break FTS5 MATCH syntax."""
        q = re.sub(r'["\']+', " ", query)
        q = q.replace(":", " ")
        q = re.sub(r"[^a-zA-Z0-9\s_-]+", " ", q)
        q = re.sub(r"\s+", " ", q).strip()
        return q[:200]

    # ---------- Strategy 3: Dense Vector Search ----------

    def _dense_search(self, query: str, appliance_hint: str, top_n: int = 30) -> list[tuple[str, float, dict]]:
        """
        Encode query with MiniLM, search the appropriate ChromaDB collection.
        Returns list of (product_id, score, metadata) tuples.
        """
        # Pick collection based on appliance hint
        if appliance_hint == "dishwasher":
            col = self._dish_col
        elif appliance_hint == "refrigerator":
            col = self._ref_col
        else:
            # Unknown — search both and merge
            return self._dense_search(query, "refrigerator", top_n // 2) + \
                   self._dense_search(query, "dishwasher", top_n // 2)

        vec = self._embedder.encode([query], normalize_embeddings=True).tolist()

        res = col.query(
            query_embeddings=vec,
            n_results=top_n,
            include=["metadatas", "distances", "documents"],
        )

        results = []
        for i in range(len(res["metadatas"][0])):
            meta = dict(res["metadatas"][0][i])
            doc = res["documents"][0][i] or ""
            meta["_doc"] = doc[:800]

            pid = (meta.get("product_id") or meta.get("partselect_number")
                   or meta.get("manufacturer_part_number") or meta.get("url"))
            dist = float(res["distances"][0][i])
            score = config.DENSE_SCALE * (1.0 - dist)
            results.append((pid, score, meta))

        return results

    # ---------- Enrichment ----------

    def _enrich(self, result: dict) -> dict:
        """
        Look up full product data from SQLite products table.
        Merges with any metadata already collected from ChromaDB.
        """
        pid = result["id"]
        meta = dict(result.get("meta", {}))

        if self._fts_path.exists():
            con = sqlite3.connect(self._fts_path)
            try:
                row = con.execute(
                    "SELECT url, appliance, title, brand, partselect_number, "
                    "manufacturer_part_number, price, availability, "
                    "description, specs, compatible_models, symptoms "
                    "FROM products WHERE id=?",
                    (pid,)
                ).fetchone()
                if row:
                    meta.update({
                        "url": row[0],
                        "appliance": row[1],
                        "title": row[2],
                        "brand": row[3],
                        "partselect_number": row[4],
                        "manufacturer_part_number": row[5],
                        "price": row[6],
                        "availability": row[7],
                        "description": row[8] or "",
                        "specs": row[9] or "",
                        "compatible_models": row[10] or "",
                        "symptoms": row[11] or "",
                    })
            finally:
                con.close()

        return {
            "id": pid,
            "score": result.get("combined", result.get("score", 0)),
            "sources": result.get("sources", []),
            **meta,
        }
