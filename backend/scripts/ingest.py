"""
ingest.py — Build ChromaDB vector collections and SQLite FTS5 index from JSONL data.

Usage:
    python -m scripts.ingest                    # build both stores
    python -m scripts.ingest --step chroma      # only vector DB
    python -m scripts.ingest --step fts         # only full-text search
    python -m scripts.ingest --test-query "ice maker filter"  # test query after build

Reads from data/refrigerator_products.jsonl and data/dishwasher_products.jsonl.
"""

import argparse
import sqlite3
from pathlib import Path
import orjson
from sentence_transformers import SentenceTransformer
import chromadb


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHROMA_DIR = DATA_DIR / "chroma"
FTS_DB_PATH = DATA_DIR / "fts.sqlite"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("rb") as f:
        for line in f:
            rows.append(orjson.loads(line))
    return rows


def _normalize_id(s: str) -> str:
    """Uppercase alphanumeric only — for keymap lookups."""
    if not s:
        return ""
    return "".join(ch for ch in s.upper() if ch.isalnum())


def _field_passages(product: dict) -> list[tuple[str, str]]:
    """
    Generate multiple text passages per product for embedding.
    Each passage captures a different aspect of the product.
    """
    title_p = " | ".join(filter(None, [
        product.get("title", ""),
        product.get("brand", ""),
        product.get("appliance", ""),
    ]))
    specs_p = " | ".join(product.get("specs") or [])[:2000]
    models = product.get("compatible_models") or []
    fit_p = ("Fits: " + ", ".join(models[:120])) if models else ""
    desc_p = (product.get("description") or "")[:2000]
    symptoms = product.get("symptoms") or []
    symptom_p = ("Symptoms: " + ", ".join(symptoms[:20])) if symptoms else ""

    passages = []
    if title_p:
        passages.append(("title", title_p))
    if specs_p:
        passages.append(("specs", specs_p))
    if fit_p:
        passages.append(("fit", fit_p))
    if desc_p:
        passages.append(("desc", desc_p))
    if symptom_p:
        passages.append(("symptoms", symptom_p))
    return passages


# --------------- ChromaDB Builder ---------------

def build_chroma(products: list[dict]):
    """Build two ChromaDB collections (refrigerator + dishwasher) from product data."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Group by appliance, deduplicate by product ID
    by_appliance = {}
    for p in products:
        app = (p.get("appliance") or "unknown").lower()
        pid = p.get("id") or p.get("partselect_number") or p.get("url")
        if not pid:
            continue
        key = (app, pid)
        if key not in by_appliance:
            by_appliance.setdefault(app, {})[pid] = p
        
    model = SentenceTransformer(EMBED_MODEL)

    for appliance, prods_dict in by_appliance.items():
        prods = list(prods_dict.values())
        collection_name = f"partselect_{appliance}"
        print(f"[ChromaDB] Building collection '{collection_name}' with {len(prods)} products...")

        col = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        ids, docs, metas = [], [], []
        for p in prods:
            pid = p.get("id") or p.get("partselect_number") or p.get("url")
            base_meta = {
                "product_id": pid,
                "url": p.get("url"),
                "appliance": p.get("appliance"),
                "brand": p.get("brand"),
                "title": p.get("title"),
                "partselect_number": p.get("partselect_number"),
                "manufacturer_part_number": p.get("manufacturer_part_number"),
                "price": p.get("price"),
                "availability": p.get("availability"),
            }
            for field, text in _field_passages(p):
                ids.append(f"{pid}#{field}")
                docs.append(text)
                m = dict(base_meta)
                m["field"] = field
                metas.append(m)

        # Embed all passages
        print(f"[ChromaDB] Embedding {len(docs)} passages...")
        vecs = model.encode(docs, normalize_embeddings=True, show_progress_bar=True)

        # Upsert in chunks
        CHUNK = 1000
        for i in range(0, len(ids), CHUNK):
            col.upsert(
                ids=ids[i:i + CHUNK],
                documents=docs[i:i + CHUNK],
                metadatas=metas[i:i + CHUNK],
                embeddings=[v.tolist() for v in vecs[i:i + CHUNK]],
            )

        print(f"[ChromaDB] '{collection_name}': {len(ids)} passages indexed.")


# --------------- SQLite FTS5 Builder ---------------

def build_fts(products: list[dict]):
    """Build SQLite database with products table, FTS5 virtual table, and keymap."""
    if FTS_DB_PATH.exists():
        FTS_DB_PATH.unlink()

    con = sqlite3.connect(FTS_DB_PATH)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=OFF;")

    # Structured products table — single source of truth for all product data
    con.execute("""
        CREATE TABLE products (
            id TEXT PRIMARY KEY,
            url TEXT,
            appliance TEXT,
            title TEXT,
            brand TEXT,
            partselect_number TEXT,
            manufacturer_part_number TEXT,
            price REAL,
            availability TEXT,
            description TEXT,
            specs TEXT,
            compatible_models TEXT,
            symptoms TEXT
        )
    """)

    # FTS5 virtual table for full-text search
    con.execute("""
        CREATE VIRTUAL TABLE products_fts USING fts5(
            id, appliance, title, brand,
            partselect_number, manufacturer_part_number,
            specs, description, compatible_models,
            replaces, symptoms,
            content=''
        )
    """)

    # Keymap for exact PS#/MPN lookups
    con.execute("CREATE TABLE keymap (ps TEXT, mpn TEXT, id TEXT, PRIMARY KEY(ps, mpn))")
    con.execute("CREATE INDEX idx_keymap_ps ON keymap(ps)")
    con.execute("CREATE INDEX idx_keymap_mpn ON keymap(mpn)")

    print(f"[FTS] Indexing {len(products)} products...")
    for p in products:
        pid = p["id"]
        ps = p.get("partselect_number") or ""
        mpn = p.get("manufacturer_part_number") or ""
        specs = " | ".join(p.get("specs") or [])
        desc = p.get("description") or ""
        models = ", ".join(p.get("compatible_models") or [])
        replaces = ", ".join(p.get("replaces") or [])
        symptoms = ", ".join(p.get("symptoms") or [])

        con.execute(
            "INSERT OR REPLACE INTO products VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (pid, p.get("url"), p.get("appliance"), p.get("title"),
             p.get("brand"), ps, mpn, p.get("price"), p.get("availability"),
             desc, specs, models, symptoms),
        )

        con.execute(
            "INSERT INTO products_fts(id, appliance, title, brand, "
            "partselect_number, manufacturer_part_number, specs, description, "
            "compatible_models, replaces, symptoms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (pid, p.get("appliance"), p.get("title"), p.get("brand"),
             ps, mpn, specs, desc, models, replaces, symptoms),
        )

        nps = _normalize_id(ps)
        nmpn = _normalize_id(mpn)
        if nps or nmpn:
            con.execute(
                "INSERT OR REPLACE INTO keymap(ps, mpn, id) VALUES (?,?,?)",
                (nps, nmpn, pid),
            )

    con.commit()
    con.close()
    print(f"[FTS] Database built at {FTS_DB_PATH}")


# --------------- Main ---------------

def main():
    ap = argparse.ArgumentParser(description="Build vector DB and FTS index from JSONL data")
    ap.add_argument("--step", choices=["chroma", "fts", "both"], default="both")
    ap.add_argument("--test-query", type=str, default="", help="Run a test query after building")
    args = ap.parse_args()

    # Load all products from JSONL files
    products = []
    for jsonl_file in ["refrigerator_products.jsonl", "dishwasher_products.jsonl"]:
        path = DATA_DIR / jsonl_file
        if path.exists():
            loaded = _load_jsonl(path)
            products.extend(loaded)
            print(f"Loaded {len(loaded)} products from {jsonl_file}")
        else:
            print(f"Warning: {path} not found, skipping")

    if not products:
        print("No products found. Run the scraper first.")
        return

    print(f"Total: {len(products)} products to index\n")

    if args.step in ("chroma", "both"):
        build_chroma(products)

    if args.step in ("fts", "both"):
        build_fts(products)

    if args.test_query:
        print(f"\n--- Test query: '{args.test_query}' ---")
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        model = SentenceTransformer(EMBED_MODEL)
        qvec = model.encode([args.test_query], normalize_embeddings=True).tolist()

        for coll_name in ["partselect_refrigerator", "partselect_dishwasher"]:
            try:
                col = client.get_collection(coll_name)
                res = col.query(query_embeddings=qvec, n_results=3, include=["metadatas", "distances"])
                print(f"\n[{coll_name}]")
                for i in range(len(res["ids"][0])):
                    md = res["metadatas"][0][i]
                    print(f"  {md.get('title')} | PS:{md.get('partselect_number')} | dist:{res['distances'][0][i]:.3f}")
            except Exception as e:
                print(f"  Collection '{coll_name}' not found: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
