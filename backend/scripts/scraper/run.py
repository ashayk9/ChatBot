"""
run.py — Orchestrates the scraping pipeline.

Usage:
    python -m scripts.scraper.run                    # scrape both categories
    python -m scripts.scraper.run --appliance fridge  # scrape only refrigerator
    python -m scripts.scraper.run --appliance dish    # scrape only dishwasher
    python -m scripts.scraper.run --max-products 50   # limit products per category
"""

import asyncio
import argparse
from pathlib import Path
from tqdm import tqdm
import orjson

from .crawler import discover_product_links, fetch_product_html, canonicalize
from .parser import parse_product_page


# PartSelect category URLs
CATEGORIES = {
    "Refrigerator": "https://www.partselect.com/Refrigerator-Parts.htm",
    "Dishwasher": "https://www.partselect.com/Dishwasher-Parts.htm",
}

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def _write_jsonl(path: Path, records: list[dict]):
    """Write records as newline-delimited JSON."""
    with path.open("wb") as f:
        for r in records:
            f.write(orjson.dumps(r) + b"\n")


async def scrape_category(
    appliance: str,
    category_url: str,
    max_products: int = 3000,
    max_discovery_pages: int = 300,
    rate_delay: float = 0.5,
) -> list[dict]:
    """
    Scrape all products for one appliance category.

    1. Discover product URLs by crawling category/brand/pagination pages
    2. Fetch each product page HTML
    3. Parse HTML into product dicts
    4. Deduplicate and quality-gate (must have title + part number)
    """
    print(f"\n[{appliance}] Discovering product links...")
    links = await discover_product_links(
        category_url,
        max_pages=max_discovery_pages,
        rate_delay=rate_delay,
    )
    print(f"[{appliance}] Found {len(links)} product URLs")

    if max_products and len(links) > max_products:
        links = links[:max_products]
        print(f"[{appliance}] Capped to {max_products} products")

    print(f"[{appliance}] Fetching product pages...")
    pages = await fetch_product_html(links, rate_delay=rate_delay)
    print(f"[{appliance}] Fetched {len(pages)} pages successfully")

    # Parse each page
    products = []
    for page in tqdm(pages, desc=f"Parsing {appliance}"):
        product = parse_product_page(page["html"], page["url"], appliance)
        if product:
            products.append(product)

    # Deduplicate by product ID
    seen = set()
    deduped = []
    for p in products:
        if p["id"] not in seen:
            seen.add(p["id"])
            deduped.append(p)

    print(f"[{appliance}] {len(deduped)} unique products after dedup (from {len(products)} parsed)")
    return deduped


async def main(appliances: list[str], max_products: int, rate_delay: float):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_products = []
    for appliance in appliances:
        url = CATEGORIES[appliance]
        products = await scrape_category(
            appliance=appliance,
            category_url=url,
            max_products=max_products,
            rate_delay=rate_delay,
        )
        all_products.extend(products)

        # Write per-appliance JSONL
        out_path = DATA_DIR / f"{appliance.lower()}_products.jsonl"
        _write_jsonl(out_path, products)
        print(f"[{appliance}] Saved {len(products)} products to {out_path}")

    # Also write combined file
    combined_path = DATA_DIR / "all_products.jsonl"
    _write_jsonl(combined_path, all_products)
    print(f"\nTotal: {len(all_products)} products saved to {combined_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Scrape PartSelect product data")
    ap.add_argument("--appliance", choices=["fridge", "dish", "both"], default="both",
                    help="Which category to scrape")
    ap.add_argument("--max-products", type=int, default=3000,
                    help="Max products per category")
    ap.add_argument("--rate-delay", type=float, default=0.5,
                    help="Delay between requests in seconds")
    args = ap.parse_args()

    if args.appliance == "fridge":
        targets = ["Refrigerator"]
    elif args.appliance == "dish":
        targets = ["Dishwasher"]
    else:
        targets = ["Refrigerator", "Dishwasher"]

    asyncio.run(main(targets, args.max_products, args.rate_delay))
