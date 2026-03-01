"""
crawler.py — Async page fetcher for PartSelect product discovery.

Crawls category pages (Refrigerator-Parts, Dishwasher-Parts) to discover
product URLs, then fetches each product page's HTML.
"""

import asyncio
import re
from urllib.parse import urlsplit, urlunsplit, urljoin
from crawl4ai import AsyncWebCrawler
from bs4 import BeautifulSoup


# URL patterns
PRODUCT_URL_RE = re.compile(r"/PS\d+[A-Za-z0-9\-]*\.htm$", re.I)

# Defaults
DEFAULT_MAX_PAGES = 300
DEFAULT_RATE_DELAY = 0.5
DEFAULT_TIMEOUT = 20


def canonicalize(url: str) -> str:
    """Strip query string and fragment to avoid duplicate URLs."""
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc, p.path, "", ""))


def is_product_url(url: str) -> bool:
    """Check if a URL points to a PartSelect product detail page."""
    return PRODUCT_URL_RE.search(urlsplit(url).path or "") is not None


def _same_domain(url: str) -> bool:
    return urlsplit(url).netloc.endswith("partselect.com")


async def discover_product_links(
    category_url: str,
    max_pages: int = DEFAULT_MAX_PAGES,
    rate_delay: float = DEFAULT_RATE_DELAY,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[str]:
    """
    Crawl brand/subcategory pages under a category URL to collect product links.

    Follows pagination and brand sub-pages (e.g., /Whirlpool-Refrigerator-Parts.htm).
    Returns sorted list of unique product detail URLs.
    """
    base_prefix = "/Refrigerator-Parts" if "Refrigerator" in category_url else "/Dishwasher-Parts"

    visited: set[str] = set()
    queue: list[str] = [canonicalize(category_url)]
    product_links: set[str] = set()
    pages_crawled = 0

    async with AsyncWebCrawler() as crawler:
        while queue and pages_crawled < max_pages:
            url = canonicalize(queue.pop(0))
            if url in visited:
                continue
            visited.add(url)
            pages_crawled += 1

            try:
                res = await crawler.arun(url=url, timeout=timeout)
            except Exception:
                if rate_delay:
                    await asyncio.sleep(rate_delay)
                continue

            html = res.html or ""
            soup = BeautifulSoup(html, "lxml")

            # Collect product detail links from this page
            for a in soup.select("a[href]"):
                href = a.get("href") or ""
                full = urljoin("https://www.partselect.com", href)
                if _same_domain(full) and is_product_url(full):
                    product_links.add(canonicalize(full))

            # Discover brand/subcategory pages to crawl next
            # Use broad selector to catch both brand pages (/Admiral-Refrigerator-Parts.htm)
            # and category pages (/Refrigerator-Ice-Makers.htm)
            appliance_keyword = "Refrigerator" if "Refrigerator" in category_url else "Dishwasher"
            for a in soup.select("a[href]"):
                href = a.get("href") or ""
                full = urljoin("https://www.partselect.com", href)
                path = urlsplit(full).path or ""
                if not _same_domain(full):
                    continue
                # Must contain the appliance name, end in .htm, and not be a product page
                if appliance_keyword in path and path.endswith(".htm") and not is_product_url(full):
                    full = canonicalize(full)
                    if "PageSize=" not in full:
                        sep = "&" if "?" in full else "?"
                        full = f"{full}{sep}PageSize=100"
                    if full not in visited and full not in queue:
                        queue.append(full)

            # Follow pagination links
            for a in soup.select(".pagination a[href], a[rel='next'], a[href*='page='], a[href*='Page=']"):
                href = a.get("href") or ""
                full = urljoin("https://www.partselect.com", href)
                if not _same_domain(full):
                    continue
                if appliance_keyword in full:
                    full = canonicalize(full)
                    if "PageSize=" not in full:
                        sep = "&" if "?" in full else "?"
                        full = f"{full}{sep}PageSize=100"
                    if full not in visited and full not in queue:
                        queue.append(full)

            if rate_delay:
                await asyncio.sleep(rate_delay)

    return sorted(product_links)


async def fetch_product_html(
    urls: list[str],
    rate_delay: float = DEFAULT_RATE_DELAY,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[dict]:
    """
    Fetch HTML for a list of product URLs.
    Returns list of {"url": str, "html": str} dicts (skips failures).
    """
    results = []
    async with AsyncWebCrawler() as crawler:
        for url in urls:
            try:
                res = await crawler.arun(url=url, timeout=timeout)
                if res.html:
                    results.append({"url": url, "html": res.html})
            except Exception:
                pass
            if rate_delay:
                await asyncio.sleep(rate_delay)
    return results
