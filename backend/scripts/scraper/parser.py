"""
parser.py — Extract structured product data from PartSelect HTML pages.

Takes raw HTML and returns a product dict with all fields needed for
the vector DB and FTS index.
"""

import json
import re
from typing import Optional
from bs4 import BeautifulSoup


# Regex patterns for extracting part numbers and prices
CURRENCY_RE = re.compile(r"\$?\s*([0-9][\d,]*(?:\.\d{2})?)")
PS_NUM_RE = re.compile(r"PartSelect\s+Number\s+(PS[\w-]+)", re.I)
MFG_NUM_RE = re.compile(r"Manufacturer\s+Part\s+Number\s+([\w-]+)", re.I)
PS_ANCHOR_RE = re.compile(r"/PS\d+.*\.htm", re.I)

# Model number extraction
MODEL_TOKEN_RE = re.compile(r"\b[A-Z0-9]{3,}[A-Z0-9\-]{1,}\b")
MODEL_IGNORE = {
    "PARTSELECT", "REFRIGERATOR", "DISHWASHER", "FREEZER", "WASHER", "DRYER",
    "OEM", "MODEL", "MODELS", "IN", "STOCK", "USA", "PART", "PARTS", "DOOR",
    "BIN", "VIDEO", "HOME", "HELP", "CART", "SIGN", "FREE", "SHIPPING",
}


def _clean(s: Optional[str]) -> str:
    """Collapse whitespace and strip."""
    if not s:
        return ""
    return re.sub(r"\s+", " ", s).strip()


def _page_text(soup: BeautifulSoup) -> str:
    """Get all visible text from a soup object."""
    return " ".join(soup.get_text(" ", strip=True).split())


def _extract_json_ld(soup: BeautifulSoup) -> dict:
    """Extract Product schema from JSON-LD script tags."""
    for tag in soup.select('script[type="application/ld+json"]'):
        try:
            blob = json.loads(tag.string)
            items = blob if isinstance(blob, list) else [blob]
            for item in items:
                types = item.get("@type", "")
                is_product = ("Product" in types) if isinstance(types, list) else (types == "Product")
                if not is_product:
                    continue

                offers = item.get("offers", {})
                if isinstance(offers, list):
                    offers = offers[0] if offers else {}

                brand = item.get("brand", {})
                brand_name = brand.get("name") if isinstance(brand, dict) else brand

                images = item.get("image")
                image = images[0] if isinstance(images, list) and images else (images if isinstance(images, str) else None)

                return {
                    "title": _clean(item.get("name")),
                    "description": _clean(item.get("description")),
                    "brand": _clean(brand_name),
                    "price_raw": str(offers.get("price") or offers.get("lowPrice") or ""),
                    "sku": _clean(item.get("sku") or item.get("mpn")),
                    "image": image,
                }
        except Exception:
            continue
    return {}


def _extract_price(soup: BeautifulSoup, jl_price_raw: str = "") -> Optional[float]:
    """Try to extract price from JSON-LD, then semantic tags, then page text."""
    # From JSON-LD
    if jl_price_raw:
        m = CURRENCY_RE.search(jl_price_raw)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                pass

    # From semantic markup
    tag = soup.select_one('[itemprop="price"], meta[itemprop="price"], .price, .product-price')
    if tag:
        val = tag.get("content") or tag.get_text(" ", strip=True)
        m = CURRENCY_RE.search(val)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                pass

    return None


def _extract_availability(soup: BeautifulSoup) -> str:
    """Determine stock status from page text."""
    text = _page_text(soup)
    if re.search(r"\bIn Stock\b", text, re.I):
        return "in_stock"
    if re.search(r"Out of Stock|Backordered", text, re.I):
        return "out_of_stock"
    return "unknown"


def _extract_part_numbers(soup: BeautifulSoup) -> tuple[Optional[str], Optional[str]]:
    """Extract (PartSelect number, Manufacturer part number) from page."""
    text = _page_text(soup)
    ps_num = None
    mfg_num = None

    m = PS_NUM_RE.search(text)
    if m:
        ps_num = m.group(1).strip()

    m = MFG_NUM_RE.search(text)
    if m:
        mfg_num = m.group(1).strip()

    # Fallback: look for PS numbers in anchor hrefs
    if not ps_num:
        for a in soup.select("a[href]"):
            if PS_ANCHOR_RE.search(a.get("href", "")):
                txt = a.get_text(strip=True)
                if txt and txt.upper().startswith("PS"):
                    ps_num = txt
                    break

    # Fallback: look for MFG number near its label
    if not mfg_num:
        label = soup.find(string=re.compile(r"Manufacturer\s+Part\s+Number", re.I))
        if label and label.parent:
            nxt = label.parent.find_next(string=re.compile(r"[A-Za-z0-9-]{4,}"))
            if nxt:
                token = nxt.strip()
                if not token.upper().startswith("PS"):
                    mfg_num = token

    return ps_num, mfg_num


def _extract_brand(soup: BeautifulSoup, jl_brand: str = "") -> str:
    """Extract brand, with fallback to 'Manufactured by' text on page."""
    if jl_brand:
        return jl_brand

    # Fallback: look for "Manufactured by X" pattern
    text = _page_text(soup)
    m = re.search(r"Manufactured\s+by\s+(\w+)", text, re.I)
    if m:
        return m.group(1).strip()

    # Fallback: itemprop="brand"
    tag = soup.select_one('[itemprop="brand"]')
    if tag:
        return _clean(tag.get("content") or tag.get_text(strip=True))

    return ""


def _extract_compatible_models(soup: BeautifulSoup) -> list[str]:
    """
    Extract model numbers this part is compatible with.

    Looks specifically for the Model Cross Reference section on PartSelect pages,
    which contains the actual appliance model numbers (not part numbers).
    """
    # Strategy 1: Look for the "Model Cross Reference" section specifically
    # PartSelect pages have a dedicated section with model numbers in a list/table
    models = set()

    # Find headings or anchors that indicate the model cross reference section
    for heading in soup.find_all(string=re.compile(r"Model Cross Reference|This part fits|Compatible Models", re.I)):
        parent = heading.parent if heading.parent else heading
        # Walk up to find the containing section
        section = parent
        for _ in range(5):
            if section.parent:
                section = section.parent
            else:
                break

        # Grab model numbers from links and text in this section
        for a in section.find_all("a"):
            txt = _clean(a.get_text(strip=True))
            # Model numbers are typically 5+ chars, alphanumeric with possible dashes
            if txt and len(txt) >= 5 and re.match(r"^[A-Z0-9][-A-Z0-9]{3,}$", txt, re.I):
                if txt.upper() not in MODEL_IGNORE and not txt.upper().startswith("PS"):
                    models.add(txt)

        # Also check plain text tokens in the section
        section_text = section.get_text(" ", strip=True)
        for tok in MODEL_TOKEN_RE.findall(section_text):
            if (tok.upper() not in MODEL_IGNORE
                    and not tok.upper().startswith("PS")
                    and len(tok) >= 5):
                models.add(tok)

    # Strategy 2: Fallback — look for "Fits" sections
    if not models:
        for sect in soup.find_all(string=re.compile(r"\bFits\b|This part fits", re.I)):
            try:
                block = sect.parent.get_text(" ", strip=True)
                for tok in MODEL_TOKEN_RE.findall(block):
                    if (tok.upper() not in MODEL_IGNORE
                            and not tok.upper().startswith("PS")
                            and len(tok) >= 5):
                        models.add(tok)
            except Exception:
                continue

    # Filter out part numbers that look like MPNs (pure digits or short codes)
    # Real model numbers usually have a mix of letters and digits
    filtered = [m for m in models if re.search(r"[A-Za-z]", m) and re.search(r"\d", m)]

    return sorted(filtered)[:200]


def _extract_symptoms(soup: BeautifulSoup) -> list[str]:
    """
    Extract symptom descriptions from the Troubleshooting section.

    PartSelect pages have a specific "This part fixes the following symptoms:" section.
    We target that specifically to avoid grabbing garbage from reviews, repair stories, etc.
    """
    symptoms = []

    # Strategy 1: Look for "This part fixes the following symptoms" specifically
    marker = soup.find(string=re.compile(r"This part fixes the following symptoms|fixes these symptoms", re.I))
    if marker:
        parent = marker.parent if marker.parent else marker
        # The symptoms are usually in a list right after this text
        ul = parent.find_next("ul")
        if ul:
            for li in ul.find_all("li", recursive=False)[:10]:
                txt = _clean(li.get_text(strip=True))
                # Filter out garbage: must be short, no names/locations, no navigation
                if (txt and 5 < len(txt) < 80
                        and "Prev" not in txt and "Next" not in txt
                        and "from" not in txt  # customer names like "John from CITY, ST"
                        and "OEM" not in txt
                        and "warranty" not in txt.lower()
                        and "Difficulty" not in txt
                        and "Tools:" not in txt):
                    symptoms.append(txt)
        return _dedupe(symptoms)

    # Strategy 2: Look for "Troubleshooting" heading, then find symptom list
    for heading in soup.find_all(string=re.compile(r"^Troubleshooting$", re.I)):
        parent = heading.parent if heading.parent else heading
        # Walk up to section level
        section = parent
        for _ in range(3):
            if section.parent:
                section = section.parent

        # Find "fixes" text within this section
        fixes = section.find(string=re.compile(r"fixes|symptoms", re.I))
        if fixes:
            ul = fixes.find_next("ul") if hasattr(fixes, "find_next") else None
            if not ul:
                ul = section.find("ul")
            if ul:
                for li in ul.find_all("li", recursive=False)[:10]:
                    txt = _clean(li.get_text(strip=True))
                    if (txt and 5 < len(txt) < 80
                            and "Prev" not in txt and "Next" not in txt
                            and "from" not in txt
                            and "OEM" not in txt):
                        symptoms.append(txt)

    return _dedupe(symptoms)


def _dedupe(items: list[str]) -> list[str]:
    """Deduplicate a list preserving order."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def parse_product_page(html: str, url: str, appliance: str) -> Optional[dict]:
    """
    Parse a PartSelect product page HTML into a product dict.

    Returns None if the page doesn't contain a valid product.
    """
    soup = BeautifulSoup(html, "lxml")

    # Focus on main content area to avoid nav/footer noise
    main = soup.select_one("#content, main, .product-detail, .ps-product") or soup

    # JSON-LD structured data
    jl = _extract_json_ld(soup)

    # Title
    h1 = main.select_one("h1") or soup.select_one("h1")
    title = jl.get("title") or _clean(h1.get_text(" ", strip=True) if h1 else "")
    if not title:
        return None

    # Part numbers
    ps_num, mfg_num = _extract_part_numbers(soup)

    # Quality gate: must have at least one part number
    if not ps_num and not mfg_num:
        return None

    # Specs
    specs = [
        _clean(li.get_text(" ", strip=True))
        for li in main.select(".specs li, .product-specs li, .ps-bullets li, article ul li")
    ][:12]

    # Description
    desc_el = main.select_one(".product-description, [itemprop='description'], article p")
    description = jl.get("description") or _clean(desc_el.get_text(" ", strip=True) if desc_el else "")

    # Breadcrumbs
    crumbs = [_clean(a.get_text(" ", strip=True)) for a in soup.select("nav.breadcrumb a, .breadcrumb a")]
    category_path = [c for c in crumbs if c and "Home" not in c][:5]

    # Rating
    rating = None
    rr = soup.select_one('[itemprop="ratingValue"], .rating-value')
    if rr:
        try:
            rating = float(re.sub(r"[^0-9.]", "", rr.get("content") or rr.get_text(strip=True)))
        except (ValueError, TypeError):
            pass

    review_count = None
    rc = soup.select_one('[itemprop="reviewCount"], .review-count')
    if rc:
        try:
            review_count = int(re.sub(r"[^\d]", "", rc.get("content") or rc.get_text(strip=True)))
        except (ValueError, TypeError):
            pass

    # Build product ID: prefer PS number, then MFG, then URL slug
    product_id = ps_num or mfg_num or re.sub(r"[^a-z0-9]+", "-", url.lower())[:120]

    return {
        "id": product_id,
        "url": url,
        "appliance": appliance,
        "title": title,
        "brand": _extract_brand(soup, jl.get("brand", "")),
        "partselect_number": ps_num,
        "manufacturer_part_number": mfg_num,
        "price": _extract_price(soup, jl.get("price_raw", "")),
        "currency": "USD",
        "availability": _extract_availability(soup),
        "category_path": category_path,
        "image": jl.get("image"),
        "rating": rating,
        "review_count": review_count,
        "description": description,
        "specs": specs,
        "compatible_models": _extract_compatible_models(main),
        "symptoms": _extract_symptoms(main),
    }
