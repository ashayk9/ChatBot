"""
context.py — Formats retrieved product data into grounding prompts for the LLM.

The LLM should only answer based on this context — this is how we prevent hallucination.
"""


def build_grounding_context(results: list[dict]) -> str:
    """
    Format a list of retrieval results into a text block for the LLM system prompt.

    Each product gets a structured summary with all key fields.
    The LLM is instructed to use ONLY this context when answering.
    """
    if not results:
        return "No products found in the catalog for this query."

    sections = []
    for i, r in enumerate(results, 1):
        sections.append(_format_product(i, r))

    return "\n\n".join(sections)


def _format_product(index: int, product: dict) -> str:
    """Format a single product into a concise text block."""
    lines = [f"--- Product {index} ---"]

    title = product.get("title")
    if title:
        lines.append(f"Title: {title}")

    brand = product.get("brand")
    if brand:
        lines.append(f"Brand: {brand}")

    ps = product.get("partselect_number")
    if ps:
        lines.append(f"PartSelect #: {ps}")

    mpn = product.get("manufacturer_part_number")
    if mpn:
        lines.append(f"Manufacturer Part #: {mpn}")

    price = product.get("price")
    if price is not None:
        lines.append(f"Price: ${price:.2f}")

    avail = product.get("availability")
    if avail:
        lines.append(f"Availability: {avail}")

    url = product.get("url")
    if url:
        lines.append(f"URL: {url}")

    desc = product.get("description", "")
    if desc:
        lines.append(f"Description: {desc[:500]}")

    specs = product.get("specs", "")
    if specs:
        lines.append(f"Specs: {specs[:300]}")

    models = product.get("compatible_models", "")
    if models:
        lines.append(f"Compatible Models: {models[:500]}")

    symptoms = product.get("symptoms", "")
    if symptoms:
        lines.append(f"Symptoms: {symptoms[:300]}")

    return "\n".join(lines)


def build_product_summary(product: dict) -> str:
    """Short one-line summary for tool call responses."""
    parts = filter(None, [
        product.get("title"),
        f"PS:{product.get('partselect_number')}" if product.get("partselect_number") else None,
        f"${product['price']:.2f}" if product.get("price") is not None else None,
        product.get("availability"),
    ])
    return " | ".join(parts)
