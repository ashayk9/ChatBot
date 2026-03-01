"""
tools.py — Tool registry with OpenAI function-calling schemas.

Unlike the reference project where tools exist but the LLM never calls them,
our tools are registered as OpenAI function definitions. The LLM dynamically
decides which tool to call based on the user's query.
"""

import json
import sqlite3
from pathlib import Path
from . import config
from .retriever import HybridRetriever
from .context import build_product_summary


# OpenAI function-calling tool schemas
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "part_lookup",
            "description": "Look up a specific part by PartSelect number (PS#) or manufacturer part number. Returns full product details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_number": {"type": "string", "description": "The part number (e.g., PS11752778 or WPW10321304)"}
                },
                "required": ["part_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_compatibility",
            "description": "Check if a part is compatible with a specific appliance model number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_number": {"type": "string", "description": "The part number (PS# or MPN)"},
                    "model_number": {"type": "string", "description": "The appliance model number (e.g., WDT780SAEM1)"}
                },
                "required": ["part_number", "model_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_parts",
            "description": "Search for parts by keyword, description, or general query. Use when the user doesn't have a specific part number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "appliance_type": {"type": "string", "enum": ["refrigerator", "dishwasher", "unknown"], "description": "Appliance type filter"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_install_guide",
            "description": "Get installation instructions for a specific part.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_number": {"type": "string", "description": "The part number"}
                },
                "required": ["part_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_symptom",
            "description": "Find parts that fix a specific appliance symptom or problem (e.g., 'leaking', 'not cooling', 'ice maker not working').",
            "parameters": {
                "type": "object",
                "properties": {
                    "symptom": {"type": "string", "description": "The symptom or problem description"},
                    "appliance_type": {"type": "string", "enum": ["refrigerator", "dishwasher", "unknown"], "description": "Appliance type"}
                },
                "required": ["symptom"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_order",
            "description": "Create an order stub to add parts to cart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "part_number": {"type": "string"},
                                "quantity": {"type": "integer", "default": 1}
                            },
                            "required": ["part_number"]
                        },
                        "description": "Parts to add to cart"
                    }
                },
                "required": ["items"]
            }
        }
    },
]


class ToolRegistry:
    """Manages tool schemas and executes tool calls from the LLM."""

    def __init__(self, retriever: HybridRetriever, fts_db_path: str = None):
        self._retriever = retriever
        self._fts_path = Path(fts_db_path or config.FTS_DB_PATH)

    def get_schemas(self) -> list[dict]:
        """Return OpenAI function-calling tool schemas."""
        return TOOL_SCHEMAS

    async def execute(self, tool_name: str, arguments: dict) -> str:
        """Execute a tool by name. Returns JSON string for the LLM."""
        handlers = {
            "part_lookup": self._part_lookup,
            "check_compatibility": self._check_compatibility,
            "search_parts": self._search_parts,
            "get_install_guide": self._get_install_guide,
            "search_by_symptom": self._search_by_symptom,
            "create_order": self._create_order,
        }
        handler = handlers.get(tool_name)
        if not handler:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})

        try:
            result = handler(arguments)
            return json.dumps(result, default=str)
        except Exception as e:
            return json.dumps({"error": str(e)})

    def _part_lookup(self, args: dict) -> dict:
        pn = args.get("part_number", "")
        results = self._retriever.search(pn, k=1)
        if results:
            return {"found": True, "product": results[0]}
        return {"found": False, "message": f"Part {pn} not found in catalog."}

    def _check_compatibility(self, args: dict) -> dict:
        pn = args.get("part_number", "")
        model = args.get("model_number", "")
        results = self._retriever.search(pn, k=1)
        if not results:
            return {"compatible": None, "reason": f"Part {pn} not found.", "product": None}

        product = results[0]
        models_str = product.get("compatible_models", "")
        if isinstance(models_str, str):
            model_list = [m.strip() for m in models_str.split(",") if m.strip()]
        else:
            model_list = [str(m) for m in models_str]

        # Normalize for comparison: uppercase, strip dashes/spaces
        def normalize(s):
            return "".join(ch for ch in s.upper() if ch.isalnum())

        norm_input = normalize(model)
        compatible = False
        matched_model = None

        for m in model_list:
            norm_m = normalize(m)
            # Exact normalized match
            if norm_m == norm_input:
                compatible = True
                matched_model = m
                break
            # Partial match: input is a prefix of a stored model (e.g., WDT780SAEM matches WDT780SAEM1)
            if norm_m.startswith(norm_input) or norm_input.startswith(norm_m):
                compatible = True
                matched_model = m
                break

        reason = f"Model {matched_model or model} found in compatible models list" if compatible else "Model not found in compatible models list"

        return {
            "compatible": compatible,
            "reason": reason,
            "part_number": pn,
            "model_number": model,
            "matched_model": matched_model,
            "product": build_product_summary(product),
            "total_compatible_models": len(model_list),
            "compatible_models_sample": ", ".join(model_list[:20]),
        }

    def _search_parts(self, args: dict) -> dict:
        query = args.get("query", "")
        appliance = args.get("appliance_type", "unknown")
        results = self._retriever.search(query, appliance, k=3)
        return {
            "count": len(results),
            "products": [
                {
                    "title": r.get("title"),
                    "partselect_number": r.get("partselect_number"),
                    "price": r.get("price"),
                    "availability": r.get("availability"),
                    "url": r.get("url"),
                }
                for r in results
            ],
        }

    def _get_install_guide(self, args: dict) -> dict:
        pn = args.get("part_number", "")
        # Check for install guide files
        guides_dir = Path(config.DATA_DIR) / "install_guides"
        guide_path = guides_dir / f"{pn}.txt"
        if guide_path.exists():
            return {"found": True, "steps": guide_path.read_text(encoding="utf-8")}

        # Fallback: check if the product description has install info
        results = self._retriever.search(pn, k=1)
        if results:
            desc = results[0].get("description", "")
            return {
                "found": False,
                "message": f"No dedicated install guide for {pn}. Here's the product description which may help:",
                "description": desc,
                "url": results[0].get("url"),
            }
        return {"found": False, "message": f"Part {pn} not found."}

    def _search_by_symptom(self, args: dict) -> dict:
        symptom = args.get("symptom", "")
        appliance = args.get("appliance_type", "unknown")
        results = self._retriever.search(symptom, appliance, k=3)
        matched = []
        for r in results:
            matched.append({
                "title": r.get("title"),
                "partselect_number": r.get("partselect_number"),
                "manufacturer_part_number": r.get("manufacturer_part_number"),
                "price": r.get("price"),
                "availability": r.get("availability"),
                "url": r.get("url"),
                "description": (r.get("description") or "")[:300],
                "symptoms": r.get("symptoms", ""),
            })
        return {"count": len(matched), "symptom_query": symptom, "products": matched}

    def _create_order(self, args: dict) -> dict:
        items = args.get("items", [])
        lines = []
        total = 0.0
        for item in items:
            pn = item.get("part_number", "")
            qty = item.get("quantity", 1)
            results = self._retriever.search(pn, k=1)
            if not results:
                lines.append({"part_number": pn, "error": "Not found"})
                continue
            product = results[0]
            price = product.get("price") or 0.0
            subtotal = price * qty
            total += subtotal
            lines.append({
                "part_number": pn,
                "title": product.get("title"),
                "quantity": qty,
                "unit_price": price,
                "subtotal": round(subtotal, 2),
            })
        return {
            "order_id": f"ORD-{abs(hash(str(items))) % 10_000_000}",
            "lines": lines,
            "total": round(total, 2),
        }
