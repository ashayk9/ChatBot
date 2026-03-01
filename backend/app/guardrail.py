"""
guardrail.py — Scope classifier.

Determines if a user query is about refrigerator/dishwasher parts (in-scope)
or something else (out-of-scope). Also provides an appliance hint to guide retrieval.
"""

from .llm import LLMClient

SYSTEM_PROMPT = (
    "You are a strict gatekeeper for a PartSelect appliance parts assistant. "
    "The assistant ONLY helps with Refrigerator and Dishwasher PARTS. "
    "In-scope topics: part identification, compatibility, pricing, availability, "
    "installation guidance, troubleshooting symptoms, order support, returns/shipping. "
    "Out-of-scope: anything not about refrigerator or dishwasher parts "
    "(other appliances, general knowledge, personal advice, etc). "
    "Respond with JSON only."
)

USER_TEMPLATE = """Classify this user message for scope.

User message:
---
{query}
---

Return EXACT JSON:
{{
  "in_scope": true or false,
  "reason": "short reason",
  "appliance_hint": "refrigerator" or "dishwasher" or "unknown"
}}"""

OUT_OF_SCOPE_MSG = (
    "Sorry — I can only help with **Refrigerator** and **Dishwasher** parts "
    "on the PartSelect website. I can help you find parts, check compatibility, "
    "get installation guides, troubleshoot symptoms, and more. "
    "Please ask about a refrigerator or dishwasher part!"
)


class Guardrail:
    """Classifies user queries as in-scope or out-of-scope."""

    def __init__(self, llm: LLMClient):
        self._llm = llm

    async def classify(self, query: str) -> dict:
        """
        Returns dict with:
          - in_scope: bool
          - reason: str
          - appliance_hint: "refrigerator" | "dishwasher" | "unknown"

        Retries up to 2 times on parse failure before defaulting to out-of-scope.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(query=query)},
        ]

        # Try up to 3 times — Groq sometimes returns malformed JSON
        for attempt in range(3):
            result = await self._llm.chat_json(messages)

            if result and "in_scope" in result:
                in_scope = bool(result.get("in_scope", False))
                reason = result.get("reason", "")
                hint = str(result.get("appliance_hint", "unknown")).lower()
                if hint not in ("refrigerator", "dishwasher"):
                    hint = "unknown"
                return {
                    "in_scope": in_scope,
                    "reason": reason,
                    "appliance_hint": hint,
                }

        # All 3 attempts failed to parse — safe fallback
        return {
            "in_scope": False,
            "reason": "Classification failed after retries",
            "appliance_hint": "unknown",
        }
