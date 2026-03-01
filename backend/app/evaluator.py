"""
evaluator.py — Self-evaluation loop.

After the LLM generates a draft answer, this evaluator checks if the answer
is factually grounded in the retrieved context. If not, it provides hints
for the retry.
"""

from .llm import LLMClient

SYSTEM_PROMPT = (
    "You evaluate answers for a PartSelect parts assistant. "
    "Be strict: the answer must be grounded ONLY in the provided CONTEXT. "
    "All product details (part numbers, prices, descriptions, URLs) must come from the context. "
    "Reject answers that include information not present in the context. "
    "Respond with JSON only."
)

USER_TEMPLATE = """Evaluate the assistant's answer.

User question:
---
{query}
---

Grounding CONTEXT (facts):
---
{context}
---

Assistant's DRAFT answer:
---
{draft}
---

Return EXACT JSON:
{{
  "passed": true or false,
  "issues": ["short bullet points if any"],
  "improve_hint": "short hint to correct the next attempt"
}}"""


class SelfEvaluator:
    """Evaluates draft answers for factual grounding."""

    def __init__(self, llm: LLMClient):
        self._llm = llm

    async def evaluate(self, query: str, context: str, draft: str) -> dict:
        """
        Returns dict with:
          - passed: bool
          - issues: list[str]
          - improve_hint: str

        Defaults to passed=False on parse failure (triggers retry).
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                query=query, context=context, draft=draft
            )},
        ]

        result = await self._llm.chat_json(messages)

        passed = bool(result.get("passed", False))
        issues = result.get("issues", [])
        if not isinstance(issues, list):
            issues = [str(issues)]
        improve_hint = result.get("improve_hint", "Use only the provided context facts.")

        return {
            "passed": passed,
            "issues": issues,
            "improve_hint": improve_hint,
        }
