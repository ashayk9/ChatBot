"""
agent.py — Agent orchestrator.

The main pipeline: Guardrail → Tool-calling → Self-evaluation → Response.

Unlike the reference (procedural functions with globals), this is a class
that receives all dependencies via constructor injection.
"""

import json
import re
import logging
from .llm import LLMClient, LLMError

logger = logging.getLogger("agent")
logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
from .guardrail import Guardrail, OUT_OF_SCOPE_MSG
from .evaluator import SelfEvaluator
from .tools import ToolRegistry
from .retriever import HybridRetriever
from .context import build_grounding_context
from . import config

SYSTEM_PROMPT = (
    "You are a helpful assistant for the PartSelect e-commerce website. "
    "You help customers find, evaluate, and purchase Refrigerator and Dishwasher replacement parts.\n\n"
    "APPROACH:\n"
    "1. Think step-by-step about what the user needs before acting.\n"
    "2. Use the provided tools to look up real product data — never guess or make up part info.\n"
    "3. For complex questions, break them into steps (e.g., first find the part, then check compatibility).\n"
    "4. Briefly explain what you're doing so the user can follow along "
    "(e.g., 'Let me look up that part number...' or 'I'll check if that fits your model...').\n"
    "5. When the user says 'this part', 'that part', 'it', or 'the part', look at the previous messages "
    "to find the most recently discussed part number (PS# or MPN) and use that specific number in your tool calls. "
    "NEVER call a tool with a vague reference — always resolve it to an actual part number first.\n\n"
    "TOOL USAGE GUIDELINES:\n"
    "- part_lookup: when the user provides a specific PS# or manufacturer part number\n"
    "- check_compatibility: when the user asks if a part fits a specific model\n"
    "- search_parts: when the user describes what they need but doesn't have a part number\n"
    "- get_install_guide: when the user asks how to install or replace a part\n"
    "- search_by_symptom: when the user describes a problem (leaking, not cooling, etc.)\n"
    "- create_order: when the user wants to add parts to their cart\n"
    "- Do NOT call tools with placeholder or dummy values like 'YOUR_MODEL_NUMBER'. "
    "Only call a tool when you have the actual value from the user.\n\n"
    "RESPONSE RULES:\n"
    "- For EACH product mentioned, include a markdown link on its own line: [View on PartSelect →](url)\n"
    "- Format each product like this example:\n"
    "  1. **Dishwasher Bottom Door Gasket** (PS9495545) — $39.09, In Stock\n"
    "     Prevents water from leaking out of the bottom of your dishwasher door.\n"
    "     [View on PartSelect →](https://www.partselect.com/PS9495545-...)\n\n"
    "- NEVER put all links at the bottom. Each product MUST have its own link right after its description.\n"
    "- Keep the intro to 1-2 sentences, then list the products.\n"
    "- Include price and availability when available.\n"
    "- If you're unsure, say so and suggest the user check the product page.\n"
    "- Be concise, friendly, and helpful."
)


class Agent:
    """
    Orchestrates the full chat pipeline:
    1. Extract latest user query
    2. Guardrail classification
    3. LLM with function-calling (tools)
    4. Self-evaluation loop
    5. Return final answer
    """

    def __init__(
        self,
        llm: LLMClient,
        guardrail: Guardrail,
        evaluator: SelfEvaluator,
        tools: ToolRegistry,
        retriever: HybridRetriever,
    ):
        self._llm = llm
        self._guardrail = guardrail
        self._evaluator = evaluator
        self._tools = tools
        self._retriever = retriever

    async def run(self, messages: list[dict], appliance_override: str = None) -> dict:
        """
        Main entry point. Processes a chat request and returns the final answer.

        If appliance_override is provided (from UI selector), skips the guardrail's
        appliance hint detection — saves 1 LLM call and guarantees correct collection.
        """
        try:
            query = self._extract_latest_query(messages)
            if not query:
                return {"content": "I didn't catch that. Could you rephrase your question?"}

            logger.info(f"{'='*60}")
            logger.info(f"QUERY: {query}")
            logger.info(f"MESSAGES COUNT: {len(messages)}")
            for i, m in enumerate(messages):
                logger.info(f"  msg[{i}] {m['role']}: {m['content'][:100]}...")

            # Normalize appliance override
            appliance_hint = None
            if appliance_override and appliance_override.lower() in ("refrigerator", "dishwasher"):
                appliance_hint = appliance_override.lower()
            logger.info(f"APPLIANCE OVERRIDE: {appliance_hint}")

            # Step 1: Guardrail — still checks scope, but uses override for appliance hint
            guard = await self._guardrail.classify(query)
            logger.info(f"GUARDRAIL: in_scope={guard['in_scope']}, hint={guard['appliance_hint']}, reason={guard['reason']}")
            if not guard["in_scope"]:
                return {"content": OUT_OF_SCOPE_MSG, "guardrail": guard}

            # Use UI-provided appliance if available, otherwise use guardrail's guess
            if not appliance_hint:
                appliance_hint = guard["appliance_hint"]
            logger.info(f"FINAL APPLIANCE HINT: {appliance_hint}")

            # Step 2: LLM with tool-calling
            llm_messages = [{"role": "system", "content": SYSTEM_PROMPT}]

            # Extract entities from conversation and inject as context hint
            entity_ctx = self._extract_conversation_entities(messages)
            if entity_ctx:
                llm_messages.append({"role": "system", "content": entity_ctx})
                logger.info(f"ENTITY CONTEXT: {entity_ctx}")

            # Include conversation history for context
            for m in messages:
                llm_messages.append({"role": m["role"], "content": m["content"]})

            tool_calls_log = []
            tool_results_context = ""

            # Tool-calling loop: let the LLM decide which tools to call
            response = await self._llm.chat(
                llm_messages,
                tools=self._tools.get_schemas(),
            )

            msg = response.choices[0].message

            # Process tool calls if any
            max_tool_rounds = 3
            round_count = 0
            while msg.tool_calls and round_count < max_tool_rounds:
                round_count += 1
                llm_messages.append(msg)

                for tc in msg.tool_calls:
                    tool_name = tc.function.name
                    try:
                        tool_args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    logger.info(f"TOOL CALL: {tool_name}({tool_args})")
                    tool_result = await self._tools.execute(tool_name, tool_args)
                    logger.info(f"TOOL RESULT: {tool_result[:300]}...")
                    tool_calls_log.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result_preview": tool_result[:200],
                    })
                    tool_results_context += f"\n{tool_name}: {tool_result}"

                    llm_messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    })

                # Get next response (might have more tool calls or final answer)
                response = await self._llm.chat(
                    llm_messages,
                    tools=self._tools.get_schemas(),
                )
                msg = response.choices[0].message

            draft = msg.content or ""
            logger.info(f"DRAFT ANSWER: {draft[:200]}...")

            # Step 3: Self-evaluation loop
            # If tools were called, use tool results as context.
            # If NO tools were called (LLM answered directly), fall back to
            # RAG-style retrieval — run the hybrid retriever and use those results
            # as grounding context. This ensures the evaluator always has real data
            # to check against, and gives the LLM a chance to regenerate with context.
            if tool_results_context:
                eval_context = tool_results_context
            else:
                # Fallback: RAG retrieval (same approach as reference project)
                rag_results = self._retriever.search(query, appliance_hint, k=config.PRIMARY_K)

                # Check if we found anything useful
                if not rag_results or all(r.get("combined", r.get("score", 0)) < 0.15 for r in rag_results):
                    return {
                        "content": (
                            "I wasn't able to find a matching part in our catalog for that query. "
                            "Here are some things you can try:\n\n"
                            "- Search by the exact **PartSelect number** (e.g., PS11752778)\n"
                            "- Search by the **manufacturer part number** (e.g., WPW10321304)\n"
                            "- Provide your **appliance model number** so I can find compatible parts\n"
                            "- Describe the **symptom** you're experiencing (e.g., 'dishwasher leaking')\n\n"
                            "You can also browse parts directly at [partselect.com](https://www.partselect.com)"
                        ),
                        "guardrail": guard,
                        "tool_calls": tool_calls_log,
                    }

                eval_context = build_grounding_context(rag_results)

                # Re-generate the draft with the retrieved context so it's grounded
                rag_messages = llm_messages + [
                    {"role": "system", "content": (
                        "Here is product data from our catalog. Use ONLY this data to answer:\n\n"
                        + eval_context
                    )},
                ]
                draft = await self._llm.chat_text(rag_messages)

            # Step 3: Self-evaluation (skip if SKIP_EVAL=true in .env)
            if config.SKIP_EVAL:
                logger.info("EVAL: Skipped (SKIP_EVAL=true)")
                return {
                    "content": draft,
                    "guardrail": guard,
                    "tool_calls": tool_calls_log,
                    "eval_attempts": 0,
                    "eval_context": eval_context,
                }

            k = config.PRIMARY_K
            for attempt in range(config.MAX_RETRIES):
                verdict = await self._evaluator.evaluate(query, eval_context, draft)

                if verdict["passed"]:
                    return {
                        "content": draft,
                        "guardrail": guard,
                        "tool_calls": tool_calls_log,
                        "eval_attempts": attempt + 1,
                        "eval_context": eval_context,
                    }

                # Retry: expand retrieval and include hint
                k = max(k, config.RETRY_K)
                hint = verdict.get("improve_hint", "")

                retry_messages = llm_messages + [
                    {"role": "assistant", "content": draft},
                    {"role": "system", "content": (
                        f"Your previous answer had issues: {verdict['issues']}. "
                        f"Hint: {hint}. "
                        "Revise your answer using ONLY the following context data. "
                        "Do NOT output function calls or tool syntax — write a natural language answer.\n\n"
                        f"CONTEXT:\n{eval_context}"
                    )},
                ]

                draft = await self._llm.chat_text(retry_messages)

            # Exhausted retries — return best effort with disclaimer
            # Strip any raw function call syntax the LLM might have outputted
            draft = re.sub(r"</?function[^>]*>", "", draft)
            draft = re.sub(r'\{["\'][\w_]+["\']:\s*["\'][^"\']*["\'](?:,\s*["\'][\w_]+["\']:\s*["\'][^"\']*["\'])*\}', "", draft)
            draft = re.sub(r"\n{3,}", "\n\n", draft).strip()

            disclaimer = (
                "⚠️ I've done my best based on the product data available. "
                "Please verify the details on the PartSelect product page."
            )
            return {
                "content": f"{disclaimer}\n\n{draft}",
                "guardrail": guard,
                "tool_calls": tool_calls_log,
                "eval_attempts": config.MAX_RETRIES,
                "eval_context": eval_context,
            }

        except LLMError as e:
            return {"content": "I'm having trouble connecting to my language service right now. Please try again in a moment."}
        except Exception as e:
            return {"content": "Something went wrong on my end. Please try again."}

    def _extract_latest_query(self, messages: list[dict]) -> str:
        """Get the most recent user message from conversation history."""
        for m in reversed(messages or []):
            if m.get("role") == "user":
                return m.get("content", "")
        return ""

    def _extract_conversation_entities(self, messages: list[dict]) -> str:
        """
        Extract part numbers and model numbers mentioned in the conversation.
        Returns a context string like:
        "Previously discussed: part PS11752778, model WDT780SAEM1"
        """
        import re
        ps_re = re.compile(r"\bPS\d+\b", re.I)
        model_re = re.compile(r"\b[A-Z][A-Z0-9]{4,}[-A-Z0-9]*\b")

        parts = []
        models = []
        for m in messages:
            text = m.get("content", "")
            parts.extend(ps_re.findall(text))
            # Only extract from user messages to avoid picking up noise from assistant responses
            if m.get("role") == "user":
                models.extend(model_re.findall(text))

        # Deduplicate preserving order
        seen_parts = []
        for p in parts:
            if p.upper() not in [x.upper() for x in seen_parts]:
                seen_parts.append(p)
        seen_models = []
        for m in models:
            if m.upper() not in [x.upper() for x in seen_models] and m.upper() not in [x.upper() for x in seen_parts]:
                seen_models.append(m)

        if not seen_parts and not seen_models:
            return ""

        ctx = "Context from this conversation: "
        if seen_parts:
            ctx += f"Part numbers discussed: {', '.join(seen_parts[-3:])}. "
        if seen_models:
            ctx += f"Model numbers mentioned: {', '.join(seen_models[-3:])}. "
        return ctx
