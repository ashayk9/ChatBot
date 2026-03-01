"""
main.py — FastAPI application entry point.

Wires up all components and exposes the /chat endpoint.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .models import ChatRequest, ChatResponse
from .llm import LLMClient
from .guardrail import Guardrail
from .evaluator import SelfEvaluator
from .retriever import HybridRetriever
from .tools import ToolRegistry
from .agent import Agent


# Global agent instance (initialized on startup)
_agent: Agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all components on startup."""
    global _agent

    llm = LLMClient()
    retriever = HybridRetriever()
    guardrail = Guardrail(llm)
    evaluator = SelfEvaluator(llm)
    tools = ToolRegistry(retriever)

    _agent = Agent(
        llm=llm,
        guardrail=guardrail,
        evaluator=evaluator,
        tools=tools,
        retriever=retriever,
    )
    print("[startup] Agent initialized")
    yield
    print("[shutdown] Cleaning up")


app = FastAPI(title="PartSelect Chat Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """Main chat endpoint. Sends messages through the agent pipeline."""
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    # Pass the UI-selected appliance to skip guardrail appliance detection
    result = await _agent.run(messages, appliance_override=req.appliance)

    # For testing: return full debug info alongside the answer
    return {
        "content": result.get("content", ""),
        "debug": {
            "guardrail": result.get("guardrail"),
            "tool_calls": result.get("tool_calls"),
            "eval_attempts": result.get("eval_attempts"),
            "eval_context_preview": result.get("eval_context", "")[:500] if result.get("eval_context") else None,
        }
    }
