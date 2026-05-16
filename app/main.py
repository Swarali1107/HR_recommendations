"""
SHL Assessment Recommender - FastAPI Service
Conversational agent that recommends SHL Individual Test Solutions.
"""

import json
import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

from .retriever import CatalogRetriever
from .agent import SHLAgent
from groq import Groq  # instead of import anthropic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CATALOG_PATH = Path(__file__).parent.parent / "data" / "catalog.json"

retriever: Optional[CatalogRetriever] = None
agent: Optional[SHLAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, agent
    logger.info("Loading SHL catalog...")
    with open(CATALOG_PATH) as f:
        catalog = json.load(f)
    retriever = CatalogRetriever(catalog)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    agent = SHLAgent(client=client, retriever=retriever)
    logger.info(f"Loaded {len(catalog)} assessments. Service ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for SHL Individual Test Solutions",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        if v not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        return v


class ChatRequest(BaseModel):
    messages: list[Message]

    @field_validator("messages")
    @classmethod
    def messages_not_empty(cls, v: list) -> list:
        if not v:
            raise ValueError("messages list cannot be empty")
        if v[-1].role != "user":
            raise ValueError("Last message must be from user")
        return v


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if agent is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    if len(messages) > 8:
        return ChatResponse(
            reply="This conversation has reached the maximum length. Please start a new session.",
            recommendations=[],
            end_of_conversation=True,
        )

    try:
        result = await agent.respond(messages)
        return ChatResponse(
            reply=result["reply"],
            recommendations=[Recommendation(**r) for r in result["recommendations"]],
            end_of_conversation=result["end_of_conversation"],
        )
    except Exception as exc:
        logger.exception("Agent error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal agent error") from exc
