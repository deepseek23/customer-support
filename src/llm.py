import logging
import os

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.memory import MemorySaver

from src.config import CHAT_MODEL, CHAT_PROVIDER
from src.tools import make_order_lookup_tool
from src.prompts import SYSTEM_PROMPT
from src.retriever import build_hybrid_retriever
from src.security import wrap_tools

logger = logging.getLogger(__name__)

_memory = MemorySaver()
_agent = None
_hybrid_retriever = None


def _create_chat_model():
    """Create the configured chat model with provider-specific authentication."""
    if CHAT_PROVIDER == "openrouter":
        if not os.getenv("OPENROUTER_API_KEY"):
            raise RuntimeError(
                "OPENROUTER_API_KEY is required when CHAT_PROVIDER=openrouter."
            )

        # ChatOpenRouter expects the OpenRouter slug (provider/model), not the
        # LangChain shorthand prefix (openrouter:provider/model).
        model_name = CHAT_MODEL.removeprefix("openrouter:")
        if model_name.startswith("google_genai:"):
            raise ValueError("CHAT_MODEL is a Gemini API model; use CHAT_PROVIDER=google_genai or an OpenRouter model slug.")
        return ChatOpenRouter(
            model=model_name,
            temperature=0,
            max_retries=2,
        )

    if CHAT_PROVIDER in ("google_genai", "gemini"):
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY is required for Gemini chat.")
        model_name = CHAT_MODEL.removeprefix("google_genai:")
        if "/" in model_name or model_name.startswith("openrouter:"):
            raise ValueError("CHAT_MODEL must be a Gemini model name when CHAT_PROVIDER=google_genai.")
        return ChatGoogleGenerativeAI(model=model_name, temperature=0, max_retries=2)

    raise ValueError("CHAT_PROVIDER must be openrouter or google_genai (gemini).")


def get_retriever():
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = build_hybrid_retriever()
        logger.info("Hybrid retriever ready")
    return _hybrid_retriever


def get_agent():
    global _agent
    if _agent is None:
        logger.info(
            "AGENT INIT START | provider=%s | model=%s",
            CHAT_PROVIDER,
            CHAT_MODEL,
        )

        get_retriever()
        logger.info("AGENT INIT | hybrid retriever ready")

        order_tool = make_order_lookup_tool()
        tools = wrap_tools(order_tool)
        logger.info("AGENT INIT | tools ready | count=%d", len(tools))

        llm = _create_chat_model()
        logger.info("AGENT INIT | chat model loaded")

        _agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=_memory,
        )
        logger.info("AGENT INIT COMPLETE")
    return _agent


def get_memory():
    return _memory
