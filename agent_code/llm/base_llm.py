from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from logger.logger import logger

load_dotenv()

# --- LLM Configuration ---
# Supports: Ollama (local), OpenRouter, or direct OpenAI
# Priority: LLM_BASE_URL (Ollama/local) → OPENROUTER_API_KEY → OPENAI_API_KEY

llm_base_url = os.getenv("LLM_BASE_URL")
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")

if llm_base_url:
    # --- Ollama / Local LLM ---
    model_name = os.getenv("LLM_MODEL", "llama3")
    # Ollama exposes OpenAI-compatible API at /v1
    base_url = f"{llm_base_url.rstrip('/')}/v1"

    logger.info(
        "Initializing LLM via Ollama: model=%s, base_url=%s",
        model_name, base_url,
    )

    base_llm = ChatOpenAI(
        model=model_name,
        api_key="ollama",  # Ollama doesn't need a real key but langchain requires one
        base_url=base_url,
        temperature=0,
    )

elif openrouter_api_key:
    # --- OpenRouter ---
    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

    logger.info(
        "Initializing LLM via OpenRouter: model=%s",
        model_name,
    )

    base_llm = ChatOpenAI(
        model=model_name,
        api_key=openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        default_headers={
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost:3000"),
            "X-Title": os.getenv("OPENROUTER_SITE_NAME", "Intelligent Business Agent"),
        }
    )

elif openai_api_key:
    # --- Direct OpenAI ---
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    logger.info(
        "Initializing LLM via OpenAI: model=%s",
        model_name,
    )

    base_llm = ChatOpenAI(
        model=model_name,
        api_key=openai_api_key,
        temperature=0,
    )

else:
    raise ValueError(
        "No LLM provider configured! Set one of:\n"
        "  - LLM_BASE_URL (for Ollama/local)\n"
        "  - OPENROUTER_API_KEY (for OpenRouter)\n"
        "  - OPENAI_API_KEY (for direct OpenAI)"
    )

logger.info("Base LLM initialized successfully.")