import os
import threading
import langchain_mistralai.chat_models as mistral_chat_models
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI

_ssl_lock = threading.Lock()
_loaded_ca_paths: set[str] = set()


def _configure_mistral_ssl() -> None:
    """Load any configured CA bundle into langchain_mistralai's SSL context."""
    ca_bundle = os.getenv("SSL_CERT_FILE") or os.getenv("REQUESTS_CA_BUNDLE")
    if not ca_bundle or not os.path.exists(ca_bundle):
        return
    with _ssl_lock:
        if ca_bundle not in _loaded_ca_paths:
            mistral_chat_models.global_ssl_context.load_verify_locations(cafile=ca_bundle)
            _loaded_ca_paths.add(ca_bundle)


def get_llm(temperature: float = 0.3):
    """Create the configured chat model (prefers Gemini when GEMINI_API_KEY is set)."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=gemini_key,
            max_retries=4,
        )

    mistral_key = os.getenv("MISTRAL_API_KEY")
    if mistral_key:
        _configure_mistral_ssl()
        return ChatMistralAI(
            model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
            mistral_api_key=mistral_key,
            temperature=temperature,
        )

    raise RuntimeError("No LLM API key found. Set GEMINI_API_KEY or MISTRAL_API_KEY in .env")
