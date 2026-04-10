from langchain_ollama import ChatOllama
from app.config import OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL

def get_llm(temperature: float = 0.3) -> ChatOllama:
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_CHAT_MODEL,
        temperature=temperature,
    )
