from src.config import settings


def get_llm():
    p = settings.llm_provider

    if p == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=settings.llm_model, temperature=0,
                        api_key=settings.groq_api_key)

    if p == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.llm_model, temperature=0)

    if p == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=settings.llm_model, temperature=0,
                          api_key=settings.openai_api_key)

    raise ValueError(f"Unknown provider: {p}")
