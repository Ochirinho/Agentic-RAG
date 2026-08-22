from src.config import settings

def get_llm():
    """Мозг агента. Должен уметь tool-calling. Это НЕ дообученная LoRA-модель."""
    p = settings.llm_provider
    if p == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=settings.llm_model, temperature=0,
                          api_key=settings.openai_api_key)
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=settings.llm_model, temperature=0,
                             api_key=settings.anthropic_api_key)
    if p == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.llm_model, temperature=0)  # напр. "qwen2.5:7b"
    raise ValueError(f"Unknown provider: {p}")