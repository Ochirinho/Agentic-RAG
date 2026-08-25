from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    embed_model: str = "intfloat/multilingual-e5-base"
    chroma_path: str = "./chroma_db"
    collection_name: str = "knowledge_base"

    chunk_size: int = 700
    chunk_overlap: int = 100

    top_k: int = 5

    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    tavily_api_key: str = ""
    groq_api_key: str = ""

    offtopic_threshold: float = 0.30
    recursion_limit: int = 12


settings = Settings()
