from pydantic_settings import BaseSettings
from .constants import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_COLLECTION_NAME,
)


class Settings(BaseSettings):
    GEMINI_API_KEY: str
    DATA_DIR: str = "./data"
    CHROMA_DIR: str = "./chroma_db"
    EMBEDDING_MODEL: str = DEFAULT_EMBEDDING_MODEL
    GEMINI_MODEL: str = DEFAULT_GEMINI_MODEL
    COLLECTION_NAME: str = DEFAULT_COLLECTION_NAME

    class Config:
        env_file = ".env"


settings = Settings()
