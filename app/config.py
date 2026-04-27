from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    llm_model: str = Field(default="claude-3-5-haiku-20241022", env="LLM_MODEL")
    max_file_size_mb: int = Field(default=50, env="MAX_FILE_SIZE_MB")
    storage_path: str = Field(default="./storage", env="STORAGE_PATH")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
