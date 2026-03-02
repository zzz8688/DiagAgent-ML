from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    DASHSCOPE_API_KEY: str = ""
    DASHSCOPE_MODEL: str = "qwen-turbo"
    DASHSCOPE_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    EMBEDDING_MODEL: str = "text-embedding-v3"
    
    CONFIDENCE_THRESHOLD: float = 0.7
    MAX_VERIFICATION_ITERATIONS: int = 3
    
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    KNOWLEDGE_BASE_PATH: str = "./data/knowledge_base"
    
    LOG_DIR: str = "./data/logs"
    METRICS_DIR: str = "./data/metrics"
    
    TEMPERATURE: float = 0.3
    MAX_TOKENS: int = 2000
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "allow"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.DASHSCOPE_API_KEY:
            api_key = os.getenv("API_Key") or ""
            object.__setattr__(self, 'DASHSCOPE_API_KEY', api_key)


settings = Settings()

os.makedirs(settings.FAISS_INDEX_PATH, exist_ok=True)
os.makedirs(settings.KNOWLEDGE_BASE_PATH, exist_ok=True)
os.makedirs(settings.LOG_DIR, exist_ok=True)
os.makedirs(settings.METRICS_DIR, exist_ok=True)
