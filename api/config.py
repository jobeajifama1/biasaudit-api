"""
Configuration settings for BiasAudit API
"""

from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # Storage
    UPLOAD_DIR: str = "./uploads"
    REPORTS_DIR: str = "./reports"
    MAX_FILE_SIZE_MB: int = 50

    # Audit defaults
    DEFAULT_CONFIDENCE_THRESHOLD: float = 0.05  # p-value threshold
    DEFAULT_FAIRNESS_THRESHOLD: float = 0.8     # 80% rule / disparate impact threshold

    # Optional: AI explanation service
    OPENAI_API_KEY: Optional[str] = None
    USE_AI_EXPLANATIONS: bool = False

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

# Ensure directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.REPORTS_DIR, exist_ok=True)
