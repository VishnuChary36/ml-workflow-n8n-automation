"""
Configuration management with environment variables and secrets
"""
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # App settings
    APP_NAME: str = "AI/ML Workflow Automation API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # API Security
    API_KEY: str = "your-secure-api-key-change-in-production"
    JWT_SECRET_KEY: str = "your-jwt-secret-key-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_HOURS: int = 24
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # Storage settings
    STORAGE_TYPE: str = "local"  # "local", "s3", "azure"
    ARTIFACTS_DIR: str = "artifacts"
    LOCAL_STORAGE_PATH: str = "./artifacts"
    
    # S3 settings (if using S3)
    S3_BUCKET: Optional[str] = None
    S3_BUCKET_NAME: Optional[str] = None
    S3_REGION: Optional[str] = None
    S3_ACCESS_KEY: Optional[str] = None
    S3_SECRET_KEY: Optional[str] = None
    S3_ENDPOINT_URL: Optional[str] = None
    AWS_ACCESS_KEY_ID: Optional[str] = None
    AWS_SECRET_ACCESS_KEY: Optional[str] = None
    
    # Azure Blob settings (if using Azure)
    AZURE_STORAGE_CONNECTION_STRING: Optional[str] = None
    AZURE_CONTAINER_NAME: Optional[str] = None
    
    # Redis settings (for Celery)
    REDIS_URL: str = "redis://localhost:6379/0"
    
    # Celery settings
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    CELERY_TASK_SERIALIZER: str = "json"
    CELERY_RESULT_SERIALIZER: str = "json"
    
    # Docker Hub credentials (for deployment)
    DOCKER_REGISTRY: Optional[str] = None
    DOCKER_REGISTRY_URL: Optional[str] = None
    DOCKER_USERNAME: Optional[str] = None
    DOCKER_REGISTRY_USERNAME: Optional[str] = None
    DOCKER_PASSWORD: Optional[str] = None
    DOCKER_REGISTRY_PASSWORD: Optional[str] = None
    
    # HuggingFace token
    HF_TOKEN: Optional[str] = None
    
    # MLflow
    MLFLOW_TRACKING_URI: Optional[str] = None
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_DIR: str = "logs"
    
    # Session settings
    SESSION_EXPIRY_HOURS: int = 24
    
    # CORS
    CORS_ORIGINS: str = "http://localhost:3000,http://localhost:8080"
    
    # File upload limits
    MAX_UPLOAD_SIZE_MB: int = 100
    ALLOWED_EXTENSIONS: list = [".csv", ".xlsx", ".json", ".parquet"]
    
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore"  # Ignore extra fields in .env
    }


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


def init_directories():
    """Initialize required directories"""
    settings = get_settings()
    
    # Create artifacts directory
    Path(settings.ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    subdirs = ["datasets", "models", "profiles", "shap", "deployments", "logs"]
    for subdir in subdirs:
        Path(settings.ARTIFACTS_DIR) / subdir
        (Path(settings.ARTIFACTS_DIR) / subdir).mkdir(parents=True, exist_ok=True)
    
    # Create logs directory
    Path(settings.LOG_DIR).mkdir(parents=True, exist_ok=True)
    
    return True
