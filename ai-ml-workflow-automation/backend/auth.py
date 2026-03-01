"""
Authentication and authorization module
Supports both API Key and JWT authentication
"""
from datetime import datetime, timedelta
from typing import Optional
from fastapi import HTTPException, Security, Depends, Request
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel
import secrets

from config import get_settings

settings = get_settings()

# Password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Security schemes
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
bearer_scheme = HTTPBearer(auto_error=False)


class TokenData(BaseModel):
    """JWT token payload"""
    sub: str  # subject (user id or service name)
    exp: datetime
    iat: datetime
    scopes: list[str] = []


class Token(BaseModel):
    """Token response"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class APIKeyCreate(BaseModel):
    """API Key creation request"""
    name: str
    scopes: list[str] = ["read", "write"]


# In-memory storage for API keys (use database in production)
api_keys_store: dict[str, dict] = {
    # Default API key for n8n
    settings.API_KEY: {
        "name": "n8n-workflow",
        "scopes": ["read", "write", "train", "deploy"],
        "created_at": datetime.utcnow().isoformat(),
        "active": True
    }
}


def create_access_token(subject: str, scopes: list[str] = None, expires_delta: timedelta = None) -> str:
    """Create a JWT access token"""
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(hours=settings.JWT_EXPIRATION_HOURS)
    
    to_encode = {
        "sub": subject,
        "exp": expire,
        "iat": datetime.utcnow(),
        "scopes": scopes or []
    }
    
    encoded_jwt = jwt.encode(to_encode, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)
    return encoded_jwt


def verify_token(token: str) -> TokenData:
    """Verify and decode a JWT token"""
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        return TokenData(**payload)
    except JWTError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")


def generate_api_key() -> str:
    """Generate a secure API key"""
    return secrets.token_urlsafe(32)


def verify_api_key(api_key: str) -> dict:
    """Verify an API key and return its metadata"""
    if api_key not in api_keys_store:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    key_data = api_keys_store[api_key]
    if not key_data.get("active", False):
        raise HTTPException(status_code=401, detail="API key is disabled")
    
    return key_data


async def get_api_key(api_key: str = Security(api_key_header)) -> Optional[dict]:
    """Dependency to extract and verify API key from header"""
    if api_key:
        return verify_api_key(api_key)
    return None


async def get_token(credentials: HTTPAuthorizationCredentials = Security(bearer_scheme)) -> Optional[TokenData]:
    """Dependency to extract and verify JWT token from header"""
    if credentials:
        return verify_token(credentials.credentials)
    return None


async def require_auth(
    request: Request,
    api_key: Optional[dict] = Depends(get_api_key),
    token: Optional[TokenData] = Depends(get_token)
):
    """
    Require either API key or JWT token authentication.
    Returns the authenticated identity.
    """
    if api_key:
        return {"type": "api_key", "data": api_key}
    
    if token:
        return {"type": "jwt", "data": token}
    
    raise HTTPException(
        status_code=401,
        detail="Authentication required. Provide X-API-Key header or Bearer token.",
        headers={"WWW-Authenticate": "Bearer"}
    )


async def require_scope(required_scope: str):
    """Factory function to create scope-checking dependency"""
    async def check_scope(auth = Depends(require_auth)):
        if auth["type"] == "api_key":
            scopes = auth["data"].get("scopes", [])
        else:
            scopes = auth["data"].scopes
        
        if required_scope not in scopes and "admin" not in scopes:
            raise HTTPException(
                status_code=403,
                detail=f"Insufficient permissions. Required scope: {required_scope}"
            )
        return auth
    
    return check_scope


# Pre-built scope dependencies
require_read = require_scope("read")
require_write = require_scope("write")
require_train = require_scope("train")
require_deploy = require_scope("deploy")
require_admin = require_scope("admin")
