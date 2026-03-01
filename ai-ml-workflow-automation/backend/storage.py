"""
Storage module for persistent artifact management
Supports local filesystem, S3, and Azure Blob Storage
"""
import os
import json
import pickle
import shutil
from pathlib import Path
from datetime import datetime
from typing import Any, Optional, Union, BinaryIO
from abc import ABC, abstractmethod
import hashlib
import logging

from config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


class StorageBackend(ABC):
    """Abstract base class for storage backends"""
    
    @abstractmethod
    def save(self, key: str, data: Any, content_type: str = "pickle") -> str:
        """Save data and return the storage path/URL"""
        pass
    
    @abstractmethod
    def load(self, key: str, content_type: str = "pickle") -> Any:
        """Load data from storage"""
        pass
    
    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if key exists"""
        pass
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete data"""
        pass
    
    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        """List all keys with optional prefix"""
        pass
    
    @abstractmethod
    def get_url(self, key: str) -> str:
        """Get accessible URL for the stored object"""
        pass


class LocalStorage(StorageBackend):
    """Local filesystem storage backend"""
    
    def __init__(self, base_path: str = None):
        self.base_path = Path(base_path or settings.ARTIFACTS_DIR)
        self.base_path.mkdir(parents=True, exist_ok=True)
    
    def _get_path(self, key: str) -> Path:
        return self.base_path / key
    
    def save(self, key: str, data: Any, content_type: str = "pickle") -> str:
        path = self._get_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if content_type == "pickle":
            with open(path, "wb") as f:
                pickle.dump(data, f)
        elif content_type == "json":
            with open(path, "w") as f:
                json.dump(data, f, indent=2, default=str)
        elif content_type == "binary":
            with open(path, "wb") as f:
                if hasattr(data, 'read'):
                    shutil.copyfileobj(data, f)
                else:
                    f.write(data)
        elif content_type == "text":
            with open(path, "w") as f:
                f.write(data)
        else:
            raise ValueError(f"Unknown content type: {content_type}")
        
        logger.info(f"Saved artifact: {key}")
        return str(path.absolute())
    
    def load(self, key: str, content_type: str = "pickle") -> Any:
        path = self._get_path(key)
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {key}")
        
        if content_type == "pickle":
            with open(path, "rb") as f:
                return pickle.load(f)
        elif content_type == "json":
            with open(path, "r") as f:
                return json.load(f)
        elif content_type == "binary":
            with open(path, "rb") as f:
                return f.read()
        elif content_type == "text":
            with open(path, "r") as f:
                return f.read()
        else:
            raise ValueError(f"Unknown content type: {content_type}")
    
    def exists(self, key: str) -> bool:
        return self._get_path(key).exists()
    
    def delete(self, key: str) -> bool:
        path = self._get_path(key)
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            logger.info(f"Deleted artifact: {key}")
            return True
        return False
    
    def list_keys(self, prefix: str = "") -> list[str]:
        search_path = self.base_path / prefix if prefix else self.base_path
        if not search_path.exists():
            return []
        
        keys = []
        for item in search_path.rglob("*"):
            if item.is_file():
                keys.append(str(item.relative_to(self.base_path)))
        return keys
    
    def get_url(self, key: str) -> str:
        path = self._get_path(key)
        return f"file://{path.absolute()}"
    
    def copy_directory(self, src_key: str, dst_key: str) -> str:
        """Copy a directory"""
        src = self._get_path(src_key)
        dst = self._get_path(dst_key)
        if src.exists() and src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            return str(dst.absolute())
        raise FileNotFoundError(f"Source directory not found: {src_key}")


class S3Storage(StorageBackend):
    """AWS S3 storage backend"""
    
    def __init__(self):
        try:
            import boto3
            self.s3 = boto3.client(
                's3',
                region_name=settings.S3_REGION,
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY
            )
            self.bucket = settings.S3_BUCKET
        except ImportError:
            raise ImportError("boto3 is required for S3 storage. Install with: pip install boto3")
    
    def save(self, key: str, data: Any, content_type: str = "pickle") -> str:
        import io
        
        if content_type == "pickle":
            buffer = io.BytesIO()
            pickle.dump(data, buffer)
            buffer.seek(0)
            self.s3.upload_fileobj(buffer, self.bucket, key)
        elif content_type == "json":
            json_str = json.dumps(data, indent=2, default=str)
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=json_str.encode())
        elif content_type == "binary":
            if hasattr(data, 'read'):
                self.s3.upload_fileobj(data, self.bucket, key)
            else:
                self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)
        elif content_type == "text":
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=data.encode())
        
        logger.info(f"Saved to S3: {key}")
        return f"s3://{self.bucket}/{key}"
    
    def load(self, key: str, content_type: str = "pickle") -> Any:
        import io
        
        response = self.s3.get_object(Bucket=self.bucket, Key=key)
        body = response['Body'].read()
        
        if content_type == "pickle":
            return pickle.loads(body)
        elif content_type == "json":
            return json.loads(body.decode())
        elif content_type == "binary":
            return body
        elif content_type == "text":
            return body.decode()
    
    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except:
            return False
    
    def delete(self, key: str) -> bool:
        try:
            self.s3.delete_object(Bucket=self.bucket, Key=key)
            logger.info(f"Deleted from S3: {key}")
            return True
        except:
            return False
    
    def list_keys(self, prefix: str = "") -> list[str]:
        response = self.s3.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        return [obj['Key'] for obj in response.get('Contents', [])]
    
    def get_url(self, key: str, expiration: int = 3600) -> str:
        return self.s3.generate_presigned_url(
            'get_object',
            Params={'Bucket': self.bucket, 'Key': key},
            ExpiresIn=expiration
        )


def get_storage() -> StorageBackend:
    """Get the configured storage backend"""
    if settings.STORAGE_TYPE == "s3":
        return S3Storage()
    else:
        return LocalStorage()


class ArtifactManager:
    """High-level artifact management with versioning"""
    
    def __init__(self, storage: StorageBackend = None):
        self.storage = storage or get_storage()
    
    def _generate_version(self) -> str:
        """Generate a version string based on timestamp"""
        return datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    
    def _compute_hash(self, data: bytes) -> str:
        """Compute SHA256 hash of data"""
        return hashlib.sha256(data).hexdigest()[:12]
    
    def save_dataset(self, session_id: str, df, stage: str = "raw") -> dict:
        """Save a dataset with metadata"""
        import pandas as pd
        
        key = f"datasets/{session_id}/{stage}.pkl"
        path = self.storage.save(key, df, "pickle")
        
        # Save metadata
        metadata = {
            "session_id": session_id,
            "stage": stage,
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "saved_at": datetime.utcnow().isoformat(),
            "path": path
        }
        meta_key = f"datasets/{session_id}/{stage}_meta.json"
        self.storage.save(meta_key, metadata, "json")
        
        return metadata
    
    def load_dataset(self, session_id: str, stage: str = "raw"):
        """Load a dataset"""
        key = f"datasets/{session_id}/{stage}.pkl"
        return self.storage.load(key, "pickle")
    
    def save_model(self, session_id: str, model, version: str = None, metadata: dict = None) -> dict:
        """Save a trained model with versioning"""
        version = version or self._generate_version()
        
        # Save model
        model_key = f"models/{session_id}/v_{version}/model.pkl"
        model_path = self.storage.save(model_key, model, "pickle")
        
        # Save metadata
        meta = {
            "session_id": session_id,
            "version": version,
            "model_type": type(model).__name__,
            "saved_at": datetime.utcnow().isoformat(),
            "path": model_path,
            **(metadata or {})
        }
        meta_key = f"models/{session_id}/v_{version}/metadata.json"
        self.storage.save(meta_key, meta, "json")
        
        # Update latest pointer
        latest_key = f"models/{session_id}/latest.json"
        self.storage.save(latest_key, {"version": version}, "json")
        
        return meta
    
    def load_model(self, session_id: str, version: str = "latest"):
        """Load a model by version"""
        if version == "latest":
            latest = self.storage.load(f"models/{session_id}/latest.json", "json")
            version = latest["version"]
        
        model_key = f"models/{session_id}/v_{version}/model.pkl"
        return self.storage.load(model_key, "pickle")
    
    def list_model_versions(self, session_id: str) -> list[dict]:
        """List all versions of a model"""
        prefix = f"models/{session_id}/"
        keys = self.storage.list_keys(prefix)
        
        versions = []
        for key in keys:
            if "metadata.json" in key:
                meta = self.storage.load(key, "json")
                versions.append(meta)
        
        return sorted(versions, key=lambda x: x.get("saved_at", ""), reverse=True)
    
    def save_shap_artifacts(self, session_id: str, shap_values, feature_names: list, 
                           explanation_type: str = "global") -> dict:
        """Save SHAP explanation artifacts"""
        version = self._generate_version()
        
        artifacts = {
            "shap_values": shap_values,
            "feature_names": feature_names,
            "type": explanation_type
        }
        
        key = f"shap/{session_id}/{explanation_type}_{version}.pkl"
        path = self.storage.save(key, artifacts, "pickle")
        
        return {
            "session_id": session_id,
            "version": version,
            "type": explanation_type,
            "path": path
        }
    
    def save_profile(self, session_id: str, profile_data: dict) -> dict:
        """Save data profiling results"""
        key = f"profiles/{session_id}/profile.json"
        path = self.storage.save(key, profile_data, "json")
        
        return {
            "session_id": session_id,
            "path": path,
            "saved_at": datetime.utcnow().isoformat()
        }
    
    def save_deployment(self, session_id: str, deployment_files: dict) -> dict:
        """Save deployment artifacts"""
        version = self._generate_version()
        base_key = f"deployments/{session_id}/v_{version}"
        
        paths = {}
        for filename, content in deployment_files.items():
            key = f"{base_key}/{filename}"
            if isinstance(content, bytes):
                path = self.storage.save(key, content, "binary")
            else:
                path = self.storage.save(key, content, "text")
            paths[filename] = path
        
        return {
            "session_id": session_id,
            "version": version,
            "files": paths,
            "saved_at": datetime.utcnow().isoformat()
        }
    
    def get_session_artifacts(self, session_id: str) -> dict:
        """Get all artifacts for a session"""
        return {
            "datasets": self.storage.list_keys(f"datasets/{session_id}/"),
            "models": self.storage.list_keys(f"models/{session_id}/"),
            "shap": self.storage.list_keys(f"shap/{session_id}/"),
            "profiles": self.storage.list_keys(f"profiles/{session_id}/"),
            "deployments": self.storage.list_keys(f"deployments/{session_id}/")
        }
    
    def cleanup_session(self, session_id: str) -> bool:
        """Delete all artifacts for a session"""
        prefixes = ["datasets", "models", "shap", "profiles", "deployments"]
        for prefix in prefixes:
            keys = self.storage.list_keys(f"{prefix}/{session_id}/")
            for key in keys:
                self.storage.delete(key)
        return True


# Global artifact manager instance
artifact_manager = ArtifactManager()
