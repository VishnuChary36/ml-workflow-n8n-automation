"""
Celery tasks for background ML job processing
Handles long-running training, evaluation, and deployment tasks
"""
import os
import uuid
import logging
import traceback
from datetime import datetime
from typing import Dict, Any, Optional
from celery import Celery
from celery.result import AsyncResult
import pickle
import json
import numpy as np
import pandas as pd

from config import get_settings

settings = get_settings()

# Initialize Celery
celery_app = Celery(
    "ml_tasks",
    broker=settings.REDIS_URL,
    backend=settings.CELERY_RESULT_BACKEND
)

# Celery configuration
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,  # 1 hour max
    task_soft_time_limit=3000,  # 50 minute soft limit
    worker_prefetch_multiplier=1,  # Fair distribution
    result_expires=86400,  # Results expire after 24 hours
)

logger = logging.getLogger(__name__)


class JobStatus:
    """Job status constants"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobResult:
    """Standard job result structure"""
    
    @staticmethod
    def success(data: Dict[str, Any], message: str = "Job completed successfully") -> Dict:
        return {
            "status": JobStatus.COMPLETED,
            "message": message,
            "data": data,
            "completed_at": datetime.utcnow().isoformat()
        }
    
    @staticmethod
    def failure(error: str, details: Optional[Dict] = None) -> Dict:
        return {
            "status": JobStatus.FAILED,
            "error": error,
            "details": details or {},
            "completed_at": datetime.utcnow().isoformat()
        }
    
    @staticmethod
    def progress(current: int, total: int, message: str = "") -> Dict:
        return {
            "status": JobStatus.RUNNING,
            "progress": {
                "current": current,
                "total": total,
                "percentage": round(current / total * 100, 2) if total > 0 else 0
            },
            "message": message
        }


def get_session_path(session_id: str) -> str:
    """Get the session data path"""
    base_path = os.path.join(os.path.dirname(__file__), "session_data")
    os.makedirs(base_path, exist_ok=True)
    return base_path


def load_session_data(session_id: str) -> Dict:
    """Load session metadata from disk"""
    session_path = get_session_path(session_id)
    session_file = os.path.join(session_path, f"{session_id}_session.json")
    
    if os.path.exists(session_file):
        with open(session_file, "r") as f:
            return json.load(f)
    return {"session_id": session_id}


def save_session_data(session_id: str, data: Dict):
    """Save session metadata to disk"""
    session_path = get_session_path(session_id)
    session_file = os.path.join(session_path, f"{session_id}_session.json")
    
    with open(session_file, "w") as f:
        json.dump(data, f, indent=2)


def load_dataframe(session_id: str, data_type: str = "raw") -> Optional[pd.DataFrame]:
    """Load DataFrame from pickle"""
    session_path = get_session_path(session_id)
    file_path = os.path.join(session_path, f"{session_id}_{data_type}.pkl")
    
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            return pickle.load(f)
    return None


def save_dataframe(session_id: str, df: pd.DataFrame, data_type: str = "raw"):
    """Save DataFrame to pickle"""
    session_path = get_session_path(session_id)
    file_path = os.path.join(session_path, f"{session_id}_{data_type}.pkl")
    
    with open(file_path, "wb") as f:
        pickle.dump(df, f)


def save_artifact(session_id: str, artifact: Any, artifact_type: str):
    """Save a generic artifact (model, scaler, etc.)"""
    session_path = get_session_path(session_id)
    file_path = os.path.join(session_path, f"{session_id}_{artifact_type}.pkl")
    
    with open(file_path, "wb") as f:
        pickle.dump(artifact, f)


def load_artifact(session_id: str, artifact_type: str) -> Optional[Any]:
    """Load a generic artifact"""
    session_path = get_session_path(session_id)
    file_path = os.path.join(session_path, f"{session_id}_{artifact_type}.pkl")
    
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            return pickle.load(f)
    return None


@celery_app.task(bind=True, name="ml_tasks.train_model")
def train_model_task(
    self,
    session_id: str,
    target_col: str,
    model_type: str = "auto",
    hyperparams: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Background task for training ML models
    
    Args:
        session_id: Session ID for the dataset
        target_col: Target column name
        model_type: Model type or "auto" for automatic selection
        hyperparams: Optional hyperparameters
    
    Returns:
        Training results with metrics
    """
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, r2_score, mean_squared_error, mean_absolute_error
    
    try:
        self.update_state(state="PROGRESS", meta=JobResult.progress(1, 10, "Loading data..."))
        
        # Load processed data
        df = load_dataframe(session_id, "processed")
        if df is None:
            df = load_dataframe(session_id, "raw")
        
        if df is None:
            return JobResult.failure("Session data not found")
        
        if target_col not in df.columns:
            return JobResult.failure(f"Target column '{target_col}' not found")
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(2, 10, "Preparing features..."))
        
        # Prepare features and target
        df = df.dropna(subset=[target_col])
        y = df[target_col].copy()
        X = df.drop(columns=[target_col]).copy()
        
        # Determine task type
        is_classification = y.dtype == 'object' or y.nunique() <= 20
        
        # Encode target if classification
        label_encoder = None
        if is_classification and y.dtype == 'object':
            label_encoder = LabelEncoder()
            y = pd.Series(label_encoder.fit_transform(y), index=y.index)
            save_artifact(session_id, label_encoder, "label_encoder")
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(3, 10, "Encoding features..."))
        
        # One-hot encode categorical columns
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
        
        # Handle missing values
        num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        for col in num_cols:
            X[col] = X[col].fillna(X[col].median())
        
        # Convert to float64 for scaling
        X[num_cols] = X[num_cols].astype(np.float64)
        
        # Scale features
        scaler = StandardScaler()
        X[num_cols] = scaler.fit_transform(X[num_cols])
        save_artifact(session_id, scaler, "scaler")
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(4, 10, "Splitting data..."))
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Save test data for evaluation
        save_dataframe(session_id, X_test, "X_test")
        save_dataframe(session_id, pd.DataFrame(y_test), "y_test")
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(5, 10, "Selecting model..."))
        
        # Model selection
        if is_classification:
            models = {
                "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
                "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
                "gradient_boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
                "svm": SVC(probability=True, random_state=42),
                "knn": KNeighborsClassifier()
            }
        else:
            models = {
                "linear_regression": LinearRegression(),
                "ridge": Ridge(random_state=42),
                "random_forest": RandomForestRegressor(n_estimators=100, random_state=42),
                "gradient_boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
                "svr": SVR(),
                "knn": KNeighborsRegressor()
            }
        
        # Select model
        if model_type != "auto" and model_type in models:
            selected_models = {model_type: models[model_type]}
        else:
            selected_models = models
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(6, 10, "Training models..."))
        
        # Train and evaluate models
        results = {}
        best_model = None
        best_score = -float('inf')
        best_model_name = None
        
        model_count = len(selected_models)
        for idx, (name, model) in enumerate(selected_models.items()):
            try:
                progress = 6 + (idx / model_count) * 2
                self.update_state(state="PROGRESS", meta=JobResult.progress(
                    int(progress), 10, f"Training {name}..."
                ))
                
                # Apply hyperparameters if provided
                if hyperparams and name in hyperparams:
                    model.set_params(**hyperparams[name])
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                           scoring='accuracy' if is_classification else 'r2')
                
                # Train on full training set
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                if is_classification:
                    metrics = {
                        "accuracy": float(accuracy_score(y_test, y_pred)),
                        "precision": float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
                        "recall": float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
                        "f1": float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
                        "cv_mean": float(cv_scores.mean()),
                        "cv_std": float(cv_scores.std())
                    }
                    score = metrics["accuracy"]
                else:
                    metrics = {
                        "r2": float(r2_score(y_test, y_pred)),
                        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                        "mae": float(mean_absolute_error(y_test, y_pred)),
                        "cv_mean": float(cv_scores.mean()),
                        "cv_std": float(cv_scores.std())
                    }
                    score = metrics["r2"]
                
                results[name] = {
                    "metrics": metrics,
                    "score": score
                }
                
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_model_name = name
                    
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                results[name] = {"error": str(e)}
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(9, 10, "Saving model..."))
        
        # Save best model
        if best_model is not None:
            save_artifact(session_id, best_model, "model")
            
            # Update session data
            session_data = load_session_data(session_id)
            session_data["model_name"] = best_model_name
            session_data["model_type"] = "classification" if is_classification else "regression"
            session_data["target_col"] = target_col
            session_data["training_completed"] = datetime.utcnow().isoformat()
            session_data["feature_columns"] = X.columns.tolist()
            save_session_data(session_id, session_data)
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(10, 10, "Complete!"))
        
        return JobResult.success({
            "session_id": session_id,
            "task_type": "classification" if is_classification else "regression",
            "best_model": best_model_name,
            "best_score": best_score,
            "all_results": results,
            "feature_count": len(X.columns),
            "training_samples": len(X_train),
            "test_samples": len(X_test)
        }, "Model training completed successfully")
        
    except Exception as e:
        logger.error(f"Training task failed: {str(e)}\n{traceback.format_exc()}")
        return JobResult.failure(str(e), {"traceback": traceback.format_exc()})


@celery_app.task(bind=True, name="ml_tasks.evaluate_model")
def evaluate_model_task(self, session_id: str) -> Dict[str, Any]:
    """
    Background task for model evaluation
    """
    from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    try:
        self.update_state(state="PROGRESS", meta=JobResult.progress(1, 5, "Loading model..."))
        
        # Load model and test data
        model = load_artifact(session_id, "model")
        X_test = load_dataframe(session_id, "X_test")
        y_test_df = load_dataframe(session_id, "y_test")
        
        if model is None or X_test is None or y_test_df is None:
            return JobResult.failure("Model or test data not found")
        
        y_test = y_test_df.iloc[:, 0]
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(2, 5, "Making predictions..."))
        
        # Get predictions
        y_pred = model.predict(X_test)
        
        session_data = load_session_data(session_id)
        is_classification = session_data.get("model_type") == "classification"
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(3, 5, "Computing metrics..."))
        
        if is_classification:
            # Classification metrics
            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred).tolist()
            
            # ROC curve if binary classification
            roc_data = None
            if len(np.unique(y_test)) == 2 and hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
                fpr, tpr, thresholds = roc_curve(y_test, y_prob)
                roc_auc = auc(fpr, tpr)
                roc_data = {
                    "fpr": fpr.tolist(),
                    "tpr": tpr.tolist(),
                    "auc": float(roc_auc)
                }
            
            metrics = {
                "classification_report": report,
                "confusion_matrix": cm,
                "roc_curve": roc_data
            }
        else:
            # Regression metrics
            metrics = {
                "r2_score": float(r2_score(y_test, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "mae": float(mean_absolute_error(y_test, y_pred)),
                "residuals": (y_test.values - y_pred).tolist()[:100]  # First 100 residuals
            }
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(5, 5, "Complete!"))
        
        return JobResult.success({
            "session_id": session_id,
            "model_name": session_data.get("model_name"),
            "model_type": session_data.get("model_type"),
            "metrics": metrics,
            "test_samples": len(X_test)
        }, "Model evaluation completed")
        
    except Exception as e:
        logger.error(f"Evaluation task failed: {str(e)}")
        return JobResult.failure(str(e))


@celery_app.task(bind=True, name="ml_tasks.explain_model")
def explain_model_task(
    self,
    session_id: str,
    method: str = "shap",
    sample_size: int = 100
) -> Dict[str, Any]:
    """
    Background task for model explainability (SHAP/LIME)
    """
    try:
        self.update_state(state="PROGRESS", meta=JobResult.progress(1, 5, "Loading model..."))
        
        # Load model and test data
        model = load_artifact(session_id, "model")
        X_test = load_dataframe(session_id, "X_test")
        
        if model is None or X_test is None:
            return JobResult.failure("Model or test data not found")
        
        # Sample data for faster computation
        if len(X_test) > sample_size:
            X_sample = X_test.sample(n=sample_size, random_state=42)
        else:
            X_sample = X_test
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(2, 5, f"Computing {method} explanations..."))
        
        explanation_data = {}
        
        if method == "shap":
            try:
                import shap
                
                # Use appropriate explainer based on model type
                model_name = type(model).__name__.lower()
                
                if "tree" in model_name or "forest" in model_name or "boosting" in model_name:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_sample)
                else:
                    # Use KernelExplainer for other models
                    background = shap.sample(X_sample, min(100, len(X_sample)))
                    explainer = shap.KernelExplainer(model.predict, background)
                    shap_values = explainer.shap_values(X_sample.values[:50])
                
                # Handle different SHAP output formats
                if isinstance(shap_values, list):
                    shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
                
                # Feature importance from SHAP
                feature_importance = np.abs(shap_values).mean(axis=0).tolist()
                
                explanation_data = {
                    "method": "shap",
                    "feature_names": X_sample.columns.tolist(),
                    "feature_importance": feature_importance,
                    "shap_values_sample": shap_values[:10].tolist() if len(shap_values) > 10 else shap_values.tolist()
                }
                
                # Save SHAP values for later use
                save_artifact(session_id, {"values": shap_values, "features": X_sample.columns.tolist()}, "shap_values")
                
            except ImportError:
                return JobResult.failure("SHAP library not installed")
            except Exception as e:
                logger.error(f"SHAP computation failed: {str(e)}")
                return JobResult.failure(f"SHAP computation failed: {str(e)}")
        
        elif method == "lime":
            try:
                import lime
                import lime.lime_tabular
                
                session_data = load_session_data(session_id)
                is_classification = session_data.get("model_type") == "classification"
                
                explainer = lime.lime_tabular.LimeTabularExplainer(
                    X_sample.values,
                    feature_names=X_sample.columns.tolist(),
                    mode="classification" if is_classification else "regression"
                )
                
                # Explain a few instances
                explanations = []
                for i in range(min(5, len(X_sample))):
                    exp = explainer.explain_instance(
                        X_sample.iloc[i].values,
                        model.predict_proba if is_classification and hasattr(model, 'predict_proba') else model.predict,
                        num_features=10
                    )
                    explanations.append({
                        "instance_index": i,
                        "explanation": exp.as_list()
                    })
                
                explanation_data = {
                    "method": "lime",
                    "explanations": explanations
                }
                
            except ImportError:
                return JobResult.failure("LIME library not installed")
            except Exception as e:
                logger.error(f"LIME computation failed: {str(e)}")
                return JobResult.failure(f"LIME computation failed: {str(e)}")
        
        else:
            return JobResult.failure(f"Unknown explanation method: {method}")
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(5, 5, "Complete!"))
        
        return JobResult.success({
            "session_id": session_id,
            "explanation": explanation_data
        }, f"{method.upper()} explanation completed")
        
    except Exception as e:
        logger.error(f"Explanation task failed: {str(e)}")
        return JobResult.failure(str(e))


@celery_app.task(bind=True, name="ml_tasks.build_deployment")
def build_deployment_task(
    self,
    session_id: str,
    build_docker: bool = True,
    push_to_registry: bool = False
) -> Dict[str, Any]:
    """
    Background task for building deployment artifacts
    """
    import subprocess
    
    try:
        self.update_state(state="PROGRESS", meta=JobResult.progress(1, 5, "Loading model..."))
        
        model = load_artifact(session_id, "model")
        scaler = load_artifact(session_id, "scaler")
        session_data = load_session_data(session_id)
        
        if model is None:
            return JobResult.failure("Model not found")
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(2, 5, "Generating deployment files..."))
        
        # Create deployment directory
        deploy_dir = os.path.join(get_session_path(session_id), f"{session_id}_deployment")
        os.makedirs(deploy_dir, exist_ok=True)
        
        # Save model and scaler
        with open(os.path.join(deploy_dir, "model.pkl"), "wb") as f:
            pickle.dump(model, f)
        
        if scaler:
            with open(os.path.join(deploy_dir, "scaler.pkl"), "wb") as f:
                pickle.dump(scaler, f)
        
        # Generate main.py
        feature_cols = session_data.get("feature_columns", [])
        main_py = f'''"""Auto-generated FastAPI prediction service for session {session_id}"""
import pickle
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

app = FastAPI(title="ML Prediction Service", version="1.0.0")

# Load model and scaler at startup
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

scaler = None
try:
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    pass

FEATURE_COLUMNS = {feature_cols}

class PredictionRequest(BaseModel):
    data: List[Dict[str, Any]]

class PredictionResponse(BaseModel):
    predictions: List[Any]
    probabilities: List[List[float]] = None

@app.get("/health")
async def health_check():
    return {{"status": "healthy", "model_type": "{session_data.get('model_name', 'unknown')}"}}

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        df = pd.DataFrame(request.data)
        
        # Ensure all expected columns are present
        missing_cols = set(FEATURE_COLUMNS) - set(df.columns)
        for col in missing_cols:
            df[col] = 0
        
        df = df[FEATURE_COLUMNS]
        
        # Scale if scaler exists
        if scaler is not None:
            df = pd.DataFrame(scaler.transform(df), columns=df.columns)
        
        # Make predictions
        predictions = model.predict(df).tolist()
        
        # Get probabilities if available
        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(df).tolist()
        
        return PredictionResponse(predictions=predictions, probabilities=probabilities)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
'''
        
        with open(os.path.join(deploy_dir, "main.py"), "w") as f:
            f.write(main_py)
        
        # Generate requirements.txt
        requirements = """fastapi>=0.100.0
uvicorn>=0.22.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
pydantic>=2.0.0
"""
        with open(os.path.join(deploy_dir, "requirements.txt"), "w") as f:
            f.write(requirements)
        
        # Generate Dockerfile
        dockerfile = """FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
"""
        with open(os.path.join(deploy_dir, "Dockerfile"), "w") as f:
            f.write(dockerfile)
        
        # Generate docker-compose.yml
        docker_compose = f"""version: '3.8'

services:
  ml-service:
    build: .
    ports:
      - "8080:8080"
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout: 10s
      retries: 3
"""
        with open(os.path.join(deploy_dir, "docker-compose.yml"), "w") as f:
            f.write(docker_compose)
        
        result_data = {
            "session_id": session_id,
            "deployment_path": deploy_dir,
            "files_generated": ["main.py", "model.pkl", "requirements.txt", "Dockerfile", "docker-compose.yml"]
        }
        
        # Build Docker image if requested
        if build_docker:
            self.update_state(state="PROGRESS", meta=JobResult.progress(3, 5, "Building Docker image..."))
            try:
                image_name = f"ml-model-{session_id}"
                result = subprocess.run(
                    ["docker", "build", "-t", image_name, "."],
                    cwd=deploy_dir,
                    capture_output=True,
                    text=True,
                    timeout=600  # 10 minute timeout
                )
                
                if result.returncode == 0:
                    result_data["docker_image"] = image_name
                    result_data["docker_build"] = "success"
                else:
                    result_data["docker_build"] = "failed"
                    result_data["docker_error"] = result.stderr
            except Exception as e:
                result_data["docker_build"] = "failed"
                result_data["docker_error"] = str(e)
        
        # Push to registry if requested
        if push_to_registry and result_data.get("docker_build") == "success":
            self.update_state(state="PROGRESS", meta=JobResult.progress(4, 5, "Pushing to registry..."))
            # Implementation would depend on registry configuration
            result_data["registry_push"] = "not_configured"
        
        self.update_state(state="PROGRESS", meta=JobResult.progress(5, 5, "Complete!"))
        
        return JobResult.success(result_data, "Deployment artifacts generated successfully")
        
    except Exception as e:
        logger.error(f"Deployment task failed: {str(e)}")
        return JobResult.failure(str(e))


# Task status helpers
def get_task_status(task_id: str) -> Dict[str, Any]:
    """Get status of a Celery task"""
    result = AsyncResult(task_id, app=celery_app)
    
    status = {
        "task_id": task_id,
        "status": result.status,
        "ready": result.ready()
    }
    
    if result.ready():
        if result.successful():
            status["result"] = result.result
        else:
            status["error"] = str(result.result)
    elif result.status == "PROGRESS":
        status["progress"] = result.info
    
    return status


def cancel_task(task_id: str) -> bool:
    """Cancel a running task"""
    result = AsyncResult(task_id, app=celery_app)
    result.revoke(terminate=True)
    return True
