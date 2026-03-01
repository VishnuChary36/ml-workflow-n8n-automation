"""
AI/ML Workflow Automation API - Production Hardened
Features: Authentication, Validation, Background Tasks, Persistent Storage
"""
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import uuid
import pickle
import json
import logging

# Import our modules
try:
    from auth import require_auth, create_access_token, AuthUser, Scope
    from validators import DatasetValidator, ValidationResult, dataset_validator
    from storage import artifact_manager
    from config import settings
    AUTH_ENABLED = True
except ImportError as e:
    logging.warning(f"Auth/Validators not available, running in dev mode: {e}")
    AUTH_ENABLED = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI/ML Workflow Automation API",
    description="Production ML Pipeline with Auth, Validation, and Background Jobs",
    version="2.0.0"
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session storage (backed by disk)
sessions: Dict[str, Dict[str, Any]] = {}

# Directory for storing session data
DATA_DIR = os.path.join(os.path.dirname(__file__), "session_data")
os.makedirs(DATA_DIR, exist_ok=True)

# ============== MODELS ==============

class PreprocessRequest(BaseModel):
    session_id: str
    target_column: str
    steps: Optional[List[str]] = None

class TrainRequest(BaseModel):
    session_id: str
    model_type: Optional[str] = None
    test_size: float = 0.2
    use_background: bool = False  # If True, run as Celery task
    hyperparams: Optional[Dict[str, Any]] = None

class ExplainRequest(BaseModel):
    session_id: str
    method: str = "shap"
    sample_index: Optional[int] = 0
    use_background: bool = False

class LoginRequest(BaseModel):
    username: str
    password: str

class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    progress: Optional[Dict] = None
    result: Optional[Dict] = None

# ============== HELPER FUNCTIONS ==============

def get_session(session_id: str) -> Dict[str, Any]:
    """Get session from memory or load from disk"""
    if session_id not in sessions:
        session_path = os.path.join(DATA_DIR, f"{session_id}_session.json")
        if os.path.exists(session_path):
            with open(session_path, 'r') as f:
                sessions[session_id] = json.load(f)
        else:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    return sessions[session_id]

def save_session(session_id: str):
    """Save session metadata to disk"""
    if session_id in sessions:
        session_path = os.path.join(DATA_DIR, f"{session_id}_session.json")
        with open(session_path, 'w') as f:
            json.dump(sessions[session_id], f, indent=2)

def save_dataframe(session_id: str, df: pd.DataFrame, name: str = "data"):
    path = os.path.join(DATA_DIR, f"{session_id}_{name}.pkl")
    df.to_pickle(path)
    return path

def load_dataframe(session_id: str, name: str = "data") -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{session_id}_{name}.pkl")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Data not found for session {session_id}")
    return pd.read_pickle(path)

# Optional auth dependency
def optional_auth():
    """Return auth dependency if enabled, otherwise None"""
    if AUTH_ENABLED:
        return Depends(require_auth(Scope.READ))
    return None

# ============== AUTH ENDPOINTS (if enabled) ==============

@app.post("/api/auth/login")
async def login(request: LoginRequest):
    """Login and get JWT token"""
    if not AUTH_ENABLED:
        return {"message": "Auth not enabled", "token": "dev-mode"}
    
    # In production, validate against database
    # For demo, accept any user
    if request.username and request.password:
        token = create_access_token({
            "sub": request.username,
            "scopes": ["read", "write", "train"]
        })
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": 1800
        }
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.get("/api/auth/me")
async def get_current_user():
    """Get current user info (when auth is enabled)"""
    if not AUTH_ENABLED:
        return {"user": "dev-mode", "scopes": ["all"]}
    # Would use: user: AuthUser = Depends(require_auth())
    return {"message": "Implement with proper auth dependency"}

# ============== HEALTH CHECK ==============

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "auth_enabled": AUTH_ENABLED,
        "storage_type": getattr(settings, 'STORAGE_TYPE', 'local') if AUTH_ENABLED else 'local'
    }

# ============== 1. UPLOAD ==============

@app.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    validate: bool = Query(True, description="Run validation on upload")
):
    """Upload CSV file and create a new session with optional validation"""
    session_id = str(uuid.uuid4())[:8]
    
    validation_result = None
    
    if validate and AUTH_ENABLED:
        # Use validator for encoding detection and quality checks
        try:
            df, validation_result = await dataset_validator.validate_upload(file)
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Validation error: {e}")
            # Fallback to simple read
            await file.seek(0)
            df = pd.read_csv(file.file)
    else:
        # Simple read without validation
        df = pd.read_csv(file.file)
    
    save_dataframe(session_id, df, "raw")
    
    sessions[session_id] = {
        "filename": file.filename,
        "rows": len(df),
        "columns": list(df.columns),
        "status": "uploaded",
        "validated": validate and validation_result is not None
    }
    
    if validation_result:
        sessions[session_id]["validation"] = {
            "is_valid": validation_result.is_valid,
            "warnings_count": len(validation_result.warnings),
            "issues_count": len(validation_result.issues)
        }
    
    save_session(session_id)
    
    response = {
        "session_id": session_id,
        "filename": file.filename,
        "rows": len(df),
        "columns": list(df.columns),
        "message": "File uploaded successfully. Use session_id for subsequent operations."
    }
    
    if validation_result:
        response["validation"] = validation_result.dict() if hasattr(validation_result, 'dict') else validation_result.__dict__
    
    return response

# ============== 2. EDA + SCHEMA DETECTION ==============

@app.get("/api/eda/{session_id}")
async def eda(session_id: str):
    """Perform Exploratory Data Analysis"""
    df = load_dataframe(session_id, "raw")
    session = get_session(session_id)
    
    # Detect column types
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime']).columns.tolist()
    
    # Basic statistics
    stats = {}
    for col in numeric_cols:
        stats[col] = {
            "mean": float(df[col].mean()) if not pd.isna(df[col].mean()) else None,
            "std": float(df[col].std()) if not pd.isna(df[col].std()) else None,
            "min": float(df[col].min()) if not pd.isna(df[col].min()) else None,
            "max": float(df[col].max()) if not pd.isna(df[col].max()) else None,
            "median": float(df[col].median()) if not pd.isna(df[col].median()) else None
        }
    
    # Categorical stats
    cat_stats = {}
    for col in categorical_cols:
        cat_stats[col] = {
            "unique_count": int(df[col].nunique()),
            "top_values": df[col].value_counts().head(5).to_dict()
        }
    
    # Missing values
    missing = df.isnull().sum().to_dict()
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2).to_dict()
    
    # Detect potential target column
    potential_targets = []
    for col in df.columns:
        if col.lower() in ['target', 'label', 'class', 'y', 'output']:
            potential_targets.append(col)
    if not potential_targets:
        potential_targets.append(df.columns[-1])
    
    # Detect task type
    target_col = potential_targets[0]
    if df[target_col].dtype in ['object', 'category'] or df[target_col].nunique() < 10:
        task_type = "classification"
    else:
        task_type = "regression"
    
    session["eda_complete"] = True
    session["task_type"] = task_type
    session["potential_targets"] = potential_targets
    save_session(session_id)
    
    return {
        "session_id": session_id,
        "schema": {
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "datetime_columns": datetime_cols
        },
        "statistics": stats,
        "categorical_stats": cat_stats,
        "missing_values": missing,
        "missing_percentage": missing_pct,
        "potential_target_columns": potential_targets,
        "detected_task_type": task_type,
        "dtypes": df.dtypes.astype(str).to_dict()
    }

# ============== 3. PREPROCESSING RECOMMENDATION ==============

@app.get("/api/preprocess-recommend/{session_id}")
async def preprocess_recommend(session_id: str):
    """Recommend preprocessing steps based on data analysis"""
    df = load_dataframe(session_id, "raw")
    
    recommendations = []
    
    # Missing value handling
    missing_cols = df.columns[df.isnull().any()].tolist()
    if missing_cols:
        for col in missing_cols:
            missing_pct = df[col].isnull().sum() / len(df) * 100
            if missing_pct > 50:
                recommendations.append({
                    "step": "drop_column",
                    "column": col,
                    "reason": f"Column has {missing_pct:.1f}% missing values"
                })
            elif df[col].dtype in ['object']:
                recommendations.append({
                    "step": "impute_mode",
                    "column": col,
                    "reason": "Categorical column with missing values"
                })
            else:
                recommendations.append({
                    "step": "impute_median",
                    "column": col,
                    "reason": "Numeric column with missing values"
                })
    
    # Encoding
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    for col in cat_cols:
        if df[col].nunique() <= 10:
            recommendations.append({
                "step": "one_hot_encode",
                "column": col,
                "reason": f"Low cardinality ({df[col].nunique()} unique values)"
            })
        else:
            recommendations.append({
                "step": "label_encode",
                "column": col,
                "reason": f"High cardinality ({df[col].nunique()} unique values)"
            })
    
    # Scaling
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    if num_cols:
        recommendations.append({
            "step": "standard_scale",
            "columns": num_cols,
            "reason": "Normalize numeric features for better model performance"
        })
    
    return {
        "session_id": session_id,
        "recommendations": recommendations,
        "summary": {
            "imputation_needed": len(missing_cols) > 0,
            "encoding_needed": len(cat_cols) > 0,
            "scaling_recommended": len(num_cols) > 0
        }
    }

# ============== 4. APPLY PREPROCESSING ==============

@app.post("/api/preprocess")
async def preprocess(request: PreprocessRequest):
    """Apply preprocessing steps"""
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.impute import SimpleImputer
    
    df = load_dataframe(request.session_id, "raw")
    session = get_session(request.session_id)
    
    target_col = request.target_column
    if target_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{target_col}' not found")
    
    # Drop rows where target is NaN
    df = df.dropna(subset=[target_col])
    
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    
    applied_steps = []
    steps = request.steps or ["impute", "encode", "scale"]
    
    # 1. Imputation
    if "impute" in steps:
        num_cols = X.select_dtypes(include=['number']).columns.tolist()
        if len(num_cols) > 0 and X[num_cols].isnull().any().any():
            imputer = SimpleImputer(strategy='median')
            imputed_values = imputer.fit_transform(X[num_cols])
            X[num_cols] = imputed_values
            applied_steps.append("numeric_imputation_median")
        
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        if len(cat_cols) > 0 and X[cat_cols].isnull().any().any():
            for col in cat_cols:
                mode_val = X[col].mode()[0] if not X[col].mode().empty else 'missing'
                X[col] = X[col].fillna(mode_val)
            applied_steps.append("categorical_imputation_mode")
    
    # 2. Encoding
    if "encode" in steps:
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
            applied_steps.append(f"one_hot_encoding_{len(cat_cols)}_columns")
    
    # 3. Scaling
    if "scale" in steps:
        num_cols = X.select_dtypes(include=['number']).columns.tolist()
        if len(num_cols) > 0:
            X[num_cols] = X[num_cols].astype(np.float64)
            scaler = StandardScaler()
            scaled_values = scaler.fit_transform(X[num_cols])
            X[num_cols] = scaled_values
            with open(os.path.join(DATA_DIR, f"{request.session_id}_scaler.pkl"), 'wb') as f:
                pickle.dump(scaler, f)
            applied_steps.append("standard_scaling")
    
    # Encode target if non-numeric
    is_numeric_target = pd.api.types.is_numeric_dtype(y)
    
    if not is_numeric_target:
        le = LabelEncoder()
        y_encoded = le.fit_transform(y.astype(str))
        y = pd.Series(y_encoded, index=y.index, name=target_col)
        session["label_encoder_classes"] = le.classes_.tolist()
        session["task_type"] = "classification"
        with open(os.path.join(DATA_DIR, f"{request.session_id}_label_encoder.pkl"), 'wb') as f:
            pickle.dump(le, f)
        applied_steps.append(f"target_label_encoding_{len(le.classes_)}_classes")
    else:
        if y.isnull().any():
            y = y.fillna(y.median())
            applied_steps.append("target_nan_filled_median")
        if y.nunique() < 20:
            session["task_type"] = "classification"
        else:
            session["task_type"] = "regression"
    
    # Final NaN check
    if X.isnull().any().any():
        X = X.fillna(0)
        applied_steps.append("remaining_nan_filled_zero")
    
    processed_df = X.copy()
    processed_df[target_col] = y.values
    
    if not pd.api.types.is_numeric_dtype(processed_df[target_col]):
        processed_df[target_col] = pd.to_numeric(processed_df[target_col], errors='coerce').fillna(0).astype(int)
        applied_steps.append("target_forced_numeric")
    
    save_dataframe(request.session_id, processed_df, "processed")
    
    session["target_column"] = target_col
    session["feature_columns"] = X.columns.tolist()
    session["preprocessing_complete"] = True
    save_session(request.session_id)
    
    return {
        "session_id": request.session_id,
        "applied_steps": applied_steps,
        "final_shape": {"rows": len(X), "columns": len(X.columns)},
        "feature_columns": X.columns.tolist(),
        "target_column": target_col
    }

# ============== 5. MODEL SELECTION ==============

@app.get("/api/model-select/{session_id}")
async def model_select(session_id: str):
    """Recommend models based on task type and data characteristics"""
    session = get_session(session_id)
    df = load_dataframe(session_id, "processed")
    
    task_type = session.get("task_type", "classification")
    n_samples = len(df)
    n_features = len(df.columns) - 1
    
    if task_type == "classification":
        recommendations = [
            {"model": "RandomForestClassifier", "reason": "Good baseline, handles non-linear relationships", "priority": 1},
            {"model": "XGBClassifier", "reason": "High performance, handles missing values", "priority": 2},
            {"model": "LogisticRegression", "reason": "Fast, interpretable, good for linear relationships", "priority": 3}
        ]
        if n_samples > 10000:
            recommendations.append({"model": "LGBMClassifier", "reason": "Efficient for large datasets", "priority": 2})
    else:
        recommendations = [
            {"model": "RandomForestRegressor", "reason": "Good baseline, handles non-linear relationships", "priority": 1},
            {"model": "XGBRegressor", "reason": "High performance gradient boosting", "priority": 2},
            {"model": "LinearRegression", "reason": "Fast, interpretable baseline", "priority": 3}
        ]
    
    session["recommended_models"] = recommendations
    save_session(session_id)
    
    return {
        "session_id": session_id,
        "task_type": task_type,
        "data_size": {"samples": n_samples, "features": n_features},
        "recommended_models": recommendations,
        "default_model": recommendations[0]["model"]
    }

# ============== 6. TRAINING (with optional background task) ==============

@app.post("/api/train")
async def train(request: TrainRequest, background_tasks: BackgroundTasks):
    """Train the selected model (optionally as background task)"""
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, LinearRegression
    
    # Check if background processing requested
    if request.use_background:
        try:
            from tasks import train_model_task
            task = train_model_task.delay(
                session_id=request.session_id,
                target_col=get_session(request.session_id).get("target_column"),
                model_type=request.model_type or "auto",
                hyperparams=request.hyperparams
            )
            return {
                "session_id": request.session_id,
                "task_id": task.id,
                "status": "submitted",
                "message": "Training job submitted. Check status at /api/task/{task_id}"
            }
        except ImportError:
            logger.warning("Celery not available, running synchronously")
    
    # Synchronous training
    session = get_session(request.session_id)
    df = load_dataframe(request.session_id, "processed")
    
    target_col = session.get("target_column")
    if not target_col:
        raise HTTPException(status_code=400, detail="Preprocessing not complete. Run /api/preprocess first.")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=request.test_size, random_state=42)
    
    save_dataframe(request.session_id, X_test, "X_test")
    save_dataframe(request.session_id, pd.DataFrame(y_test), "y_test")
    
    task_type = session.get("task_type", "classification")
    model_type = request.model_type
    
    if not model_type:
        model_type = "RandomForestClassifier" if task_type == "classification" else "RandomForestRegressor"
    
    # Initialize model
    if model_type == "RandomForestClassifier":
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == "RandomForestRegressor":
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == "LogisticRegression":
        model = LogisticRegression(max_iter=1000, random_state=42)
    elif model_type == "LinearRegression":
        model = LinearRegression()
    elif model_type == "XGBClassifier":
        try:
            from xgboost import XGBClassifier
            model = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
        except ImportError:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model_type = "RandomForestClassifier (XGBoost not installed)"
    elif model_type == "XGBRegressor":
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(n_estimators=100, random_state=42)
        except ImportError:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model_type = "RandomForestRegressor (XGBoost not installed)"
    else:
        raise HTTPException(status_code=400, detail=f"Unknown model type: {model_type}")
    
    model.fit(X_train, y_train)
    
    model_path = os.path.join(DATA_DIR, f"{request.session_id}_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    session["model_type"] = model_type
    session["training_complete"] = True
    session["train_size"] = len(X_train)
    session["test_size"] = len(X_test)
    save_session(request.session_id)
    
    train_score = model.score(X_train, y_train)
    
    return {
        "session_id": request.session_id,
        "model_type": model_type,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "training_score": round(train_score, 4),
        "message": "Model trained successfully. Run /api/evaluate for detailed metrics."
    }

# ============== 7. EVALUATION ==============

@app.get("/api/evaluate/{session_id}")
async def evaluate(session_id: str):
    """Evaluate the trained model"""
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        mean_squared_error, mean_absolute_error, r2_score,
        confusion_matrix
    )
    
    session = get_session(session_id)
    
    if not session.get("training_complete"):
        raise HTTPException(status_code=400, detail="Training not complete. Run /api/train first.")
    
    model_path = os.path.join(DATA_DIR, f"{session_id}_model.pkl")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    X_test = load_dataframe(session_id, "X_test")
    y_test = load_dataframe(session_id, "y_test").iloc[:, 0]
    
    y_pred = model.predict(X_test)
    
    task_type = session.get("task_type", "classification")
    
    if task_type == "classification":
        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            "f1_score": round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4)
        }
        cm = confusion_matrix(y_test, y_pred).tolist()
        return {
            "session_id": session_id,
            "task_type": task_type,
            "metrics": metrics,
            "confusion_matrix": cm,
            "test_samples": len(y_test)
        }
    else:
        metrics = {
            "mse": round(mean_squared_error(y_test, y_pred), 4),
            "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
            "mae": round(mean_absolute_error(y_test, y_pred), 4),
            "r2_score": round(r2_score(y_test, y_pred), 4)
        }
        return {
            "session_id": session_id,
            "task_type": task_type,
            "metrics": metrics,
            "test_samples": len(y_test)
        }

# ============== 8. EXPLAINABILITY ==============

@app.post("/api/explain")
async def explain(request: ExplainRequest):
    """Generate model explanations using SHAP or feature importance"""
    
    if request.use_background:
        try:
            from tasks import explain_model_task
            task = explain_model_task.delay(
                session_id=request.session_id,
                method=request.method
            )
            return {
                "session_id": request.session_id,
                "task_id": task.id,
                "status": "submitted",
                "message": "Explanation job submitted. Check status at /api/task/{task_id}"
            }
        except ImportError:
            logger.warning("Celery not available, running synchronously")
    
    session = get_session(request.session_id)
    
    if not session.get("training_complete"):
        raise HTTPException(status_code=400, detail="Training not complete. Run /api/train first.")
    
    model_path = os.path.join(DATA_DIR, f"{request.session_id}_model.pkl")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    X_test = load_dataframe(request.session_id, "X_test")
    feature_names = X_test.columns.tolist()
    
    explanation = {}
    
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        feature_importance = dict(zip(feature_names, [round(float(x), 4) for x in importance]))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        explanation["feature_importance"] = feature_importance
        explanation["top_features"] = list(feature_importance.keys())[:10]
    
    if request.method == "shap":
        try:
            import shap
            
            sample_size = min(100, len(X_test))
            X_sample = X_test.iloc[:sample_size]
            
            if hasattr(model, 'feature_importances_'):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
                
                if isinstance(shap_values, list):
                    shap_importance = np.abs(shap_values[1]).mean(axis=0)
                else:
                    shap_importance = np.abs(shap_values).mean(axis=0)
                
                shap_importance_dict = dict(zip(feature_names, [round(float(x), 4) for x in shap_importance]))
                shap_importance_dict = dict(sorted(shap_importance_dict.items(), key=lambda x: x[1], reverse=True))
                
                explanation["shap_importance"] = shap_importance_dict
                explanation["method"] = "shap"
                
        except ImportError:
            explanation["shap_error"] = "SHAP not installed. Using feature importance instead."
            explanation["method"] = "feature_importance"
        except Exception as e:
            explanation["shap_error"] = str(e)
            explanation["method"] = "feature_importance"
    
    return {
        "session_id": request.session_id,
        "explanation": explanation
    }

# ============== 9. AUTO DEPLOYMENT ==============

@app.get("/api/deploy/{session_id}")
async def deploy(session_id: str):
    """Generate deployment artifacts (FastAPI app + Dockerfile)"""
    session = get_session(session_id)
    
    if not session.get("training_complete"):
        raise HTTPException(status_code=400, detail="Training not complete. Run /api/train first.")
    
    feature_columns = session.get("feature_columns", [])
    target_column = session.get("target_column", "target")
    model_type = session.get("model_type", "Unknown")
    
    deploy_dir = os.path.join(DATA_DIR, f"{session_id}_deployment")
    os.makedirs(deploy_dir, exist_ok=True)
    
    import shutil
    shutil.copy(
        os.path.join(DATA_DIR, f"{session_id}_model.pkl"),
        os.path.join(deploy_dir, "model.pkl")
    )
    
    app_code = f'''from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd
from typing import List

app = FastAPI(title="ML Model API - {session_id}")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

FEATURE_COLUMNS = {feature_columns}

class PredictionInput(BaseModel):
    features: dict

class BatchPredictionInput(BaseModel):
    data: List[dict]

@app.get("/health")
def health():
    return {{"status": "healthy", "model": "{model_type}"}}

@app.post("/predict")
def predict(input_data: PredictionInput):
    df = pd.DataFrame([input_data.features])
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    prediction = model.predict(df)
    return {{"prediction": prediction.tolist()[0]}}

@app.post("/predict/batch")
def predict_batch(input_data: BatchPredictionInput):
    df = pd.DataFrame(input_data.data)
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    predictions = model.predict(df)
    return {{"predictions": predictions.tolist()}}
'''
    
    with open(os.path.join(deploy_dir, "main.py"), 'w') as f:
        f.write(app_code)
    
    dockerfile = '''FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
'''
    
    with open(os.path.join(deploy_dir, "Dockerfile"), 'w') as f:
        f.write(dockerfile)
    
    requirements = '''fastapi>=0.100.0
uvicorn>=0.23.0
pandas>=2.0.0
scikit-learn>=1.3.0
numpy>=1.24.0
'''
    
    with open(os.path.join(deploy_dir, "requirements.txt"), 'w') as f:
        f.write(requirements)
    
    docker_compose = f'''version: "3.8"
services:
  ml-api:
    build: .
    ports:
      - "8001:8000"
    restart: unless-stopped
'''
    
    with open(os.path.join(deploy_dir, "docker-compose.yml"), 'w') as f:
        f.write(docker_compose)
    
    return {
        "session_id": session_id,
        "deployment_path": deploy_dir,
        "files_generated": ["main.py", "Dockerfile", "requirements.txt", "docker-compose.yml", "model.pkl"],
        "instructions": {
            "build": f"cd {deploy_dir} && docker build -t ml-model-{session_id} .",
            "run": f"docker run -p 8001:8000 ml-model-{session_id}",
            "test": "curl http://localhost:8001/health"
        }
    }

# ============== TASK STATUS (for background jobs) ==============

@app.get("/api/task/{task_id}")
async def get_task_status(task_id: str):
    """Get status of a background task"""
    try:
        from tasks import get_task_status
        return get_task_status(task_id)
    except ImportError:
        return {"error": "Background tasks not available (Celery not installed)"}

@app.delete("/api/task/{task_id}")
async def cancel_task(task_id: str):
    """Cancel a running background task"""
    try:
        from tasks import cancel_task
        cancel_task(task_id)
        return {"message": f"Task {task_id} cancelled"}
    except ImportError:
        return {"error": "Background tasks not available"}

# ============== UTILITY ENDPOINTS ==============

@app.get("/api/session/{session_id}")
async def get_session_info(session_id: str):
    """Get session status and info"""
    session = get_session(session_id)
    return {"session_id": session_id, **session}

@app.get("/api/sessions")
async def list_sessions():
    """List all active sessions"""
    # Also load sessions from disk
    import glob
    for f in glob.glob(os.path.join(DATA_DIR, "*_session.json")):
        sid = os.path.basename(f).replace("_session.json", "")
        if sid not in sessions:
            with open(f, 'r') as file:
                sessions[sid] = json.load(file)
    
    return {
        "sessions": [
            {"session_id": sid, "status": info.get("status", "unknown"), "filename": info.get("filename")}
            for sid, info in sessions.items()
        ]
    }

@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and its data"""
    if session_id in sessions:
        del sessions[session_id]
    
    import glob
    for f in glob.glob(os.path.join(DATA_DIR, f"{session_id}_*")):
        os.remove(f)
    
    return {"message": f"Session {session_id} deleted"}

# Legacy endpoints for backward compatibility
@app.post("/api/profile")
async def profile(file: UploadFile = File(...)):
    """Legacy endpoint - use /api/upload + /api/eda instead"""
    df = pd.read_csv(file.file)
    return {
        "rows": len(df),
        "columns": df.columns.tolist(),
        "missing": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict()
    }

@app.post("/api/preprocess-suggest")
async def preprocess_suggest_legacy(file: UploadFile = File(...)):
    """Legacy endpoint"""
    df = pd.read_csv(file.file)
    suggestions = []
    if df.isnull().sum().any():
        suggestions.append("Imputation Required")
    if df.select_dtypes(include='object').shape[1] > 0:
        suggestions.append("Encoding Required")
    if df.select_dtypes(include='number').shape[1] > 0:
        suggestions.append("Scaling Recommended")
    return {"steps": suggestions}
