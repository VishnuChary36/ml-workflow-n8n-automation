# AI/ML Workflow Automation Platform

A production-grade, end-to-end ML pipeline platform that automates the entire machine learning lifecycle — from data upload and validation to model training, evaluation, explainability, and deployment artifact generation. Built with FastAPI, Celery, and integrated with n8n and Apache Airflow for workflow orchestration.

---

## Architecture

```
Frontend (React/Next.js, port 3000)
        ↓
FastAPI REST API (port 8000) ←→ n8n Workflow Engine (port 5678)
        ↓                              ↓
Celery Workers      ←→      Redis Broker (port 6379)
        ↓
Storage (Local / S3 / Azure Blob)
        ↓
Flower Monitoring Dashboard (port 5555)
```

| Component           | Description                                                 |
| ------------------- | ----------------------------------------------------------- |
| **Backend**         | FastAPI (Python) — core ML pipeline REST API                |
| **Background Jobs** | Celery + Redis — async training, evaluation, explainability |
| **Frontend**        | React / Next.js (port 3000)                                 |
| **n8n**             | Workflow automation engine (port 5678)                      |
| **Airflow**         | DAG-based orchestration                                     |
| **Monitoring**      | Flower dashboard for Celery task monitoring                 |

---

## Features

- **Automated ML Pipeline** — Upload data → EDA → Preprocessing → Training → Evaluation → Explainability → Deployment
- **Auto Task Detection** — Automatically detects classification vs regression tasks
- **Auto Model Selection** — Trains multiple algorithms with 5-fold cross-validation, selects the best
- **Explainability** — SHAP and LIME explanations for model predictions
- **Deployment Artifact Generation** — Auto-generates FastAPI prediction service, Dockerfile, and docker-compose.yml
- **Multi-Storage Support** — Local filesystem, AWS S3, or Azure Blob Storage
- **Authentication** — JWT tokens + API key authentication with scope-based RBAC
- **Background Processing** — Celery workers for long-running ML tasks
- **Workflow Orchestration** — Integration with n8n and Apache Airflow

---

## Supported ML Algorithms

| Classification                  | Regression                     |
| ------------------------------- | ------------------------------ |
| Logistic Regression             | Linear Regression              |
| Random Forest Classifier        | Ridge / Lasso Regression       |
| Gradient Boosting Classifier    | Random Forest Regressor        |
| Support Vector Classifier (SVC) | Gradient Boosting Regressor    |
| K-Nearest Neighbors Classifier  | Support Vector Regressor (SVR) |
| XGBoost Classifier              | K-Nearest Neighbors Regressor  |
| LightGBM Classifier             | XGBoost Regressor              |

---

## Tech Stack

| Category            | Technologies                                               |
| ------------------- | ---------------------------------------------------------- |
| **API Framework**   | FastAPI, Uvicorn, Pydantic                                 |
| **ML / Data**       | scikit-learn, pandas, NumPy, SHAP, XGBoost, LightGBM, LIME |
| **Authentication**  | python-jose (JWT), passlib (bcrypt), API Key               |
| **Background Jobs** | Celery, Redis, Flower                                      |
| **Storage**         | Local filesystem, AWS S3 (boto3), Azure Blob Storage       |
| **Validation**      | chardet (encoding detection), openpyxl (Excel)             |
| **Deployment**      | Docker, docker-compose                                     |
| **Orchestration**   | n8n, Apache Airflow                                        |
| **Config**          | pydantic-settings (.env files)                             |
| **Testing**         | pytest, pytest-asyncio, httpx                              |

---

## Project Structure

```
Major-Project/
├── ai-ml-workflow-automation/
│   ├── start-all.bat            # Master startup script (all services)
│   ├── stop-all.bat             # Graceful shutdown of all services
│   ├── backend/
│   │   ├── app_v2.py            # Main FastAPI application
│   │   ├── auth.py              # JWT + API key authentication
│   │   ├── config.py            # Configuration management
│   │   ├── tasks.py             # Celery background tasks (training, eval, SHAP)
│   │   ├── storage.py           # Artifact storage abstraction (Local/S3/Azure)
│   │   ├── validators.py        # Data validation & schema inference
│   │   ├── requirements.txt     # Python dependencies
│   │   ├── .env.example         # Environment variable template
│   │   ├── artifacts/           # Stored artifacts (models, plots, etc.)
│   │   ├── logs/                # Application logs
│   │   └── session_data/        # Session files & deployment artifacts
│   ├── frontend/                # Frontend application
│   ├── infra/                   # Infrastructure configurations
│   └── n8n/                     # n8n workflow configs
├── airflow/
│   └── dags/                    # Airflow DAG definitions
├── data/                        # Dataset storage
├── ml/                          # ML experiments
└── top_1000_instagrammers.csv   # Sample dataset
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Redis
- Node.js v20+ (for n8n)
- Docker (optional, for deployment)

### Quick Start

The easiest way to run everything is with the provided startup script:

```bash
cd ai-ml-workflow-automation
start-all.bat
```

This automatically:

1. Installs Redis (if needed)
2. Creates a Python virtual environment
3. Installs all dependencies
4. Starts FastAPI, Celery, Flower, n8n, and Frontend

**Flags:**

- `--backend-only` — Start only the backend services
- `--no-n8n` — Skip n8n workflow engine
- `--no-frontend` — Skip frontend

To stop all services:

```bash
stop-all.bat
```

### Manual Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/VishnuChary36/ml-workflow-n8n-automation.git
   cd ml-workflow-n8n-automation
   ```

2. **Create a virtual environment**

   ```bash
   cd ai-ml-workflow-automation/backend
   python -m venv venv
   venv\Scripts\activate       # Windows
   # source venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   ```bash
   cp .env.example .env
   # Edit .env and set API_KEY and JWT_SECRET_KEY
   ```

5. **Start Redis**

   ```bash
   redis-server
   ```

6. **Start the API server**

   ```bash
   uvicorn app_v2:app --reload --port 8000
   ```

7. **Start Celery worker** (in a new terminal)

   ```bash
   celery -A tasks worker --pool=solo --loglevel=info
   ```

8. **Start Flower** (optional, in a new terminal)
   ```bash
   celery -A tasks flower --port=5555
   ```

---

## API Endpoints

| Method   | Endpoint                                 | Description                            |
| -------- | ---------------------------------------- | -------------------------------------- |
| `POST`   | `/api/auth/login`                        | JWT token login                        |
| `GET`    | `/api/auth/me`                           | Current user info                      |
| `GET`    | `/health`                                | Health check                           |
| `POST`   | `/api/upload`                            | Upload dataset (CSV/XLSX/JSON/Parquet) |
| `GET`    | `/api/eda/{session_id}`                  | Exploratory data analysis              |
| `GET`    | `/api/preprocess-recommend/{session_id}` | Preprocessing recommendations          |
| `POST`   | `/api/preprocess`                        | Apply preprocessing                    |
| `GET`    | `/api/model-select/{session_id}`         | Model recommendations                  |
| `POST`   | `/api/train`                             | Train model (sync or async)            |
| `GET`    | `/api/evaluate/{session_id}`             | Model evaluation metrics               |
| `POST`   | `/api/explain`                           | SHAP/LIME explainability               |
| `GET`    | `/api/deploy/{session_id}`               | Generate deployment artifacts          |
| `GET`    | `/api/task/{task_id}`                    | Check background task status           |
| `DELETE` | `/api/task/{task_id}`                    | Cancel background task                 |
| `GET`    | `/api/session/{session_id}`              | Get session info                       |
| `GET`    | `/api/sessions`                          | List all sessions                      |
| `DELETE` | `/api/session/{session_id}`              | Delete session                         |

**Interactive API Docs:** `http://localhost:8000/docs`

---

## Environment Variables

| Variable                      | Required | Default                    | Description                 |
| ----------------------------- | -------- | -------------------------- | --------------------------- |
| `API_KEY`                     | Yes      | —                          | API key for authentication  |
| `JWT_SECRET_KEY`              | Yes      | —                          | JWT signing secret          |
| `JWT_ALGORITHM`               | No       | `HS256`                    | JWT algorithm               |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | No       | `30`                       | Token expiry (minutes)      |
| `STORAGE_TYPE`                | No       | `local`                    | `local`, `s3`, or `azure`   |
| `LOCAL_STORAGE_PATH`          | No       | `./artifacts`              | Local artifact storage path |
| `REDIS_URL`                   | No       | `redis://localhost:6379/0` | Redis connection URL        |
| `DEBUG`                       | No       | `false`                    | Debug mode                  |
| `MAX_UPLOAD_SIZE_MB`          | No       | `100`                      | Max upload file size (MB)   |
| `CORS_ORIGINS`                | No       | `localhost:3000,8080`      | Allowed CORS origins        |
| `SESSION_EXPIRY_HOURS`        | No       | `24`                       | Session TTL (hours)         |

See [.env.example](ai-ml-workflow-automation/backend/.env.example) for the full list including S3, Azure, Docker registry, MLflow, and HuggingFace variables.

---

## Service URLs

| Service        | URL                        |
| -------------- | -------------------------- |
| FastAPI Server | http://localhost:8000      |
| API Docs       | http://localhost:8000/docs |
| Flower         | http://localhost:5555      |
| n8n            | http://localhost:5678      |
| Frontend       | http://localhost:3000      |

---

## ML Pipeline Workflow

```
1. Upload Data        →  POST /api/upload
2. Explore Data       →  GET  /api/eda/{session_id}
3. Get Recommendations→  GET  /api/preprocess-recommend/{session_id}
4. Preprocess Data    →  POST /api/preprocess
5. Select Model       →  GET  /api/model-select/{session_id}
6. Train Model        →  POST /api/train
7. Evaluate Model     →  GET  /api/evaluate/{session_id}
8. Explain Model      →  POST /api/explain
9. Deploy Model       →  GET  /api/deploy/{session_id}
```

---

## License

This project is for educational and research purposes.
