# AI/ML Workflow Automation - Production Setup

## Overview

This is a production-hardened ML pipeline API with:

- **Authentication**: JWT tokens and API key authentication
- **Input Validation**: Automatic charset detection, schema validation, data quality checks
- **Background Jobs**: Celery + Redis for long-running training tasks
- **Persistent Storage**: Local, S3, or Azure Blob Storage for artifacts
- **n8n Integration**: Workflow automation support
- **One-Click Startup**: Single batch file to run everything

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│    n8n      │────▶│  FastAPI    │────▶│   Celery    │
│  Workflow   │     │    API      │     │   Worker    │
└─────────────┘     └──────┬──────┘     └──────┬──────┘
                           │                    │
                    ┌──────▼──────┐      ┌──────▼──────┐
                    │   Redis     │      │  Storage    │
                    │   Broker    │      │ (S3/Local)  │
                    └─────────────┘      └─────────────┘
```

## Quick Start (One-Click)

### Prerequisites

1. **Python 3.10+** - [Download Python](https://www.python.org/downloads/)
2. **Node.js v20** (for n8n) - [Download Node.js](https://nodejs.org/)
   - n8n requires Node.js v18, v20, or v22

### Run Everything

Simply double-click or run from command prompt:

```cmd
cd ai-ml-workflow-automation
start-all.bat
```

**That's it!** The batch file will automatically:

- ✅ Install and start Redis (if not already installed)
- ✅ Create Python virtual environment
- ✅ Install all Python dependencies
- ✅ Start FastAPI backend API
- ✅ Start Celery worker for background jobs
- ✅ Start Flower monitoring dashboard
- ✅ Start n8n workflow automation
- ✅ Start Frontend (if configured)

### Startup Options

```cmd
REM Start all services (default)
start-all.bat

REM Start only backend (no n8n/frontend)
start-all.bat --backend-only

REM Skip n8n
start-all.bat --no-n8n

REM Skip frontend
start-all.bat --no-frontend

REM Show help
start-all.bat --help
```

### Stop All Services

```cmd
stop-all.bat
```

### Manual Setup (Alternative)

If you prefer manual control:

```cmd
REM Create virtual environment
cd backend
python -m venv venv
venv\Scripts\activate.bat

REM Install dependencies
pip install -r requirements.txt

REM Start Redis (in separate terminal)
C:\Redis\redis-server.exe

REM Start API (in separate terminal)
uvicorn app_v2:app --reload --port 8000

REM Start Celery worker (in separate terminal)
celery -A tasks worker --loglevel=info --pool=solo
```

# Start API (in separate terminal)

uvicorn app_v2:app --reload --port 8000

# Start Celery worker (in separate terminal)

celery -A tasks worker --loglevel=info --pool=solo

````

## Configuration

### Environment Variables

| Variable         | Description                | Default                    |
| ---------------- | -------------------------- | -------------------------- |
| `API_KEY`        | API key for authentication | Required                   |
| `JWT_SECRET_KEY` | JWT signing secret         | Required                   |
| `STORAGE_TYPE`   | `local`, `s3`, or `azure`  | `local`                    |
| `REDIS_URL`      | Redis connection URL       | `redis://localhost:6379/0` |

See `.env.example` for all options.

## API Endpoints

### Authentication

```bash
# Login (get JWT token)
curl -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "secret"}'

# Use token in requests
curl -H "Authorization: Bearer <token>" http://localhost:8000/api/sessions

# Or use API key
curl -H "X-API-Key: your-api-key" http://localhost:8000/api/sessions
````

### ML Pipeline

```bash
# 1. Upload dataset (with validation)
curl -X POST http://localhost:8000/api/upload \
  -F "file=@data.csv" \
  -F "validate=true"

# 2. Exploratory Data Analysis
curl http://localhost:8000/api/eda/{session_id}

# 3. Get preprocessing recommendations
curl http://localhost:8000/api/preprocess-recommend/{session_id}

# 4. Apply preprocessing
curl -X POST http://localhost:8000/api/preprocess \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123", "target_column": "target"}'

# 5. Model selection
curl http://localhost:8000/api/model-select/{session_id}

# 6. Train model (synchronous)
curl -X POST http://localhost:8000/api/train \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123"}'

# 6b. Train model (background job)
curl -X POST http://localhost:8000/api/train \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123", "use_background": true}'

# 7. Check task status
curl http://localhost:8000/api/task/{task_id}

# 8. Evaluate model
curl http://localhost:8000/api/evaluate/{session_id}

# 9. Generate explanations
curl -X POST http://localhost:8000/api/explain \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123", "method": "shap"}'

# 10. Generate deployment artifacts
curl http://localhost:8000/api/deploy/{session_id}
```

## n8n Workflow Integration

### Connecting n8n to API

1. In n8n, use **HTTP Request** nodes
2. Base URL: `http://localhost:8000`
3. Add authentication header if enabled

### Sample Workflow

```
[Upload] → [EDA] → [Preprocess] → [Train] → [Evaluate] → [Deploy]
```

Each node passes `session_id` to the next using expressions:

```
{{ $('Upload').item.json.session_id }}
```

## Monitoring

### Celery Flower Dashboard

Access at: http://localhost:5555

Shows:

- Active workers
- Task queue status
- Task history and results

### Health Check

```bash
curl http://localhost:8000/health
```

## Project Structure

```
ai-ml-workflow-automation/
├── start-all.bat           # Master startup script (runs everything)
├── stop-all.bat            # Stop all services
├── backend/
│   ├── app_v2.py           # Production API
│   ├── config.py           # Settings management
│   ├── auth.py             # JWT/API key authentication
│   ├── validators.py       # Input validation
│   ├── storage.py          # Artifact storage
│   ├── tasks.py            # Celery background tasks
│   ├── requirements.txt    # Python dependencies
│   ├── .env                # Environment config
│   ├── artifacts/          # Model artifacts storage
│   ├── session_data/       # Session files
│   └── venv/               # Virtual environment (auto-created)
├── frontend/               # Frontend app (React/Vue/Next.js)
├── n8n/                    # n8n workflows
└── infra/                  # Infrastructure configs
```

## Security Considerations

1. **Change default secrets** in `.env`
2. **Use HTTPS** in production (behind reverse proxy)
3. **Rotate API keys** regularly
4. **Limit CORS origins** to your frontend domains
5. **Enable rate limiting** (add slowapi or similar)

## Scaling

### Running Multiple Workers

```powershell
# Start multiple Celery workers
celery -A tasks worker --loglevel=info --concurrency=4

# Or run multiple worker processes
Start-Process powershell -ArgumentList "celery -A tasks worker --loglevel=info"
Start-Process powershell -ArgumentList "celery -A tasks worker --loglevel=info"
```

### Using External Services

- **Redis**: Use Redis Cluster or AWS ElastiCache
- **Storage**: Use S3 for model artifacts
- **Database**: Add PostgreSQL for user management

## Troubleshooting

### Celery not processing tasks

```powershell
# Check if Redis is running
redis-cli ping
# Should return: PONG

# Check if Celery worker is running
Get-Process | Where-Object { $_.ProcessName -eq "python" }

# Restart Celery worker
.\start-app.ps1 -Stop
.\start-app.ps1
```

### Redis not found

```powershell
# Install Redis
winget install Redis.Redis

# Or download from:
# https://github.com/microsoftarchive/redis/releases
```

### Session not found

Sessions are stored in `session_data/`. Make sure the directory exists and has proper permissions.

### Port already in use

```powershell
# Check what's using port 8000
netstat -ano | findstr :8000

# Kill the process (replace PID with actual process ID)
taskkill /PID <pid> /F

# Or use a different port
.\start-app.ps1 -ApiPort 3000
```

### Import errors

Make sure your virtual environment is activated:

```powershell
.\venv\Scripts\Activate.ps1
```

### Script execution policy error

```powershell
# Allow script execution (run as Administrator)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## License

MIT License
