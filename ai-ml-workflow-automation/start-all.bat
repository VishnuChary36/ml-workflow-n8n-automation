@echo off
REM ============================================
REM AI/ML Workflow Automation - Master Startup
REM Runs: Backend + n8n + Frontend
REM ============================================

title AI/ML Workflow Automation - Startup

setlocal EnableDelayedExpansion

REM Colors using escape sequences (Windows 10+)
set "GREEN=[92m"
set "YELLOW=[93m"
set "RED=[91m"
set "CYAN=[96m"
set "RESET=[0m"

REM Get the directory where this script is located
set "ROOT_DIR=%~dp0"
cd /d "%ROOT_DIR%"

echo.
echo %CYAN%=============================================%RESET%
echo %CYAN%  AI/ML Workflow Automation - Master Startup%RESET%
echo %CYAN%=============================================%RESET%
echo.

REM ============================================
REM CONFIGURATION - Edit these paths as needed
REM ============================================
set "BACKEND_DIR=%ROOT_DIR%backend"
set "FRONTEND_DIR=%ROOT_DIR%frontend"
set "N8N_DIR=%ROOT_DIR%n8n"

set "API_PORT=8000"
set "FLOWER_PORT=5555"
set "N8N_PORT=5678"
set "FRONTEND_PORT=3000"

REM Redis path (installed by start-app.ps1)
set "REDIS_EXE=C:\Redis\redis-server.exe"

REM ============================================
REM Check what services to start
REM ============================================
set "START_BACKEND=1"
set "START_N8N=1"
set "START_FRONTEND=1"

if "%1"=="--backend-only" (
    set "START_N8N=0"
    set "START_FRONTEND=0"
)
if "%1"=="--no-n8n" set "START_N8N=0"
if "%1"=="--no-frontend" set "START_FRONTEND=0"
if "%1"=="--help" goto :show_help

REM ============================================
REM 1. START REDIS
REM ============================================
echo %YELLOW%[1/5] Starting Redis...%RESET%

tasklist /FI "IMAGENAME eq redis-server.exe" 2>NUL | find /I /N "redis-server.exe">NUL
if "%ERRORLEVEL%"=="0" (
    echo %GREEN%  [OK] Redis is already running%RESET%
) else (
    if exist "%REDIS_EXE%" (
        start /MIN "Redis" "%REDIS_EXE%"
        timeout /t 2 >nul
        echo %GREEN%  [OK] Redis started%RESET%
    ) else (
        echo %RED%  [ERROR] Redis not found at %REDIS_EXE%%RESET%
        echo %YELLOW%  Installing Redis...%RESET%
        
        REM Download Redis
        powershell -Command "Invoke-WebRequest -Uri 'https://github.com/microsoftarchive/redis/releases/download/win-3.0.504/Redis-x64-3.0.504.zip' -OutFile '%TEMP%\redis.zip'; Expand-Archive -Path '%TEMP%\redis.zip' -DestinationPath 'C:\Redis' -Force"
        
        if exist "C:\Redis\redis-server.exe" (
            start /MIN "Redis" "C:\Redis\redis-server.exe"
            timeout /t 2 >nul
            echo %GREEN%  [OK] Redis installed and started%RESET%
        ) else (
            echo %RED%  [ERROR] Failed to install Redis%RESET%
        )
    )
)

REM ============================================
REM 2. START BACKEND (FastAPI)
REM ============================================
if "%START_BACKEND%"=="1" (
    echo %YELLOW%[2/5] Starting Backend API...%RESET%
    
    cd /d "%BACKEND_DIR%"
    
    REM Check if venv exists
    if not exist "venv\Scripts\activate.bat" (
        echo   Creating virtual environment...
        python -m venv venv
    )
    
    REM Start API in new window
    start "ML-API" cmd /k "cd /d %BACKEND_DIR% && venv\Scripts\activate.bat && pip install -r requirements.txt -q && uvicorn app_v2:app --host 0.0.0.0 --port %API_PORT% --reload"
    
    timeout /t 3 >nul
    echo %GREEN%  [OK] Backend API starting on http://localhost:%API_PORT%%RESET%
    echo %CYAN%       API Docs: http://localhost:%API_PORT%/docs%RESET%
)

REM ============================================
REM 3. START CELERY WORKER
REM ============================================
if "%START_BACKEND%"=="1" (
    echo %YELLOW%[3/5] Starting Celery Worker...%RESET%
    
    start "ML-Celery" cmd /k "cd /d %BACKEND_DIR% && venv\Scripts\activate.bat && celery -A tasks worker --loglevel=info --pool=solo"
    
    timeout /t 2 >nul
    echo %GREEN%  [OK] Celery worker started%RESET%
    
    REM Start Flower
    start "ML-Flower" cmd /k "cd /d %BACKEND_DIR% && venv\Scripts\activate.bat && celery -A tasks flower --port=%FLOWER_PORT%"
    
    echo %GREEN%  [OK] Flower dashboard on http://localhost:%FLOWER_PORT%%RESET%
)

REM ============================================
REM 4. START N8N
REM ============================================
if "%START_N8N%"=="1" (
    echo %YELLOW%[4/5] Starting n8n...%RESET%
    
    REM Check Node.js version
    for /f "tokens=1,2 delims=v." %%a in ('node --version 2^>nul') do set "NODE_MAJOR=%%b"
    
    if defined NODE_MAJOR (
        if !NODE_MAJOR! LEQ 22 (
            REM Node version is compatible
            where n8n >nul 2>&1
            if !ERRORLEVEL! EQU 0 (
                start "n8n" cmd /k "n8n start"
                echo %GREEN%  [OK] n8n starting on http://localhost:%N8N_PORT%%RESET%
            ) else (
                echo %YELLOW%  Installing n8n...%RESET%
                call npm install -g n8n
                start "n8n" cmd /k "n8n start"
                echo %GREEN%  [OK] n8n installed and starting%RESET%
            )
        ) else (
            echo %RED%  [WARNING] Node.js v%NODE_MAJOR% is not supported by n8n%RESET%
            echo %YELLOW%  n8n requires Node.js v18, v20, or v22%RESET%
            echo.
            echo %CYAN%  Options to fix:%RESET%
            echo     1. Install nvm-windows: https://github.com/coreybutler/nvm-windows/releases
            echo        Then run: nvm install 20 ^&^& nvm use 20
            echo.
            echo     2. Or run n8n via Podman:
            echo        podman run -d --name n8n -p 5678:5678 docker.io/n8nio/n8n
            echo.
            set "START_N8N=0"
        )
    ) else (
        echo %RED%  [ERROR] Node.js not found. Please install Node.js v20%RESET%
        set "START_N8N=0"
    )
)

REM ============================================
REM 5. START FRONTEND
REM ============================================
if "%START_FRONTEND%"=="1" (
    echo %YELLOW%[5/5] Starting Frontend...%RESET%
    
    if exist "%FRONTEND_DIR%\package.json" (
        start "Frontend" cmd /k "cd /d %FRONTEND_DIR% && npm install && npm run dev"
        echo %GREEN%  [OK] Frontend starting on http://localhost:%FRONTEND_PORT%%RESET%
    ) else (
        echo %YELLOW%  [SKIP] Frontend not set up yet (no package.json found)%RESET%
        echo %CYAN%       To add a frontend, create a React/Vue/Next.js app in:%RESET%
        echo %CYAN%       %FRONTEND_DIR%%RESET%
    )
)

REM ============================================
REM SUMMARY
REM ============================================
echo.
echo %GREEN%=============================================%RESET%
echo %GREEN%  All Services Started!%RESET%
echo %GREEN%=============================================%RESET%
echo.
echo   Services:
echo   -----------------------------------------
echo   Backend API:    http://localhost:%API_PORT%
echo   API Docs:       http://localhost:%API_PORT%/docs
echo   Flower:         http://localhost:%FLOWER_PORT%
if "%START_N8N%"=="1" echo   n8n:            http://localhost:%N8N_PORT%
if "%START_FRONTEND%"=="1" if exist "%FRONTEND_DIR%\package.json" echo   Frontend:       http://localhost:%FRONTEND_PORT%
echo.
echo   To stop all services, close the terminal windows
echo   or run: stop-all.bat
echo.
echo %CYAN%=============================================%RESET%

REM Open browser
set /p "OPEN_BROWSER=Open API docs in browser? (y/n): "
if /i "%OPEN_BROWSER%"=="y" (
    start "" "http://localhost:%API_PORT%/docs"
)

echo.
echo Press any key to exit this window (services will keep running)...
pause >nul
exit /b 0

:show_help
echo.
echo Usage: start-all.bat [options]
echo.
echo Options:
echo   --backend-only   Start only backend services (no n8n/frontend)
echo   --no-n8n         Skip n8n
echo   --no-frontend    Skip frontend
echo   --help           Show this help
echo.
exit /b 0
