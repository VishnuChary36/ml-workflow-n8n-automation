@echo off
REM ============================================
REM AI/ML Workflow Automation - Stop All Services
REM ============================================

title Stopping All Services

echo.
echo =============================================
echo   Stopping All Services...
echo =============================================
echo.

REM Stop Redis
echo [*] Stopping Redis...
taskkill /F /IM redis-server.exe 2>nul
if %ERRORLEVEL%==0 (
    echo     [OK] Redis stopped
) else (
    echo     [SKIP] Redis was not running
)

REM Stop Python processes (API, Celery, Flower)
echo [*] Stopping Python services (API, Celery, Flower)...
taskkill /F /FI "WINDOWTITLE eq ML-API*" 2>nul
taskkill /F /FI "WINDOWTITLE eq ML-Celery*" 2>nul
taskkill /F /FI "WINDOWTITLE eq ML-Flower*" 2>nul

REM Stop n8n
echo [*] Stopping n8n...
taskkill /F /FI "WINDOWTITLE eq n8n*" 2>nul

REM Stop Frontend
echo [*] Stopping Frontend...
taskkill /F /FI "WINDOWTITLE eq Frontend*" 2>nul

REM Kill any remaining processes on the ports
echo [*] Cleaning up ports...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8000 ^| findstr LISTENING') do (
    taskkill /F /PID %%a 2>nul
)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :5555 ^| findstr LISTENING') do (
    taskkill /F /PID %%a 2>nul
)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :5678 ^| findstr LISTENING') do (
    taskkill /F /PID %%a 2>nul
)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :3000 ^| findstr LISTENING') do (
    taskkill /F /PID %%a 2>nul
)

echo.
echo =============================================
echo   All Services Stopped!
echo =============================================
echo.

pause
