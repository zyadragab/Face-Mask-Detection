@echo off
cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo Virtual environment not found.
    echo Create it with: python -m venv venv
    echo Then activate it and install requirements from README.md.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat

echo Starting the Face Mask Detection backend on http://127.0.0.1:8000  (API docs: /docs)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

pause
