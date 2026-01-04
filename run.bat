@echo off
echo Starting Retinal Disease Detection...

:: Start backend server
start cmd /k "python -m uvicorn backend.app:app --reload"

:: Wait a bit for backend to boot
timeout /t 5 >nul

:: Start frontend server
start cmd /k "cd frontend && python -m http.server 5500"

echo All services started!
echo Open http://127.0.0.1:5500/index.html in your browser.
pause
