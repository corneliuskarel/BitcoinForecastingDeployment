@echo off
echo Installing required libraries from pg.py...
echo.

REM Try different Python commands
where python >nul 2>&1
if %ERRORLEVEL% == 0 (
    echo Using 'python' command...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    goto :end
)

where py >nul 2>&1
if %ERRORLEVEL% == 0 (
    echo Using 'py' command...
    py -m pip install --upgrade pip
    py -m pip install -r requirements.txt
    goto :end
)

where python3 >nul 2>&1
if %ERRORLEVEL% == 0 (
    echo Using 'python3' command...
    python3 -m pip install --upgrade pip
    python3 -m pip install -r requirements.txt
    goto :end
)

echo ERROR: Python not found!
echo Please install Python or add it to your PATH
echo.
echo You can manually install by running:
echo   pip install -r requirements.txt
pause
:end

