@echo off
setlocal

cd /d "%~dp0"

set "PY_EXE="
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    set "PY_EXE=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
    set "PY_EXE=venv\Scripts\python.exe"
) else if exist "C:\Anaconda\python.exe" (
    set "PY_EXE=C:\Anaconda\python.exe"
) else (
    set "PY_EXE=python"
)

echo using python: %PY_EXE%

set "INPUT_PATH=%~1"

echo.
if "%INPUT_PATH%"=="" (
    echo running integrated test pipeline on random validation samples ...
    "%PY_EXE%" scripts\integrated_test_pipeline.py --output-dir outputs\integrated_pipeline
) else (
    echo running integrated test pipeline on %INPUT_PATH% ...
    "%PY_EXE%" scripts\integrated_test_pipeline.py --input "%INPUT_PATH%" --output-dir outputs\integrated_pipeline
)
if errorlevel 1 (
    echo [error] integrated_test_pipeline.py failed
    exit /b 1
)

echo.
echo running individual unseen bird test on random unseen validation samples ...
"%PY_EXE%" scripts\individual_bird_test.py --mode both --output-dir outputs\individual_test
if errorlevel 1 (
    echo [error] individual_bird_test.py failed
    exit /b 1
)

echo.
echo all pipeline checks completed successfully.
endlocal
