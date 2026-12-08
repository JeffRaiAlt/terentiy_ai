@echo off
setlocal
set "EXTRACTOR_PYTHON=%~dp0..\server\.venv\Scripts\python.exe"
if not exist "%EXTRACTOR_PYTHON%" (
    echo Server Python environment not found: "%EXTRACTOR_PYTHON%" 1>&2
    exit /b 1
)
"%EXTRACTOR_PYTHON%" "%~dp0src\dataset\clip_dataset.py" %*
exit /b %ERRORLEVEL%
