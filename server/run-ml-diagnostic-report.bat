@echo off
setlocal

rem This script may be launched from any working directory.
set "SERVER_DIRECTORY=%~dp0"

"%SERVER_DIRECTORY%.venv\Scripts\python.exe" "%SERVER_DIRECTORY%src\terentiy_server\diagnostic_report.py" ^
  --config "%SERVER_DIRECTORY%config\server.toml" ^
  --features-csv "%SERVER_DIRECTORY%var\ml-rule-features.csv"

exit /b %ERRORLEVEL%
