@echo off
setlocal

rem This script may be launched from any working directory.
set "SCORE_DIRECTORY=%~dp0"
for %%I in ("%SCORE_DIRECTORY%..") do set "REPOSITORY_DIRECTORY=%%~fI"

if /i "%~1" == "--help" (
  "%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%person-detect\runner.py" --help
  exit /b %ERRORLEVEL%
)

set "RUN_OUTPUT_FILE=%TEMP%\terentiy-person-detect-run-%RANDOM%-%RANDOM%.txt"

"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%person-detect\runner.py" ^
  --config "%SCORE_DIRECTORY%person-detect\config\V1\score.toml" ^
  --clip-set "%SCORE_DIRECTORY%person-detect\config\V1\h1_presence_v1.txt" %* > "%RUN_OUTPUT_FILE%"
set "RUNNER_EXIT_CODE=%ERRORLEVEL%"
type "%RUN_OUTPUT_FILE%"

if not "%RUNNER_EXIT_CODE%" == "0" (
  del /q "%RUN_OUTPUT_FILE%"
  exit /b %RUNNER_EXIT_CODE%
)

set /p "RUN_DIRECTORY=" < "%RUN_OUTPUT_FILE%"
del /q "%RUN_OUTPUT_FILE%"
if not defined RUN_DIRECTORY (
  echo Runner did not return a run directory.
  exit /b 1
)

"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%person-detect\scorer.py" ^
  --run "%RUN_DIRECTORY%"

exit /b %ERRORLEVEL%
