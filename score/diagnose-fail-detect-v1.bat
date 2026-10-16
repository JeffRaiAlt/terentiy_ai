@echo off
setlocal
if "%~1"=="" (
  echo Usage: diagnose-fail-detect-v1.bat CLIP_ID [RUN_DIRECTORY] [RADIUS]
  exit /b 1
)
set "SCORE_DIRECTORY=%~dp0"
for %%I in ("%SCORE_DIRECTORY%..") do set "REPOSITORY_DIRECTORY=%%~fI"
set "CLIP_ID=%~1"
set "RUN_DIRECTORY=%~2"
if not defined RUN_DIRECTORY (
  for /f "delims=" %%I in ('dir /b /ad /o-d "%SCORE_DIRECTORY%fail-detect\runs"') do if not defined RUN_DIRECTORY set "RUN_DIRECTORY=%SCORE_DIRECTORY%fail-detect\runs\%%I"
)
set "RADIUS=%~3"
if not defined RADIUS set "RADIUS=30"
"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%fail-detect\diagnose.py" --run "%RUN_DIRECTORY%" --clip-id "%CLIP_ID%" --radius %RADIUS%
