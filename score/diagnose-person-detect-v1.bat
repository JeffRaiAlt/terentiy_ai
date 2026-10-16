@echo off
setlocal
if "%~1"=="" (
  echo Usage: diagnose-person-detect-v1.bat CLIP_ID [RUN_DIRECTORY] [MAX_FRAMES]
  exit /b 1
)
set "SCORE_DIRECTORY=%~dp0"
for %%I in ("%SCORE_DIRECTORY%..") do set "REPOSITORY_DIRECTORY=%%~fI"
set "CLIP_ID=%~1"
set "RUN_DIRECTORY=%~2"
if not defined RUN_DIRECTORY (
  for /f "delims=" %%I in ('dir /b /ad /o-d "%SCORE_DIRECTORY%person-detect\runs"') do if not defined RUN_DIRECTORY set "RUN_DIRECTORY=%SCORE_DIRECTORY%person-detect\runs\%%I"
)
set "MAX_FRAMES=%~3"
if not defined MAX_FRAMES set "MAX_FRAMES=50"
"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%person-detect\diagnose.py" --run "%RUN_DIRECTORY%" --clip-id "%CLIP_ID%" --max-frames %MAX_FRAMES%
