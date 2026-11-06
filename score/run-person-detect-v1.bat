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
set "TORCH_LIB=%REPOSITORY_DIRECTORY%\server\.venv\Lib\site-packages\torch\lib"
set "CUDA_RUNTIME_BIN=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
set "CUDNN_RUNTIME_BIN=%ProgramFiles%\NVIDIA\CUDNN\v9.27\bin\13.4\x64"

if not exist "%TORCH_LIB%\cudnn_cnn64_9.dll" (
  echo [person-detect] PyTorch CUDA runtime DLL was not found: "%TORCH_LIB%\cudnn_cnn64_9.dll"
  exit /b 1
)
if not exist "%CUDA_RUNTIME_BIN%\cudart64_13.dll" (
  echo [person-detect] CUDA runtime DLL was not found: "%CUDA_RUNTIME_BIN%\cudart64_13.dll"
  exit /b 1
)
if not exist "%CUDNN_RUNTIME_BIN%\cudnn64_9.dll" (
  echo [person-detect] cuDNN runtime DLL was not found: "%CUDNN_RUNTIME_BIN%\cudnn64_9.dll"
  exit /b 1
)
set "PATH=%TORCH_LIB%;%CUDA_RUNTIME_BIN%;%CUDNN_RUNTIME_BIN%;%PATH%"

"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%person-detect\runner.py" ^
  --config "%SCORE_DIRECTORY%person-detect\config\V1\score.toml" ^
  --clip-set "%SCORE_DIRECTORY%person-detect\config\V1\h1_presence_v1.txt" --run-path-file "%RUN_OUTPUT_FILE%" %*
set "RUNNER_EXIT_CODE=%ERRORLEVEL%"
if not "%RUNNER_EXIT_CODE%" == "0" (
  if exist "%RUN_OUTPUT_FILE%" del /q "%RUN_OUTPUT_FILE%"
  exit /b %RUNNER_EXIT_CODE%
)

set "RUN_DIRECTORY="
if exist "%RUN_OUTPUT_FILE%" set /p "RUN_DIRECTORY=" < "%RUN_OUTPUT_FILE%"
if not defined RUN_DIRECTORY (
  echo Runner did not return a run directory.
  exit /b 1
)
del /q "%RUN_OUTPUT_FILE%"
if not exist "%RUN_DIRECTORY%\run.json" (
  echo [person-detect] Completed run metadata was not found: "%RUN_DIRECTORY%\run.json"
  exit /b 1
)

"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%person-detect\scorer.py" ^
  --run "%RUN_DIRECTORY%"

exit /b %ERRORLEVEL%
