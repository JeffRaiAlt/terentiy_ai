@echo off
setlocal

set "SCORE_DIRECTORY=%~dp0"
for %%I in ("%SCORE_DIRECTORY%..") do set "REPOSITORY_DIRECTORY=%%~fI"
set "RUN_OUTPUT_FILE=%TEMP%\terentiy-fail-detect-run-%RANDOM%-%RANDOM%.txt"
set "TORCH_LIB=%REPOSITORY_DIRECTORY%\server\.venv\Lib\site-packages\torch\lib"
set "CUDA_RUNTIME_BIN=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
set "CUDNN_RUNTIME_BIN=%ProgramFiles%\NVIDIA\CUDNN\v9.27\bin\13.4\x64"
set "RUN_STARTED_AT=%TIME: =0%"
set /a RUN_STARTED_CENTISECONDS=(1%RUN_STARTED_AT:~0,2%-100)*360000 + (1%RUN_STARTED_AT:~3,2%-100)*6000 + (1%RUN_STARTED_AT:~6,2%-100)*100 + (1%RUN_STARTED_AT:~9,2%-100)

if not exist "%TORCH_LIB%\cudnn_cnn64_9.dll" (
  echo [fail-detect] PyTorch CUDA runtime DLL was not found: "%TORCH_LIB%\cudnn_cnn64_9.dll"
  exit /b 1
)
if not exist "%CUDA_RUNTIME_BIN%\cudart64_13.dll" (
  echo [fail-detect] CUDA runtime DLL was not found: "%CUDA_RUNTIME_BIN%\cudart64_13.dll"
  exit /b 1
)
if not exist "%CUDNN_RUNTIME_BIN%\cudnn64_9.dll" (
  echo [fail-detect] cuDNN runtime DLL was not found: "%CUDNN_RUNTIME_BIN%\cudnn64_9.dll"
  exit /b 1
)
rem PyTorch ships a matched cuDNN set. It must precede the system cuDNN DLLs;
rem otherwise Windows can mix two cuDNN builds in one process.
set "PATH=%TORCH_LIB%;%CUDA_RUNTIME_BIN%;%CUDNN_RUNTIME_BIN%;%PATH%"

"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%fail-detect\runner.py" ^
  --config "%SCORE_DIRECTORY%fail-detect\config\V1\score.toml" ^
  --clip-set "%SCORE_DIRECTORY%fail-detect\config\V1\h1_fall_v1.txt" --run-path-file "%RUN_OUTPUT_FILE%" %*
set "RUNNER_EXIT_CODE=%ERRORLEVEL%"
if not "%RUNNER_EXIT_CODE%" == "0" (
  if exist "%RUN_OUTPUT_FILE%" del /q "%RUN_OUTPUT_FILE%"
  call :print_elapsed_time
  exit /b %RUNNER_EXIT_CODE%
)
set "RUN_DIRECTORY="
if exist "%RUN_OUTPUT_FILE%" set /p "RUN_DIRECTORY=" < "%RUN_OUTPUT_FILE%"
if not defined RUN_DIRECTORY (
  echo [fail-detect] Runner did not write a completed run directory.
  call :print_elapsed_time
  exit /b 1
)
del /q "%RUN_OUTPUT_FILE%"
if not exist "%RUN_DIRECTORY%\run.json" (
  echo [fail-detect] Completed run metadata was not found: "%RUN_DIRECTORY%\run.json"
  call :print_elapsed_time
  exit /b 1
)
"%REPOSITORY_DIRECTORY%\server\.venv\Scripts\python.exe" "%SCORE_DIRECTORY%fail-detect\scorer.py" --run "%RUN_DIRECTORY%"
set "SCORER_EXIT_CODE=%ERRORLEVEL%"
call :print_elapsed_time
exit /b %SCORER_EXIT_CODE%

:print_elapsed_time
set "RUN_FINISHED_AT=%TIME: =0%"
set /a RUN_FINISHED_CENTISECONDS=(1%RUN_FINISHED_AT:~0,2%-100)*360000 + (1%RUN_FINISHED_AT:~3,2%-100)*6000 + (1%RUN_FINISHED_AT:~6,2%-100)*100 + (1%RUN_FINISHED_AT:~9,2%-100)
set /a RUN_ELAPSED_CENTISECONDS=RUN_FINISHED_CENTISECONDS-RUN_STARTED_CENTISECONDS
if %RUN_ELAPSED_CENTISECONDS% lss 0 set /a RUN_ELAPSED_CENTISECONDS+=8640000
set /a RUN_ELAPSED_HOURS=RUN_ELAPSED_CENTISECONDS/360000
set /a RUN_ELAPSED_MINUTES=(RUN_ELAPSED_CENTISECONDS%%360000)/6000
set /a RUN_ELAPSED_SECONDS=(RUN_ELAPSED_CENTISECONDS%%6000)/100
echo [fail-detect] Total elapsed time: %RUN_ELAPSED_HOURS% h %RUN_ELAPSED_MINUTES% min %RUN_ELAPSED_SECONDS% sec
exit /b 0
