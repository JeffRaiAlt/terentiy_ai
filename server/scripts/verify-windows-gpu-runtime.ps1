<#
.SYNOPSIS
Verifies that this repository's server venv can create an ONNX Runtime CUDA session.

.EXAMPLE
.\scripts\verify-windows-gpu-runtime.ps1
#>
[CmdletBinding()]
param(
    [ValidatePattern('^13\.')] [string] $CudaVersion = '13.0',
    [ValidatePattern('^9\.')] [string] $CudnnVersion = '9.0'
)

$ErrorActionPreference = 'Stop'
$serverDirectory = Split-Path -Parent $PSScriptRoot
$python = Join-Path $serverDirectory '.venv\Scripts\python.exe'
$cudaBin = Join-Path "${env:ProgramFiles}\NVIDIA GPU Computing Toolkit\CUDA" "v$CudaVersion\bin"
$cudnnBin = Join-Path "${env:ProgramFiles}\NVIDIA\CUDNN" "v$CudnnVersion\bin"
foreach ($directory in @($cudaBin, $cudnnBin)) {
    if (-not (Test-Path -LiteralPath $directory -PathType Container)) { throw "Missing runtime directory: $directory" }
    if (($env:Path -split ';') -notcontains $directory) { $env:Path += ";$directory" }
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Server Python was not found: $python" }

& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed.' }
$code = @'
import onnxruntime as ort
from pathlib import Path
from terentiy_server.config.settings import ServerSettings
from terentiy_server.ml.providers import OnnxRtmdetPersonDetector

settings = ServerSettings.from_file(Path("config/server.toml"))
detector = OnnxRtmdetPersonDetector(settings.ml.person, "cuda:0")
providers = detector.session.get_providers()
print("available:", ort.get_available_providers())
print("session:", providers)
if providers[0] != "CUDAExecutionProvider":
    raise SystemExit("CUDAExecutionProvider was not selected")
print("OK: RTMDet session uses CUDAExecutionProvider")
'@
Push-Location $serverDirectory
try {
    # PowerShell's native-command argument handling strips double quotes embedded
    # in a variable passed to `python -c`. Encode the snippet to preserve it.
    $encodedCode = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($code))
    $runner = "import base64; exec(compile(base64.b64decode('$encodedCode'), '<gpu-runtime-check>', 'exec'))"
    & $python -c $runner
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally { Pop-Location }
