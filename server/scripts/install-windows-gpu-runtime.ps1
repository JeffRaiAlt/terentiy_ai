<#
.SYNOPSIS
Installs locally downloaded CUDA 13, cuDNN 9 and MSVC runtime for the server ML worker.

.DESCRIPTION
Run PowerShell as Administrator. This script never downloads executables: pass files
downloaded from NVIDIA and Microsoft yourself. It installs CUDA and the MSVC
redistributable silently, expands the cuDNN ZIP under Program Files, and adds
the CUDA/cuDNN bin folders to the machine PATH.

.EXAMPLE
.\scripts\install-windows-gpu-runtime.ps1 `
  -CudaInstaller C:\Users\me\Downloads\cuda_13.x_windows_network.exe `
  -CudnnArchive C:\Users\me\Downloads\cudnn-windows-x86_64-9.x.x.x_cuda13-archive.zip `
  -VcRedistInstaller C:\Users\me\Downloads\vc_redist.x64.exe
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })] [string] $CudaInstaller,
    [Parameter(Mandatory)] [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })] [string] $CudnnArchive,
    [Parameter(Mandatory)] [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })] [string] $VcRedistInstaller,
    [ValidatePattern('^13\.')] [string] $CudaVersion = '13.0',
    [ValidatePattern('^9\.')] [string] $CudnnVersion = '9.0'
)

$ErrorActionPreference = 'Stop'

function Assert-Administrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Run this script from an elevated PowerShell window (Run as Administrator).'
    }
}

function Invoke-Installer([string] $Path, [string[]] $Arguments, [string] $Name) {
    Write-Host "Installing $Name..."
    $process = Start-Process -FilePath $Path -ArgumentList $Arguments -Wait -PassThru
    if ($process.ExitCode -notin 0, 3010) {
        throw "$Name installer failed with exit code $($process.ExitCode)."
    }
    if ($process.ExitCode -eq 3010) { Write-Warning "$Name requests a reboot." }
}

function Add-MachinePath([string] $Entry) {
    $current = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $parts = @($current -split ';' | Where-Object { $_ })
    if ($parts -notcontains $Entry) {
        [Environment]::SetEnvironmentVariable('Path', ($parts + $Entry) -join ';', 'Machine')
        Write-Host "Added to machine PATH: $Entry"
    }
    if (($env:Path -split ';') -notcontains $Entry) { $env:Path += ";$Entry" }
}

Assert-Administrator
Invoke-Installer $VcRedistInstaller @('/install', '/quiet', '/norestart') 'Microsoft Visual C++ Redistributable x64'
Invoke-Installer $CudaInstaller @('-s') "CUDA Toolkit $CudaVersion"

$cudaBin = Join-Path "${env:ProgramFiles}\NVIDIA GPU Computing Toolkit\CUDA" "v$CudaVersion\bin"
if (-not (Test-Path -LiteralPath $cudaBin -PathType Container)) {
    throw "CUDA bin directory was not found: $cudaBin. Set -CudaVersion to the downloaded toolkit version."
}
if (-not (Get-ChildItem -LiteralPath $cudaBin -Filter 'cublasLt64_13.dll' -File -ErrorAction SilentlyContinue)) {
    throw "CUDA 13 runtime DLL cublasLt64_13.dll was not found in $cudaBin."
}

$temporaryDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ("terentiy-cudnn-" + [guid]::NewGuid())
try {
    Expand-Archive -LiteralPath $CudnnArchive -DestinationPath $temporaryDirectory -Force
    $cudnnBin = Get-ChildItem -LiteralPath $temporaryDirectory -Recurse -Directory -Filter bin |
        Where-Object { Get-ChildItem -LiteralPath $_.FullName -Filter 'cudnn*.dll' -File -ErrorAction SilentlyContinue } |
        Select-Object -First 1
    if ($null -eq $cudnnBin) { throw 'The cuDNN ZIP does not contain bin\cudnn*.dll.' }
    $archiveRoot = Split-Path -Parent $cudnnBin.FullName
    $targetRoot = Join-Path "${env:ProgramFiles}\NVIDIA\CUDNN" "v$CudnnVersion"
    foreach ($directory in @('bin', 'include', 'lib\x64')) {
        $source = Join-Path $archiveRoot $directory
        if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw "cuDNN ZIP misses $directory." }
        $target = Join-Path $targetRoot $directory
        New-Item -ItemType Directory -Path $target -Force | Out-Null
        Get-ChildItem -LiteralPath $source -Force | Copy-Item -Destination $target -Recurse -Force
    }
    $installedCudnnBin = Join-Path $targetRoot 'bin'
    if (-not (Get-ChildItem -LiteralPath $installedCudnnBin -Filter 'cudnn*.dll' -File -ErrorAction SilentlyContinue)) {
        throw "cuDNN DLLs were not installed to $installedCudnnBin."
    }
    Add-MachinePath $cudaBin
    Add-MachinePath $installedCudnnBin
}
finally {
    if (Test-Path -LiteralPath $temporaryDirectory) { Remove-Item -LiteralPath $temporaryDirectory -Recurse -Force }
}

Write-Host "Installation completed. Close all terminals, open a new one, then run scripts\verify-windows-gpu-runtime.ps1."
