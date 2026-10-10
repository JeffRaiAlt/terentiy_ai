# Windows GPU runtime for the ML worker

Download these three x64 Windows artifacts yourself, then run the installation
script in an elevated PowerShell window:

1. CUDA Toolkit **13.x** full or network installer;
2. cuDNN **9.x for CUDA 13** ZIP archive (`cudnn-windows-x86_64-...cuda13-archive.zip`);
3. Microsoft Visual C++ Redistributable x64 (`vc_redist.x64.exe`).

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\install-windows-gpu-runtime.ps1 `
  -CudaInstaller C:\Users\you\Downloads\cuda_13.x_windows_network.exe `
  -CudnnArchive C:\Users\you\Downloads\cudnn-windows-x86_64-9.x_cuda13-archive.zip `
  -VcRedistInstaller C:\Users\you\Downloads\vc_redist.x64.exe
```

Restart the terminal after installation, then verify the actual Python
environment used by the worker:

```powershell
.\scripts\verify-windows-gpu-runtime.ps1
```

Finally set `TERENTIY_ML_DEVICE=cuda:0` for the worker process and restart it.
The verification must print `session: ['CUDAExecutionProvider', ...]`; merely
having CUDA listed in `ort.get_available_providers()` is not enough.

NVIDIA documents Windows CUDA silent installation with `-s`, and its cuDNN
Windows ZIP instructions place `bin`, `include`, and `lib\\x64` under a cuDNN
installation directory and add its `bin` folder to PATH. See the [CUDA Windows
installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html)
and the [cuDNN Windows installation guide](https://docs.nvidia.com/deeplearning/cudnn/installation/latest/windows.html).
