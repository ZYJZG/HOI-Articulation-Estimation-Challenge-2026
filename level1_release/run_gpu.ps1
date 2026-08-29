# Run Level-1 inference on the GPU using the Anaconda env "blackwelltorch310".
#
# Usage (from the level1-qwen directory):
#   .\run_gpu.ps1
#   .\run_gpu.ps1 --verbose
#   .\run_gpu.ps1 --max-clips 3 --verbose
#
# All extra arguments are forwarded to main.py (which defaults to
# --dataset ../DATASET --strategy ensemble --device cuda).
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Locate the blackwelltorch310 environment Python.
$Candidates = @(
    "C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe",
    "$env:USERPROFILE\anaconda3\envs\blackwelltorch310\python.exe",
    "$env:USERPROFILE\miniconda3\envs\blackwelltorch310\python.exe",
    "D:\anaconda3\envs\blackwelltorch310\python.exe"
)
$EnvPython = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $EnvPython) {
    Write-Error "conda env 'blackwelltorch310' not found. Adjust `$Candidates in run_gpu.ps1."
    exit 1
}

Write-Host "Using Python: $EnvPython"
& $EnvPython -c "import torch; print('CUDA:', torch.cuda.is_available(), ('| ' + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else '')"

& $EnvPython (Join-Path $Root "main.py") --strategy ensemble --device cuda @args
