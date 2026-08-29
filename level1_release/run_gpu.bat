@echo off
rem Run Level-1 inference on the GPU using the Anaconda env "blackwelltorch310".
rem Usage: run_gpu.bat [extra args forwarded to main.py]
setlocal

set "ROOT=%~dp0"
set "ENVPY=C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe"
if not exist "%ENVPY%" set "ENVPY=%USERPROFILE%\anaconda3\envs\blackwelltorch310\python.exe"
if not exist "%ENVPY%" set "ENVPY=%USERPROFILE%\miniconda3\envs\blackwelltorch310\python.exe"
if not exist "%ENVPY%" (
    echo [ERROR] conda env blackwelltorch310 not found.
    exit /b 1
)

echo Using Python: %ENVPY%
"%ENVPY%" -c "import torch;print('CUDA:',torch.cuda.is_available())"

"%ENVPY%" "%ROOT%main.py" --strategy ensemble --device cuda %*
exit /b %ERRORLEVEL%
