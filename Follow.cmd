@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "YOLO_OFFLINE=true"
set "YOLO_AUTOINSTALL=false"
set "YOLO_CONFIG_DIR=%CD%"
set "MODE="
if /i "%~n0"=="Follow" set "MODE=--tracker snow --mode follow --no-csv"
if /i "%~n0"=="Manual" set "MODE=--review"
if /i "%~n0"=="Setup-CUDA" set "MODE=--cuda"
if exist ".venv-v2\Scripts\python.exe" (
    ".venv-v2\Scripts\python.exe" bootstrap.py %MODE%
    if errorlevel 1 goto fail
    goto launch
)
for %%V in (3.13 3.12 3.11) do (
    py -%%V -c "import sys,tkinter; assert sys.maxsize>2**32" >nul 2>&1
    if not errorlevel 1 (
        py -%%V bootstrap.py %MODE%
        if errorlevel 1 goto fail
        goto launch
    )
)
python -c "import sys,tkinter; assert sys.maxsize>2**32 and (3,11)<=sys.version_info[:2]<=(3,13)" >nul 2>&1
if errorlevel 1 (
    echo Install Python 3.13 x64 with Tcl/Tk and the Python Launcher.
    goto fail
)
python bootstrap.py %MODE%
if errorlevel 1 goto fail
:launch
if "%MODE%"=="--cuda" goto done
if "%~1"=="" (
    start "" ".venv-v2\Scripts\pythonw.exe" desktop.py --gui %MODE%
) else (
    start "" ".venv-v2\Scripts\pythonw.exe" desktop.py --gui %MODE% "%~f1"
)
if errorlevel 1 goto fail
:done
popd
exit /b 0
:fail
echo Could not finish. See README.md and the message above.
powershell.exe -NoProfile -Command "Add-Type -AssemblyName PresentationFramework; [System.Windows.MessageBox]::Show('Setup failed. Check the message in this window and README.md.','SkiTracker')"
popd
exit /b 1
