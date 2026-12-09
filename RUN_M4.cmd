@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "M4PY=.venv\Scripts\python.exe"
if not exist "%M4PY%" (
    echo Creating the project environment with Python 3.13...
    py -3.13 -m venv .venv
    if errorlevel 1 goto failed
)
"%M4PY%" -m pip --disable-pip-version-check install -r requirements.txt
if errorlevel 1 goto failed
set "M4MODEL=third_party\myo_sim_0_2_3"
if not exist "%M4MODEL%\.m4-model-ready" (
    "%M4PY%" -m zipfile -e third_party\myo_sim-0.2.3-py3-none-any.whl "%M4MODEL%"
    if errorlevel 1 goto failed
    echo myo-sim 0.2.3>"%M4MODEL%\.m4-model-ready"
)
if "%~1"=="" (
    echo Space starts the trial. The 50 N chest push begins at 2 seconds.
    echo For a hand-triggered push, press R while paused, then Space and P.
    "%M4PY%" -m motion_demo.fullbody_cli --paused --no-visuals
) else (
    "%M4PY%" -m motion_demo.fullbody_cli %*
)
if errorlevel 1 goto failed
popd
exit /b 0
:failed
echo M4 could not finish. Check the message above and INDEX.txt.
if "%~1"=="" pause
popd
exit /b 1
