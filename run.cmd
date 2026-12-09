@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "SIM_PYTHON=.venv\Scripts\python.exe"
if not exist "%SIM_PYTHON%" (
    echo Creating the project environment with Python 3.13...
    py -3.13 -m venv .venv
    if errorlevel 1 goto failed
)
"%SIM_PYTHON%" -m pip --disable-pip-version-check install -r requirements.txt
if errorlevel 1 goto failed
set "MODEL_DIR=third_party\myo_sim_0_2_3"
if not exist "%MODEL_DIR%\.model-ready" (
    "%SIM_PYTHON%" -m zipfile -e third_party\myo_sim-0.2.3-py3-none-any.whl "%MODEL_DIR%"
    if errorlevel 1 goto failed
    echo myo-sim 0.2.3>"%MODEL_DIR%\.model-ready"
)
if "%~1"=="" (
    echo Space starts the trial. The chest push begins at 2 seconds.
    echo For a hand-triggered push, press R while paused, then Space and P.
    "%SIM_PYTHON%" -m motion_demo.fullbody_cli --paused --no-visuals
) else (
    "%SIM_PYTHON%" -m motion_demo.fullbody_cli %*
)
if errorlevel 1 goto failed
popd
exit /b 0
:failed
echo Simulation could not finish. See the message above and README.md.
if "%~1"=="" pause
popd
exit /b 1
