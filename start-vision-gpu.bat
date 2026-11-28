@echo off
title Vision (GPU)
rem Double-click to start the vision workcell on the NVIDIA GPU.
rem Same as the README command:  twin.bat workcell --device cuda
rem It also starts the console and opens the "vision" page in the browser.
rem Close this window (or press Ctrl+C) to stop everything.
rem Extra arguments are passed on, e.g.  --local-camera   or   --ip 192.168.1.20
rem Started again while it runs, no second station is started: only the page of the one that runs is opened.
rem Several stations would share the same ports on Windows, and the console and the phone would reach different ones.
rem open-vision.py does that check; without it (no .venv yet) the station is started as before.
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0open-vision.py" %*
) else (
    call "%~dp0twin.bat" workcell --device cuda %*
)
if errorlevel 1 pause
