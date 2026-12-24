@echo off
rem Shows both parts of Bus Safety on recorded videos, one after the other.
rem Double-click this file. Press Q in a video window to skip to the next part.
cd /d "%~dp0"
title Bus Safety demo
echo.
echo [1/2] WINDOW: video 1939. Loading the model takes a few seconds...
.venv\Scripts\python.exe scripts\run_window.py --source test_media\window_1939.mp4 --config config\window_1939.json
echo.
echo [2/2] DOOR: video 1942. The door opens at 4.5 s, then the car comes...
.venv\Scripts\python.exe scripts\run_door_video.py --source test_media\door_1942.mp4 --config config\door.json --door-open-at 4.5
echo.
echo Done.
pause
