# Bus Safety

Bus Safety watches a school bus for two dangers and alerts the driver on the screen and with a sound:

- **Window:** a student's head or hand is outside a window.
- **Door:** a vehicle is approaching while the bus door is open.

It only watches and alerts. It controls nothing on the bus and works without a network. It is one part of the SmartSchoolTransport graduation project.

## Status

A working prototype, tested on recorded videos of parked cars. It has not been tested on a real bus. The door state comes from a key or a set time, because there is no door sensor yet.

## Install

You need Windows and Python 3.10 or newer. Run these in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-window.txt pytest
```

The two YOLO model files (`yolo11n-pose.pt` and `yolo11n.pt`) are downloaded on the first run. They are not stored in the repository, and neither are the videos.

## Run

Window, from a video:

```powershell
.venv\Scripts\python.exe scripts\run_window.py --source test_media\window_1939.mp4 --config config\window_1939.json
```

Door, from a video in which the door opens at 4.5 s:

```powershell
.venv\Scripts\python.exe scripts\run_door_video.py --source test_media\door_1942.mp4 --config config\door.json --door-open-at 4.5
```

With both videos in `test_media`, `run_demo.bat` plays the two parts one after the other. Press Q in a video window to close it.

Each config file fits one camera position. For a new window video, add `--calibrate` to draw the zone again.

### Colours in the door video

| Colour | Meaning |
| --- | --- |
| Blue | The danger zone, and the door point |
| Grey | A vehicle that is seen, with no alert |
| Yellow | WARNING: the vehicle is approaching |
| Red | CRITICAL: it would arrive in under 3 s |

## Test

```powershell
.venv\Scripts\python.exe -m pytest -q
```

There are 227 tests. They need no camera, video or model file.

## Folders

| Folder | Content |
| --- | --- |
| `src/bus_safety/domain` | The rules, using only the Python standard library |
| `src/bus_safety/application` | The window and door cycles, and the ports they use |
| `src/bus_safety/adapters` | Models, camera, screen, sound and door button |
| `scripts` | Programs to run and measure the system |
| `config` | Zones for each camera position |
| `tests` | Automated tests |

## Known limits

- A parked vehicle inside the danger zone can raise a false WARNING.
- After a window alert, the same window stays quiet for 20 s, so a second danger in that time is missed.
- All limits and times are provisional until they are measured on a real bus.

The design and the test results are in the main SmartSchoolTransport document, sections 5.6 and 10.6.

The models use [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which has the AGPL-3.0 licence.
