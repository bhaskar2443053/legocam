# legocam user guide

How to set up and use the three-camera LEGO rig: live views, the 3D point cloud, calibration, recording, and
publishing to ROS 2. You don't need to program to use the app; Python only comes in when you work with the recorded
data.

1. [What you need](#1-what-you-need)
2. [Install](#2-install)
3. [Start the app](#3-start-the-app)
4. [Choose the cameras and settings](#4-choose-the-cameras-and-settings)
5. [Live views](#5-live-views)
6. [3D point cloud](#6-3d-point-cloud)
7. [Calibrate](#7-calibrate)
8. [Record](#8-record)
9. [Look at a recording](#9-look-at-a-recording)
10. [Use the data in Python](#10-use-the-data-in-python)
11. [Publish to ROS 2](#11-publish-to-ros-2)
12. [Command line](#12-command-line)
13. [Troubleshooting](#13-troubleshooting)

## 1. What you need

- **A Windows 10 or 11 PC** with one USB 3 port per camera. On USB 2 the cameras only offer low resolutions and
  frame rates.
- **Three Intel RealSense D400 cameras.** The rig uses a D435 and two D435i.
- **Python 3.10 or newer.** The rig PC uses 3.12.
- **The ChArUco calibration board:** 5 × 7 squares, 30 mm squares, 22 mm markers, dictionary `DICT_4X4_50`. The app
  can print a new one (see [Calibrate](#7-calibrate)).
- Optional: **an NVIDIA GPU**. It builds the 3D view about 20× faster and encodes colour video on its video
  encoder.
- Optional: **WSL 2 with Ubuntu 24.04 and ROS 2 Jazzy**, to publish the cameras as ROS 2 topics.

## 2. Install

In PowerShell:

```powershell
git clone https://github.com/bhaskar2443053/legocam.git
cd legocam
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[test,gpu]"   # without an NVIDIA GPU: ".[test]"
.\.venv\Scripts\python -m legocam cameras --modes          # lists the connected cameras and their USB link
```

`gpu` installs CuPy for CUDA 13 drivers. With a CUDA 12 driver, install `cupy-cuda12x` instead.

**Desktop shortcut.** Run this from the project folder to create a **LEGO cameras** icon that starts the app without
a console window. Messages and errors then go to `data\legocam.log`.

```powershell
$s = (New-Object -ComObject WScript.Shell).CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\LEGO cameras.lnk")
$s.TargetPath = "$PWD\.venv\Scripts\pythonw.exe"; $s.Arguments = "-m legocam"; $s.WorkingDirectory = "$PWD"
$s.IconLocation = "$PWD\legocam\icon.ico,0"; $s.Save()
```

## 3. Start the app

Double-click **LEGO cameras**, or run `.\.venv\Scripts\legocam`.

**Close every other camera program first**: RealSense Viewer, the MCHOI apps, `marker_app.py`. Only one program can
open a camera at a time. A camera another program holds doesn't start ("Device or resource busy").

To try the app without cameras, run `.\.venv\Scripts\python -m legocam --synthetic`. This uses three simulated
cameras looking at a simulated table with bricks.

![The app with the three cameras live, switching from colour to depth](media/app_live.gif)

- **Top rows:** which camera is which, stream modes, exposure.
- **View bar:** what the tiles show, and the 3D point detail.
- **Tiles:** one per camera, plus the point cloud seen from above.
- **Side tabs:** *Record*, *Calibrate*, *ROS 2*.
- **Status bar:** how far apart the three cameras' frames are in time, recording progress, and warnings.

Everything you set is saved in `config\rig.json` and comes back at the next start.

## 4. Choose the cameras and settings

**Cameras.** Pick which RealSense is `cam1`, `cam2` and `cam3` by serial number. Picking a camera that another slot
already uses swaps the two. The calibration belongs to each camera, so after you **replace or move a camera you must
calibrate again**. Until then the status bar warns, for example `cam3: calibrated with camera 405622073012, now
347622071849`, and that camera's points land in the wrong place.

**Streams.** Colour resolution, depth resolution (the IR streams use the same), FPS, depth preset, and *Hardware
sync*. The FPS list only offers rates that both resolutions support. Changing any of these restarts the cameras.

- **848 × 480 depth** is Intel's recommended mode for the D435. 1280 × 720 gives 2.25× the points, but the closest
  usable distance grows.
- **Depth preset.** *Default* keeps the most points. *High accuracy* removes almost all points that jump around
  at edges, but leaves more holes (it fills 71–83% of the pixels instead of 90–96%) (see the [technical notes](technical-notes.md#depth-quality)).

**Exposure.** These settings apply immediately to all cameras.

- **Colour:** auto or manual exposure (ms), gain, and auto or manual white balance. With auto white balance each
  camera chooses its own, so the same brick can look slightly different in each camera. For recordings in steady
  light, set exposure and white balance by hand.
- **Depth/IR:** auto or manual exposure (µs) and gain.
- **IR projector and laser power.** The projector's dot pattern gives better depth on plain, flat surfaces. Turn it
  off only when you need clean IR images.

## 5. Live views

Choose **Color**, **Depth**, **IR left** or **IR right**.

- **Depth colours:** near is red, far is blue, black means no depth.
- **Tile header:** the camera's frame rate and USB link.
- **Fourth tile:** the fused point cloud seen from above, once you have a calibration. The grid is 32 mm (one DUPLO
  2×2 brick).
- **Show board corners:** marks the detected calibration-board corners.

## 6. 3D point cloud

**3D point cloud…** opens the live fused cloud of all three cameras in the [Rerun](https://rerun.io) viewer. Drag to
orbit, scroll to zoom, and double-click to reset the view. Small views on the right show each camera's image.

![The Rerun 3D view of the live cloud](media/app_3d_view.gif)

![The live fused cloud from all around, with the three camera positions](media/live_orbit.gif)

- **3D points** sets the detail: every depth pixel (the default; about 0.4 M points per camera), every 2nd, or every
  4th.
- **size** is the point diameter in pixel footprints. 2 makes surfaces look solid; 1 shows the individual
  measurements.
- **Crop box.** The cloud is cropped to a box in the world frame: `preview.crop_min_m` / `crop_max_m` in
  `config\rig.json`, in metres. It needs a calibration.
- **GPU or CPU.** With an NVIDIA GPU the cloud is built there and follows the cameras at about 28 updates a second;
  on the CPU it manages about 6. The status bar shows which one is used.

The cloud is built from each frame's raw depth, so edges and shiny surfaces shimmer. This is normal for RealSense
depth on small, glossy LEGO bricks. The [technical notes](technical-notes.md#depth-quality) have measurements and
what reduces it.

## 7. Calibrate

Calibration finds every camera's position in one shared world frame: the board lying flat on the table, Z up. You
need it for the top view, the 3D view, the ROS 2 point cloud, and to combine recordings in 3D.

![The Calibrate tab](media/calibrate_tab.png)

**The board.** The app expects the board printed for the lab (5 × 7 ChArUco, 30 mm squares, 22 mm markers,
`DICT_4X4_50`; settings under `board` in `config\rig.json`). To make a new one:
1. Click **Print board…**, which writes a true-scale PDF.
2. Print it at 100% and check the 100 mm bar and one square with a ruler.
3. Glue it flat onto something rigid.
4. Enter the measured sizes and the plate's thickness (`thickness_m`) in the config.

**Steps**

1. Open the **Calibrate** tab. The views show the detected board corners.
2. Hold the board **still** where at least two cameras see it, and press **C** (or *Capture board pose*). A capture
   is refused if the board moved. Take 10–20 poses:
   - tilted different ways, at different heights and places;
   - so that every pair of cameras shares several poses.

   The table shows how many corners each camera saw.
3. Click **Solve calibration**, then read the summary:
   - **RMS per camera:** below about 0.5 px is good. Above 1 px means the board moved, was blurry or was bent; take
     the poses again more carefully.
   - **Positions:** each camera's position should match a tape measure.
   - **Pair checks:** each pair of cameras estimated directly against the whole rig. A few mm and 0.1–0.2° is
     typical.
   - **Depth vs RGB:** how far each depth camera puts the board from where the colour calibration puts it. A few mm
     is normal for a D435. Larger values show up as doubled surfaces in the 3D view.
4. Lay the board **flat on the table** where the LEGO goes, visible to all cameras, and click **Set world frame**.
   - The origin is the bottom-left corner of the checker grid as printed (marker 0 at the top).
   - X runs along the bottom edge, Y up the page, Z up.

The result is saved in `data\calibration\<date>_<time>\`: `calibration.json`, `summary.txt` and the captured images.
The app loads the newest calibration at start; **Load calibration…** loads another one.

- **Changing resolutions doesn't need a new calibration.** Only the poses are solved; each camera's factory lens
  calibration is used. Tick *Refine intrinsics* to also estimate focal length and distortion (needs 15+ poses per
  camera, including the image corners).
- **Moving, knocking or replacing a camera does** need a new calibration.

## 8. Record

1. Open the **Record** tab and enter a name.
2. Choose what to save (colour, depth, IR left, IR right) and how to store colour.
3. Press **Record** or Space. Press again to stop.

![Recording: frames counted per camera](media/app_record.gif)

The table counts each camera's frames, how many are written, and any **dropped** frame sets. A set is dropped when
the disk or encoder can't keep up; the cameras are never slowed down.

**Colour as**

| Option | What you get | 20 s, 3 cameras, 1080p colour + depth + IR |
| --- | --- | --- |
| JPEG 95 (default) | one JPEG per frame | ~1.3 GB, ~3600 files |
| PNG | lossless, larger | more |
| Video | one H.264 file per camera (NVIDIA encoder, or x264 on the CPU), visually the same quality | ~0.5 GB, ~1800 files |

Depth and IR are always lossless 16-bit / 8-bit PNGs. Starting a video recording opens the encoders first, which
freezes the live view for about half a second.

**What a recording contains**

```
data/recordings/<date>_<time>_<name>/
  session.json          settings, serials, intrinsics, depth scale, depth-to-colour transform, counts, sync statistics
  calibration.json      copy of the calibration in use
  sync.csv              frame sets: one row per cam1 frame, each camera's nearest frame, their spread in ms
  cam1/frames.csv       one row per frame: index, host time, camera timestamp, frame numbers
  cam1/color/000000.jpg colour (or .png; or cam1/color.mkv with "Video")
  cam1/depth/000000.png 16-bit, metres = value × depth_scale (0.001), 0 = no depth
  cam1/ir_left/000000.png
```

**Synchronisation.** Every frame is saved as it arrives, with a timestamp in one shared clock. When you stop,
`sync.csv` pairs each `cam1` frame with the nearest frame of the other cameras. On the rig PC, the frames of one set
are about 5–15 ms apart at 30 fps. For tighter sync:
- **Hardware sync cable:** tick *Hardware sync*. cam1 becomes master and the depth/IR exposures start together. The
  D435 colour sensor can't be hardware-synced.
- **Intel's metadata patch** (`realsense_metadata_win10.ps1`, run as administrator) switches the timestamps from
  driver arrival times to the cameras' own clocks. Until then a yellow note says so; it is harmless.

*Skipped* frames in `session.json` are frames a camera numbered but never delivered, for example on a USB hiccup.

## 9. Look at a recording

```powershell
.\.venv\Scripts\python -m legocam export-video data\recordings\<take>                  # preview.mp4: all cameras, colour + depth
.\.venv\Scripts\python -m legocam cloud data\recordings\<take> --set 0 --out cloud.ply  # fused cloud of one frame set
```

Open the PLY in CloudCompare or MeshLab. The clips below come from a 28-second take of a DUPLO tower being built,
played 3× faster.

![The three cameras of a recorded take, colour and depth](media/build_cameras.gif)

![The same take fused into one point cloud](media/build_cloud.gif)

## 10. Use the data in Python

```python
from legocam.calibration import Calibration
from legocam.pointcloud import CloudBuilder
from legocam.recording import Recording

take = "data/recordings/20261209_140628_first_test"
rec = Recording(take)                                      # colour as JPEG, PNG or video: read the same way
cal = Calibration.load(f"{take}/calibration.json")
T = cal.T_world_from_color("cam2")                         # 4x4, metres: p_world = T @ p_cam2_color
for s in rec.sets():                                       # time-matched frame sets (sync.csv)
    i = s["index"]["cam2"]                                 # cam2's frame in this set (-1: none)
    color, depth = rec.color("cam2", i), rec.depth("cam2", i)          # BGR uint8, uint16 (None if missing)
    points, rgb = CloudBuilder().camera_cloud(rec.meta["cameras"]["cam2"], depth, T, color, decimate=1)
```

- `rec.meta` is `session.json`, and `rec.frames("cam2")` gives the rows of `frames.csv`.
- **Units and frames:** metres; `T_a_from_b @ p_b = p_a`. Camera frames are OpenCV optical frames of the colour
  sensor: x right, y down, z forward.
- **Without legocam:** the files are plain JPEG/PNG and an ordinary MKV that `cv2`, PyAV or ffmpeg can read. Look up
  a frame's video time in `frames.csv` (`color_video_pts_ms`) rather than counting frames.

## 11. Publish to ROS 2

On the **ROS 2** tab, tick **Publish the cameras as ROS 2 topics**. ROS 2 runs in WSL (Ubuntu 24.04, Jazzy), so the
app starts small ROS 2 nodes there: one per camera and one for the point cloud. A slow ROS side never slows the
cameras or a recording; it just gets fewer frames.

![The ROS 2 tab: every topic with its rate, data rate and subscribers](media/ros_tab.png)

| Topic (namespace `/legocam`) | Type | |
| --- | --- | --- |
| `cam1/color/image_raw` | `sensor_msgs/Image` | `bgr8`; with *JPEG*: `.../image_raw/compressed` |
| `cam1/color/camera_info` | `sensor_msgs/CameraInfo` | same stamp as the image |
| `cam1/depth/image_rect_raw` | `sensor_msgs/Image` | `16UC1`, millimetres, 0 = no depth (+ `depth/camera_info`) |
| `cam1/infra1/image_rect_raw`, `infra2/...` | `sensor_msgs/Image` | `mono8` IR, if ticked |
| `points` | `sensor_msgs/PointCloud2` | `x y z rgb`, all cameras fused, frame `legocam_world` (needs a calibration) |
| `/tf_static` | `tf2_msgs/TFMessage` | `legocam_world` → each camera's optical frames |

The names follow Intel's realsense-ros driver, so tools written for it work.

**Settings:**
- **Domain ID** (default 0). Changing it restarts the nodes.
- **Namespace**, what to publish, colour raw or JPEG (about 11 MB/s per camera instead of 195 MB/s at 1080p), and
  the rate. These apply immediately.

**Check it in WSL:**

```bash
ros2 topic list
ros2 topic hz /legocam/cam1/color/image_raw
rviz2        # Fixed Frame: legocam_world; add PointCloud2 /legocam/points and Image displays
```

**Tie it to a robot** by publishing one static transform from your robot's frame to `legocam_world`.

## 12. Command line

```powershell
.\.venv\Scripts\python -m legocam                              # the app (--synthetic: simulated cameras)
.\.venv\Scripts\python -m legocam cameras --modes              # connected cameras, USB link, stream modes
.\.venv\Scripts\python -m legocam board                        # printable board -> data\board
.\.venv\Scripts\python -m legocam calibrate data\calibration\<session> [--refine-intrinsics] [--redetect]
.\.venv\Scripts\python -m legocam sync data\recordings\<take> [--tolerance-ms 10]
.\.venv\Scripts\python -m legocam cloud data\recordings\<take> --set 0 --out cloud.ply
.\.venv\Scripts\python -m legocam export-video data\recordings\<take> [--no-depth] [--tile-width 640] [--out x.mp4]
.\.venv\Scripts\python -m pytest                               # tests on simulated cameras, no hardware needed
```

## 13. Troubleshooting

| What you see | What to do |
| --- | --- |
| A camera doesn't start, "Device or resource busy" | Another program has it open: close RealSense Viewer, the MCHOI apps, `marker_app.py`, or a second copy of this app. |
| A tile shows the wrong scene | Check the serials in the *Cameras* row; `legocam cameras` lists what is connected. |
| A tile says USB 2.x, or the FPS list is short | Use a USB 3 port and cable. |
| Yellow note "no frame metadata" | Harmless. Apply Intel's metadata patch for hardware timestamps (see [Record](#8-record)). |
| Status bar: "cam3: calibrated with camera …, now …" | A camera was replaced: calibrate again. |
| Surfaces in the 3D view look doubled | A camera moved: calibrate again. Check *depth vs RGB* in the calibration summary. |
| The 3D view shimmers at edges | Raw depth on small, shiny bricks. Keep the IR projector on, avoid glare, try the *High accuracy* preset ([measurements](technical-notes.md#depth-quality)). |
| The recording shows dropped sets | The disk can't keep up: record colour as *Video*, or save fewer streams. |
| rviz2 or `ros2 topic list` shows no `/legocam` topics | Use the same domain ID as the app. On WSL with mirrored networking, ROS 2 nodes inside WSL may not find each other ([why](technical-notes.md#wsl-networking)). |
| The 3D view doesn't open | Check that `rerun-sdk` is installed in `.venv`; the error message names the problem. |
