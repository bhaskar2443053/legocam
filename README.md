# legocam

**Three Intel RealSense depth cameras around a LEGO baseplate, working as one 3D sensor.**

legocam is a Windows desktop app and a small Python library. With it you:
- calibrate the cameras into one world frame;
- watch the fused, coloured 3D point cloud live;
- record all cameras in sync (colour, depth and IR);
- stream everything to ROS 2.

![A DUPLO tower being built, fused from three cameras](docs/media/build_cloud.gif)

*A DUPLO tower being built, seen by three cameras and fused into one point cloud (a recorded take, played 3× faster).*

## What it does

- **Live views** of all cameras: colour, depth, IR left and IR right, plus a top-down view of the fused cloud.
- **3D point cloud:** every depth pixel of every camera in one coloured cloud, at about 28 updates a second on an
  NVIDIA GPU, in the [Rerun](https://rerun.io) viewer.
- **Calibration** with a ChArUco board:
  - every camera's pose in one world frame (board flat on the table, Z up);
  - checked against the depth cameras.
- **Recording:**
  - every frame of every camera, with timestamps, paired into time-matched frame sets;
  - depth and IR lossless; colour as JPEG, PNG or H.264 video;
  - frames are dropped and counted, never allowed to slow the cameras.
- **ROS 2 topics:** images, camera infos, the fused `PointCloud2` and the camera poses on `/tf_static`, with
  realsense-ros names, published from WSL.
- **Settings:** resolutions, frame rate, depth preset, exposure, white balance, IR projector and hardware sync.
- **No hardware needed to try it:** `--synthetic` runs everything on a simulated rig, which the tests also use.

![The three cameras of the same take, colour and depth](docs/media/build_cameras.gif)

![The app with three live cameras](docs/media/app_live.gif)

## Quick start

```powershell
git clone https://github.com/bhaskar2443053/legocam.git
cd legocam
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[test,gpu]"   # without an NVIDIA GPU: ".[test]"
.\.venv\Scripts\legocam                                  # the app; add --synthetic to try it without cameras
```

Close other camera programs first (RealSense Viewer and similar): only one program can open a camera. Then:
1. pick the three cameras in the *Cameras* row;
2. calibrate on the *Calibrate* tab;
3. press **3D point cloud…** to see the fused cloud.

## Documentation

- **[User guide](docs/user-guide.md)**: install, cameras and settings, live and 3D views, calibration, recording,
  using the data in Python, ROS 2, command line, troubleshooting.
- **[Technical notes](docs/technical-notes.md)**: how it works and what was measured. Covers GPU point cloud, depth
  quality, recording throughput, synchronisation, calibration, ROS 2 transport, and WSL networking.

## Requirements

- Windows 10 or 11, Python 3.10 or newer.
- Three Intel RealSense D400 cameras (D435 / D435i tested), each on USB 3.
- Optional: an NVIDIA GPU (CUDA 13 driver) for the fast 3D view and video encoding.
- Optional: WSL 2 with Ubuntu 24.04 and ROS 2 Jazzy for ROS 2 publishing.
- The ChArUco board: 5 × 7, 30 mm squares, 22 mm markers, `DICT_4X4_50`. `python -m legocam board` prints one.

## The rig

| Key | Camera | Serial | Sees |
| --- | --- | --- | --- |
| cam1 | D435 | 261222078090 | the baseplate from the front |
| cam2 | D435i | 346122070815 | the baseplate from the side |
| cam3 | D435i | 347622071849 | the baseplate from the other side |

The rig PC has three more RealSense cameras that belong to another setup. The app lists them too, so pick these
serials in the *Cameras* row.

## Project layout

```
legocam/          the app and the library (cameras, calibration, recording, point cloud, ROS 2 bridge)
tests/            pytest on simulated cameras: python -m pytest
docs/             user guide, technical notes, media
config/rig.json   your settings, written by the app (not in git)
data/             calibrations and recordings (not in git)
```
