# Technical notes

How legocam works inside, and what was measured on the rig PC (Windows 11, RTX 5090, three RealSense D435/D435i on
USB 3.2). For how to use the app, see the [user guide](user-guide.md).

- [3D point cloud](#3d-point-cloud)
- [Depth quality](#depth-quality)
- [Recording](#recording)
- [Synchronisation](#synchronisation)
- [Calibration](#calibration)
- [ROS 2](#ros-2)
- [WSL networking](#wsl-networking)
- [Code](#code)

## 3D point cloud

- **Building the cloud.** Each depth pixel becomes a point. Its ray is cached per camera and rotated into the colour
  camera's frame, so a point is ray × depth + t. The point is coloured by projecting it into the colour image, then
  moved into the world frame with the calibration and cropped to the box.
- **GPU or CPU.** With an NVIDIA GPU and CuPy, one CUDA thread handles each depth pixel (`legocam/gpu.py`). All three
  cameras take about 3 ms, against about 60 ms with numpy. The view then follows the cameras at about 28 updates a
  second (RTX 5090, every depth pixel, also while recording). The CPU manages about 6 a second.
- **Never slows the cameras.** Either way the view uses at most about half the time, so the cameras keep their frame
  rate. `preview.gpu: false` in `config/rig.json` forces the CPU.
- **Drawing.** Rerun draws the points on the GPU.
- **Point count.** At 848 × 480 a camera gives about 0.4 M points, of which the crop box keeps about a quarter.
  1280 × 720 gives 2.25× more, but Intel recommends 848 × 480 for the D435's depth quality, and the closest usable
  distance grows.

## Depth quality

The cloud is built from each frame's raw depth, with no filtering, so it shimmers. The measurements below were taken
on 2026-12-10, with all three cameras streaming together at 848 × 480 and 30 fps, over 2 s, counting only pixels
inside the 3D view's crop box. The cameras were 0.38–0.48 m from the scene.

| Default preset, raw | cam1 | cam2 | cam3 |
| --- | --- | --- | --- |
| Typical jitter of a pixel's depth (median) | 0.6 mm | 0.8 mm | 0.7 mm |
| Pixels that blink (missing in some frames, present in others) | 24% | 17% | 23% |
| Points that appear, vanish or move > 5 mm, every frame | 6% | 9% | 7% |
| ... of which jumps > 5 mm | 1.1% | 6.0% | 2.0% |

- **What makes it look unstable.** On flat surfaces the noise is under 1 mm. The shimmer comes from the 6–9% of points
  that change every frame, mostly at brick edges, studs, shadows and the grooved aluminium table.
- **Intel's temporal filter** (`rs.temporal_filter`, in the disparity domain) cuts the changing points to 2.3–2.7%.
  It is not in the app; it would add a short trail behind moving hands.
- **The *High accuracy* preset** cuts the > 5 mm jumps to 0.1–1%, but leaves more holes: it fills 71–83% of the
  pixels instead of 90–96%. Combined with the temporal filter, almost no point jumps (0.05% or less) and 3.5–5.5%
  change per frame.
- **The spatial filter** added little.

**How well the cameras line up.** After calibration, the three clouds were compared where they overlap on flat
surfaces (table and baseplate, 1000–1400 cm² per pair):

- cam2 sits 1.3 mm below cam1;
- cam3 sits 2.4 mm above cam1 and 3.5 mm above cam2;
- the relative tilt is 0.2–0.4°.

Offsets of a few mm show as slightly doubled surfaces. A steadier calibration (reprojection RMS below 1 px) or a
depth-based alignment step would tighten this.

**Compared with datasets such as DexYCB.** Their clouds look steadier for several reasons:
- **Camera:** they used eight D415 cameras. The D415's narrower lens and 55 mm baseline give roughly 40% less depth
  noise at the same distance (estimated from the stereo geometry).
- **Coverage:** eight overlapping views cover each other's holes.
- **Scene:** larger, smoother objects in front of a black background.
- **Display:** fitted hand and object models drawn over the points.

Their released toolkit doesn't filter depth either.

## Recording

- **Never slows the cameras.** Frames are encoded on a thread pool, and colour video on one thread per camera. If
  the disk or encoder can't keep up, whole frame sets are dropped and counted (Record tab, `session.json`) rather
  than slowing the cameras.
- **Skipped frames** are holes in a camera's frame numbers: frames the camera numbered but never delivered.

Measured: 20 s, three cameras at 1920 × 1080 colour + 848 × 480 depth + IR at 30 fps, 600 of 600 frame sets, nothing
dropped or skipped:

| Colour as | Size | Files | To disk |
| --- | --- | --- | --- |
| JPEG 95 | 1298 MB (colour ~950 MB) | 3605 | ~65 MB/s |
| Video | 475 MB (colour 121 MB) | 1810 | ~24 MB/s |

**Colour as video.**
- **Format:** H.264 in MKV, from the NVIDIA GPU's encoder (NVENC; x264 on the CPU without one). Visually the same as
  the JPEGs.
- **Timing:** each video frame keeps the camera's own timestamp, so each row of `frames.csv` points at exactly one
  frame (`color_video_frame`, `color_video_pts_ms`). Nothing is resampled to a fixed rate.
- **After a crash:** MKV stays readable up to about its last second.
- **Reading frames back:** in order is fast. Jumping seeks to the keyframe before (one per second) and decodes from
  there.
- **Encoder start-up:** the encoders open (`start_encoding()`) when the recording starts, before the first frame is
  taken. Opening NVENC holds Python's GIL for about 100 ms, which would otherwise make cameras skip frames.

**Depth and IR** are always lossless PNG (16-bit and 8-bit). Video codecs are lossy and 8-bit.

`export-video` writes `preview.mp4`: all cameras side by side (colour on top, depth below), one video frame per frame
set, with its time. It takes about 8 s for a 5 s recording.

## Synchronisation

**How frames are matched.**
- The cameras run on their own clocks. Every frame is timestamped in one host-clock domain (librealsense *global
  time*).
- After recording, frames are paired: each `cam1` frame with the nearest frame of every other camera, within half a
  frame period (`legocam/sync.py`).
- On the rig PC, the frames of one set were 5–15 ms apart (median, at 30 fps).

**Two optional upgrades**

1. **Hardware timestamps.**
   - Windows hides the cameras' frame metadata until Intel's registry patch is applied (`realsense_metadata_win10.ps1`
     from the librealsense repository, run as administrator with the cameras connected).
   - Without it, timestamps are the driver's arrival times (a few ms of jitter), and the app shows a note.
   - Under heavy load (ROS 2 publishing everything raw while recording), the arrival times jitter more, and 12 of 522
     frame sets came out incomplete. Every frame was still saved.
2. **Hardware sync.**
   - Connect the cameras' sync connectors with a cable and tick *Hardware sync*.
   - cam1 becomes master and the others slaves, so their depth/IR exposures start together.
   - The D435 colour sensor can't be hardware-synced.

## Calibration

- **Method.**
  - The board is detected robustly: other ArUco tags with the same IDs are ignored.
  - Each camera's pose comes from PnP per capture, then a pose graph and a bundle adjustment over all captures.
  - The world frame is set from the board lying on the table.
- **Intrinsics.** By default the cameras' factory intrinsics are used, so changing resolution needs no new
  calibration. *Refine intrinsics* also estimates focal length, principal point and distortion.
- **Depth.** Depth joins the colour frame through each camera's factory depth-to-colour transform. The *depth vs RGB*
  check measures how far each depth camera puts the board from the RGB calibration's board pose.
- **Accuracy on the simulated rig** (same geometry, 848 × 480 colour, 12 poses):
  - camera positions within 1 mm and 0.1°;
  - depth vs RGB within 0.3 mm (`tests/test_rig.py`).

## ROS 2

**How it runs.**
- ROS 2 (Jazzy) is installed in WSL (Ubuntu-24.04), not on Windows. The app starts `legocam/ros_bridge.py` there with
  ROS 2's own Python: one process per camera, so the cameras publish in parallel, plus one for the point cloud.
- **Frames go through each node's stdin.** A `wsl.exe` pipe moves about 1 GB/s on the rig PC; a socket into WSL only
  about 0.2 GB/s.
- **Protocol:** a 4-byte header length, a JSON header, then the payload.
- A node only ever gets the newest frame of each stream, so a slow ROS side can't slow the cameras or a recording.

**Messages.**
- **Stamps** are each frame's camera timestamp in Windows time (ns since 1970), as in the recordings, so
  `message_filters` ApproximateTime matches the three cameras the way `sync.csv` does.
- **Frames** are optical frames (x right, y down, z forward). `legocam_world` is the calibration's world frame.
- **`/tf_static`** holds `legocam_world` → `legocam_camN_color_optical_frame` (calibration), and colour → depth,
  infra1 and infra2 (factory). infra2's camera info has the stereo baseline in P.
- **QoS:** reliable, keep-last 2, which best-effort subscribers also match. `/tf_static` is transient-local.

**Settings in `config/rig.json` → `ros`:**
- the WSL distribution and setup scripts;
- `reliable`;
- `world_frame`;
- extra environment (`env`, e.g. `RMW_IMPLEMENTATION`).

**Measured,** three cameras at 1920 × 1080 colour + 848 × 480 depth at 30 fps, with a subscriber in WSL:

| | Per camera | Received | Cameras |
| --- | --- | --- | --- |
| Raw colour | 31/s colour (195 MB/s) + 31/s depth (25 MB/s) | every frame, no gaps | 0 skipped |
| JPEG colour | 31/s colour (~11 MB/s) + depth | 28/s | 0 skipped |
| Raw, while recording video | 30/s | 30/s | 0 skipped, 0 dropped |

The fused point cloud runs at 16–24 per second (GPU), about 110 MB/s.

## WSL networking

**The problem.**
- With `networkingMode=mirrored` in `%USERPROFILE%\.wslconfig`, WSL routes UDP that is sent to `127.0.0.1` from the
  PC's own address out to Windows. That is how WSL reaches Windows programs on localhost, but the packets are lost
  there.
- Fast DDS, ROS 2's default middleware, sends to nodes on the same machine exactly that way. So **two ROS 2 nodes
  inside WSL with default settings often can't find each other.** In one test they never did, 8 times out of 8.
- This affects every ROS 2 program in WSL, not only legocam.

**The bridge's workaround.**
- It gives its own nodes a Fast DDS profile whose UDP whitelist holds the LAN address but not loopback, plus shared
  memory.
- Nodes with default settings (rviz2, yours) then find legocam's nodes every time (10 of 10 tests). Other PCs still
  can, and images between local nodes still go through shared memory.
- The tab shows when the fix is in use.
- The same profile in your own shell fixes your other nodes. A profile of your own (`FASTRTPS_DEFAULT_PROFILES_FILE`)
  takes precedence over the bridge's.

**WSL's clock** drifts from Windows' by tens to hundreds of ms; WSL re-syncs it now and then. The ROS 2 tab shows the
offset when it is over 10 ms. It only matters when you compare legocam's stamps with stamps made inside WSL.

## Code

| File | |
| --- | --- |
| `legocam/app.py` | the window (Tkinter) |
| `legocam/realsense.py` | camera worker: streams, exposure and projector options, timestamps, factory intrinsics and extrinsics |
| `legocam/recorder.py`, `sync.py` | recording, frame pairing |
| `legocam/video.py`, `recording.py` | colour video (NVENC / x264 via PyAV), preview MP4 export; reading a recording back |
| `legocam/ros.py`, `ros_bridge.py` | ROS 2 publishing: the app side, and the ROS 2 node that runs in WSL |
| `legocam/board.py` | ChArUco board, robust detection, printable PDF |
| `legocam/calibration.py` | capture sessions, PnP, pose graph, bundle adjustment, depth check, world frame |
| `legocam/pointcloud.py`, `viewer3d.py` | depth to world points, PLY, top view; Rerun 3D view |
| `legocam/gpu.py` | the same point cloud on an NVIDIA GPU (CuPy kernel) |
| `legocam/synthetic.py` | simulated rig (ray-cast table, bricks, board) for `--synthetic` and the tests |

**Tests:** `python -m pytest` runs on simulated cameras; no hardware is needed. `tests/test_ros.py` also sends
simulated cameras through ROS 2 in WSL on domain 87 and checks what a subscriber there receives. It is skipped
without WSL and ROS 2.

**Where things come from.** The camera handling and UI follow the lab's marker app. The board detection, calibration
checks and the record-raw-then-pair approach follow the MCHOI hand-tracking rig.
