"""Live 3D preview in the Rerun viewer: the fused, coloured point cloud of all cameras in the world frame, the camera
poses with their live color images, world axes and the crop box.

Only the newest data is kept (logged as static), so the viewer's memory does not grow while it runs. Without a
calibration each camera's cloud is drawn in its own color frame, side by side (1 m apart).
"""
from __future__ import annotations

import os
import shutil
import sys
import sysconfig
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .pointcloud import K_of, make_cloud_builder
from .sync import match_latest, nearest_with

IMAGE_WIDTH = 320


def _put_rerun_on_path():
    """rerun.spawn() looks for the viewer (rerun.exe) on PATH, which has the environment's Scripts folder only when
    the venv is activated; add it so `.venv\\Scripts\\python -m legocam` works too."""
    if shutil.which("rerun"):
        return
    for folder in (sysconfig.get_path("scripts"), str(Path(sys.executable).parent)):
        if folder and shutil.which("rerun", path=folder):
            os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")
            return


class CloudViewer:
    def __init__(self, source: Callable[[], dict]):
        """source() -> {"cameras": [CameraWorker], "calibration": Calibration | None, "preview": PreviewConfig}"""
        import rerun as rr
        self.rr = rr
        self.source = source
        _put_rerun_on_path()
        self.rec = rr.RecordingStream("legocam", recording_id=str(uuid.uuid4()))
        self.rec.spawn(memory_limit="1GB", hide_welcome_screen=True)
        self.builder = None                    # made in the viewer thread: GPU (CuPy) if there is one, else CPU
        self._gpu_wanted = None
        self._times: deque[float] = deque(maxlen=40)
        self.timing_ms = {"build": 0.0, "send": 0.0, "images": 0.0, "total": 0.0}   # per update, smoothed
        self.stop_event = threading.Event()
        self.updates = 0
        self.points = 0
        self.rate_hz = 0.0                     # achieved updates per second
        self.error: str | None = None
        self._signature = None
        self.thread = threading.Thread(target=self._loop, daemon=True, name="viewer3d")
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=3)
        try:
            self.rec.flush()
            self.rec.disconnect()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ #
    def _setup(self, cams, calib, preview):
        rr = self.rr
        import rerun.blueprint as rrb
        keys = [c.key for c in cams]
        self.rec.send_blueprint(rrb.Blueprint(
            rrb.Horizontal(rrb.Spatial3DView(origin="world", name="Point cloud"),
                           rrb.Vertical(*[rrb.Spatial2DView(origin=f"world/{k}/image", name=k) for k in keys]),
                           column_shares=[4, 1]),
            rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"),
            rrb.TimePanel(state="collapsed")))
        self.rec.log("world", rr.Clear(recursive=True), static=True)
        world_board = calib is not None and calib.world_is_board
        self.rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP if world_board else rr.ViewCoordinates.RDF,
                     static=True)
        self.rec.log("world/axes", rr.Arrows3D(origins=np.zeros((3, 3)), vectors=np.eye(3) * 0.05,
                                               colors=[[230, 60, 60], [60, 200, 60], [70, 110, 255]]), static=True)
        if world_board and preview.crop:
            lo, hi = np.asarray(preview.crop_min_m), np.asarray(preview.crop_max_m)
            self.rec.log("world/crop_box", rr.Boxes3D(mins=[lo], sizes=[hi - lo], colors=[[120, 120, 120]]),
                         static=True)
        for i, cam in enumerate(cams):
            T = self._pose(cam, calib, i)
            ci = cam.info.get("intrinsics", {}).get("color")
            self.rec.log(f"world/{cam.key}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]), static=True)
            if ci:
                s = IMAGE_WIDTH / ci["width"]
                K = K_of(ci)
                K[:2] *= s
                self.rec.log(f"world/{cam.key}/image",
                             rr.Pinhole(image_from_camera=K, resolution=[IMAGE_WIDTH, round(ci["height"] * s)],
                                        camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.06), static=True)

    @staticmethod
    def _pose(cam, calib, i) -> np.ndarray:
        T = calib.T_world_from_color(cam.key) if calib is not None else None
        if T is None:
            T = np.eye(4)
            T[0, 3] = 1.0 * i                        # uncalibrated: side by side
        return T

    def _loop(self):
        rr = self.rr
        last_sets, last_thumbs = None, 0.0
        while not self.stop_event.is_set():
            t0 = time.time()
            try:
                st = self.source()
                cams, calib, preview = st["cameras"], st["calibration"], st["preview"]
                if self.builder is None or self._gpu_wanted != preview.gpu:
                    self._gpu_wanted = preview.gpu
                    self.builder = make_cloud_builder(preview.gpu)
                sig = (tuple((c.key, c.serial, id(c)) for c in cams), None if calib is None else id(calib.data),
                       preview.crop, tuple(preview.crop_min_m), tuple(preview.crop_max_m))
                if sig != self._signature:
                    self._setup(cams, calib, preview)
                    self._signature = sig
                    last_sets = None
                sets, _ = match_latest(cams, "depth")
                ids = tuple((k, id(fs)) for k, fs in sorted(sets.items()))
                if ids == last_sets:                    # nothing new from the cameras yet
                    time.sleep(0.003)
                    continue
                last_sets = ids
                thumbs = t0 - last_thumbs >= 0.2        # camera images in the viewer: 5 per second is plenty
                last_thumbs = t0 if thumbs else last_thumbs
                total = 0
                tb = ts = ti = 0.0
                for i, cam in enumerate(cams):
                    fs = sets.get(cam.key)
                    if fs is None or "depth" not in cam.info.get("intrinsics", {}):
                        continue
                    cfs = fs if fs.color is not None else nearest_with(cam, "color", fs.timestamp_ms)
                    color = cfs.color if cfs is not None else None
                    # with a calibration: world coordinates (cropped to the box when the world is the board);
                    # without: the camera's color frame, logged under the camera's (static) pose
                    calibrated = calib is not None and calib.T_world_from_color(cam.key) is not None
                    crop_box = (preview.crop_min_m, preview.crop_max_m) \
                        if calibrated and calib.world_is_board and preview.crop else None
                    t1 = time.perf_counter()
                    pts, rgb, radii = self.builder.build(
                        cam.info, fs.depth, self._pose(cam, calib, i) if calibrated else None, color, fs.ir_left,
                        max(1, int(preview.cloud_decimate)), preview.depth_min_m, preview.depth_max_m,
                        calib.refined_intrinsics(cam.key) if calib is not None else None, crop_box,
                        max(0.1, preview.point_size))
                    t2 = time.perf_counter()
                    path = f"world/points/{cam.key}" if calibrated else f"world/{cam.key}/points"
                    self.rec.log(path, rr.Points3D(pts, colors=rgb, radii=radii), static=True)
                    t3 = time.perf_counter()
                    tb, ts = tb + t2 - t1, ts + t3 - t2
                    total += len(pts)
                    if color is not None and thumbs:
                        small = cv2.resize(color, (IMAGE_WIDTH, round(color.shape[0] * IMAGE_WIDTH / color.shape[1])),
                                           interpolation=cv2.INTER_AREA)
                        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok:
                            self.rec.log(f"world/{cam.key}/image",
                                         rr.EncodedImage(contents=jpg.tobytes(), media_type="image/jpeg"), static=True)
                    ti += time.perf_counter() - t3
                for k, v in (("build", tb), ("send", ts), ("images", ti), ("total", time.time() - t0)):
                    self.timing_ms[k] = 0.8 * self.timing_ms[k] + 0.2 * v * 1000
                self.points = total
                self.updates += 1
                self._times.append(time.time())
                self.rate_hz = (len(self._times) - 1) / max(1e-3, self._times[-1] - self._times[0]) \
                    if len(self._times) > 1 else 0.0
                self.error = None
            except Exception as e:  # noqa: BLE001
                self.error = repr(e)
            # at most cloud_rate_hz, and never busy more than about half the time (the camera threads need the CPU)
            busy = time.time() - t0
            period = 1.0 / max(0.5, float(self.source()["preview"].cloud_rate_hz))
            self._sleep(max(0.002, period - busy, busy))

    def _sleep(self, seconds: float):
        """Sleep, waking early when closed. time.sleep, not Event.wait: on Windows a timed Event.wait only wakes
        in ~15.6 ms steps, which cost the view a third of its updates."""
        end = time.time() + seconds
        while not self.stop_event.is_set():
            left = end - time.time()
            if left <= 0:
                return
            time.sleep(min(left, 0.05))
