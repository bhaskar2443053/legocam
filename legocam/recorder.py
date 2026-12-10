"""Records all cameras to one folder: every frame as it arrives (lossless depth/IR), paired into sync.csv at the end.

<recording>/
  session.json            settings, cameras (serials, intrinsics, depth scale, factory extrinsics), counts, sync stats
  calibration.json        copy of the calibration in use (if any)
  sync.csv                frame sets: one row per frame of the reference camera, index of each camera's nearest frame
  cam1/frames.csv         one row per frame set: index, host time, timestamp, per-stream frame numbers / timestamps
  cam1/color/000000.jpg   (or .png)
  cam1/color.mkv          (or, with color_format="video": H.264 video; frames.csv links each row to its video frame)
  cam1/depth/000000.png   16-bit, metres = value * depth_scale
  cam1/ir_left/000000.png 8-bit, pixel-aligned with depth
  ...

Images are encoded on a thread pool, color video on one thread per camera (see video.py); the cameras never wait
for the disk. If writing falls behind, frame sets are dropped and counted (session.json and the UI show it).
Read recordings with legocam.recording.Recording.
"""
from __future__ import annotations

import csv
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2

from .camera import STREAMS, CameraWorker, FrameSet
from .files import imwrite, write_json
from .sync import write_sync_csv

CSV_COLUMNS = (["index", "t_host_s", "timestamp_ms", "files"]
               + [f"{s}_{c}" for s in STREAMS for c in ("frame", "ts_ms", "sensor_ts_us", "exposure", "gain")]
               + ["color_video_frame", "color_video_pts_ms"])


class Recorder:
    def __init__(self, folder: str | Path, cameras: list[CameraWorker], *, save_streams=STREAMS,
                 color_format: str = "jpg", jpeg_quality: int = 95, png_compression: int = 1,
                 meta: dict | None = None, calibration_file: str | Path | None = None, reference: str | None = None,
                 fps: float = 30.0, workers: int | None = None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.cameras = list(cameras)
        self.keys = [c.key for c in self.cameras]
        self.save_streams = tuple(s for s in STREAMS if s in save_streams)
        self.color_format = color_format.lower() if color_format.lower() in ("jpg", "png", "video") else "jpg"
        self.color_ext = "png" if self.color_format == "png" else "jpg"
        self.color_params = ([cv2.IMWRITE_PNG_COMPRESSION, png_compression] if self.color_ext == "png"
                             else [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        self.png_params = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
        self.meta = dict(meta or {})
        self.reference = reference if reference in self.keys else self.keys[0]
        self.fps = fps
        self.lock = threading.Lock()
        self.counts = {k: 0 for k in self.keys}
        self.written = {k: 0 for k in self.keys}
        self.dropped = {k: 0 for k in self.keys}
        self.bytes = 0
        self.errors = 0
        self.last_error: str | None = None
        self.sync_stats: dict | None = None
        self.video_stats: dict | None = None
        self._dirs: set[Path] = set()
        self._csv_files, self._csv = {}, {}
        for k in self.keys:
            (self.folder / k).mkdir()
            f = open(self.folder / k / "frames.csv", "w", newline="")
            self._csv_files[k] = f
            self._csv[k] = csv.writer(f)
            self._csv[k].writerow(CSV_COLUMNS)
        n = workers or max(2, min(8, (os.cpu_count() or 4) - 2))
        self.pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="rec")
        self.slots = threading.BoundedSemaphore(6 * n)       # frame sets in flight (bounded memory)
        self.videos = {}                                     # camera -> VideoWriter (color as video)
        if self.color_format == "video" and "color" in self.save_streams:
            try:
                from .video import VideoWriter
                for c in self.cameras:
                    ci = c.info.get("intrinsics", {}).get("color")
                    if ci:
                        self.videos[c.key] = VideoWriter(self.folder / c.key / "color.mkv", ci["width"],
                                                         ci["height"], fps)
            except Exception:
                for v in self.videos.values():
                    v.close()
                for f in self._csv_files.values():
                    f.close()
                self.pool.shutdown(wait=False)
                raise
        self.calibration_file = Path(calibration_file) if calibration_file else None
        if self.calibration_file and self.calibration_file.exists():
            shutil.copy2(self.calibration_file, self.folder / "calibration.json")
        self.t_start = time.time()
        self.t_stop: float | None = None
        self.active = True
        self._last_frame = {k: {} for k in self.keys}       # stream -> last frame number seen while recording
        self._skipped = {k: {} for k in self.keys}          # stream -> frames the camera skipped while recording
        self._write_session(final=False)
        for cam in self.cameras:
            cam.listeners.append(self.push)

    # -- called by camera threads ------------------------------------------- #
    def push(self, fs: FrameSet):
        if not self.active or fs.key not in self.counts:
            return
        last, skipped = self._last_frame[fs.key], self._skipped[fs.key]     # only this camera's thread writes these
        for s, m in fs.meta.items():
            n = m.get("frame")
            if n is None:
                continue
            if s in last and n > last[s] + 1:
                skipped[s] = skipped.get(s, 0) + n - last[s] - 1
            last[s] = n
        streams = [s for s in self.save_streams if fs.get(s) is not None]
        if not streams:
            return
        video = self.videos.get(fs.key) if "color" in streams else None
        if not self.slots.acquire(blocking=False):
            with self.lock:
                self.dropped[fs.key] += 1
            return
        if video is not None and video.full():              # this camera's encoder is behind: drop the whole set
            self.slots.release()
            with self.lock:
                self.dropped[fs.key] += 1
            return
        with self.lock:
            idx = self.counts[fs.key]
            self.counts[fs.key] += 1
            row = [idx, f"{fs.t_host:.6f}", f"{fs.timestamp_ms:.3f}", " ".join(streams)]
            for s in STREAMS:
                m = fs.meta.get(s, {}) if s in streams else {}
                row += [m.get("frame", ""), f"{m['ts_ms']:.3f}" if "ts_ms" in m else "", m.get("sensor_ts_us", ""),
                        m.get("exposure", ""), m.get("gain", "")]
            if video is not None:
                vframe, pts = video.next_frame(fs.timestamp_ms)
                row += [vframe, pts]
            self._csv[fs.key].writerow(row)
        if video is not None:
            video.put(fs.color, pts)                        # never full here: only this camera's thread puts
            streams = [s for s in streams if s != "color"]
            if not streams:
                with self.lock:
                    self.written[fs.key] += 1
                self.slots.release()
                return
        self.pool.submit(self._write, fs, idx, streams)

    def _write(self, fs: FrameSet, idx: int, streams: list[str]):
        try:
            total = 0
            for s in streams:
                d = self.folder / fs.key / s
                if d not in self._dirs:
                    d.mkdir(exist_ok=True)
                    self._dirs.add(d)
                if s == "color":
                    total += imwrite(d / f"{idx:06d}.{self.color_ext}", fs.color, self.color_params)
                else:
                    total += imwrite(d / f"{idx:06d}.png", fs.get(s), self.png_params)
            with self.lock:
                self.bytes += total
                self.written[fs.key] += 1
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.errors += 1
                self.last_error = repr(e)
        finally:
            self.slots.release()

    # -- control ------------------------------------------------------------ #
    @property
    def elapsed(self) -> float:
        return (self.t_stop or time.time()) - self.t_start

    def skipped(self) -> dict[str, dict[str, int]]:
        """Frames each camera stream skipped (numbered by the camera, never delivered to us) while recording."""
        return {k: {s: v.get(s, 0) for s in self._last_frame[k]} for k, v in self._skipped.items()}

    def stats(self) -> dict:
        video_bytes = sum(v.bytes for v in self.videos.values())
        video_errors = sum(v.errors for v in self.videos.values())
        skipped = {k: max(v.values(), default=0) for k, v in self.skipped().items()}
        with self.lock:
            return {"elapsed_s": self.elapsed, "frame_sets": dict(self.counts), "written": dict(self.written),
                    "dropped": dict(self.dropped), "skipped": skipped, "bytes": self.bytes + video_bytes,
                    "errors": self.errors + video_errors}

    def stop(self) -> dict:
        """Stop taking frames, finish writing, pair the frames (sync.csv) and write session.json."""
        self.active = False
        self.t_stop = time.time()
        for cam in self.cameras:
            try:
                cam.listeners.remove(self.push)
            except ValueError:
                pass
        self.pool.shutdown(wait=True)
        self.video_stats = {k: v.close() for k, v in self.videos.items()}
        for v in self.videos.values():
            if v.last_error:
                self.last_error = v.last_error
        for f in self._csv_files.values():
            f.close()
        self.sync_stats = write_sync_csv(self.folder, self.keys, self.reference, self.fps)
        self._write_session(final=True)
        return self.stats() | {"sync": self.sync_stats, "folder": str(self.folder)}

    def _write_session(self, final: bool):
        cams = {}
        skipped = self.skipped()
        for c in self.cameras:
            cams[c.key] = {**c.info, "skipped_frames": skipped[c.key]}         # per stream, while recording
        value = {
            "app": "legocam",
            "started": datetime.fromtimestamp(self.t_start).astimezone().isoformat(timespec="seconds"),
            "finished": final,
            "duration_s": round(self.elapsed, 3),
            "reference_camera": self.reference,
            "saved_streams": list(self.save_streams),
            "color_format": self.color_format,
            "cameras": cams,
            "calibration": "calibration.json" if (self.folder / "calibration.json").exists() else None,
            "conventions": {
                "depth": "uint16 PNG; metres = value * cameras.<key>.depth_scale; 0 = no depth",
                "ir": "uint8 PNG, pixel-aligned with depth (left IR = depth camera frame)",
                "timestamp_ms": "host-clock ms (librealsense global time); see cameras.<key>.timestamp_domain",
                "transforms": "T_a_from_b @ p_b = p_a, metres, OpenCV optical axes (x right, y down, z forward)",
            },
            **self.meta,
        }
        if final:
            value.update(counts=self.stats(), sync=self.sync_stats, last_error=self.last_error)
            if self.video_stats:
                value["color_video"] = self.video_stats
        write_json(self.folder / "session.json", value)


def new_recording_folder(root: str | Path, name: str = "") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name.strip())
    return Path(root) / (f"{stamp}_{safe}" if safe else stamp)
