"""What every camera worker (RealSense or simulated) provides: a thread that publishes FrameSets."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

STREAMS = ("color", "depth", "ir_left", "ir_right")


@dataclass
class FrameSet:
    """The frames one camera delivered together (librealsense pairs color/depth/IR of one device by time).

    Streams that did not deliver a new frame are None (a repeated frame is never handed on twice)."""
    key: str
    seq: int                         # running count per camera since the stream started
    t_host: float                    # time.time() when the frame set arrived (s)
    timestamp_ms: float              # time used to match cameras (host-clock ms; see CameraWorker docs)
    color: np.ndarray | None = None  # (h, w, 3) uint8 BGR
    depth: np.ndarray | None = None  # (h, w) uint16, metres = value * depth_scale
    ir_left: np.ndarray | None = None   # (h, w) uint8, pixel-aligned with depth
    ir_right: np.ndarray | None = None
    meta: dict = field(default_factory=dict)   # stream -> {"frame": n, "ts_ms": t, "domain": ..., ...}

    def get(self, stream: str) -> np.ndarray | None:
        return getattr(self, stream)

    @property
    def streams(self) -> list[str]:
        return [s for s in STREAMS if getattr(self, s) is not None]


class CameraWorker(threading.Thread):
    """Base class. Subclasses fill `info` and call `publish()` for every new FrameSet.

    `info` (filled when the stream starts):
        key, serial, label, name, firmware, usb, fps
        intrinsics: {stream: {width, height, fx, fy, ppx, ppy, model, coeffs}}
        depth_scale: metres per depth unit
        T_color_from_depth, T_color_from_ir_left, T_color_from_ir_right: 4x4 lists (factory extrinsics)
        metadata: bool, frame metadata (hardware timestamps) available
        notes: list of warnings for the UI
    """
    backend = "base"

    def __init__(self, key: str, serial: str, label: str = ""):
        super().__init__(daemon=True, name=f"camera-{key}")
        self.key, self.serial, self.label = key, serial, label or key
        self.lock = threading.Lock()
        self.ring: deque[FrameSet] = deque(maxlen=30)
        self.listeners: list[Callable[[FrameSet], None]] = []
        self.info: dict = {"key": key, "serial": serial, "label": self.label, "notes": []}
        self.status = "starting"
        self.error: str | None = None
        self.ready = threading.Event()        # set once streaming (or failed)
        self.stop_event = threading.Event()
        self.frame_gaps = {s: 0 for s in STREAMS}
        self.listener_errors = 0
        self._arrivals: deque[float] = deque(maxlen=60)

    # -- producer side ------------------------------------------------------ #
    def publish(self, fs: FrameSet):
        with self.lock:
            self.ring.append(fs)
            self._arrivals.append(fs.t_host)
        for listener in list(self.listeners):
            try:
                listener(fs)
            except Exception:  # noqa: BLE001  (a slow/broken consumer must never stop the camera)
                self.listener_errors += 1

    def note(self, msg: str):
        if msg not in self.info["notes"]:
            self.info["notes"].append(msg)
        try:
            print(f"[{self.key} {self.serial}] {msg}", flush=True)
        except Exception:  # noqa: BLE001  (no console / unencodable character)
            pass

    # -- consumer side ------------------------------------------------------ #
    def latest(self) -> FrameSet | None:
        with self.lock:
            return self.ring[-1] if self.ring else None

    def recent(self) -> list[FrameSet]:
        with self.lock:
            return list(self.ring)

    def latest_with(self, stream: str) -> FrameSet | None:
        """Newest frame set that contains `stream`."""
        with self.lock:
            for fs in reversed(self.ring):
                if fs.get(stream) is not None:
                    return fs
        return None

    @property
    def fps(self) -> float:
        with self.lock:
            a = list(self._arrivals)
        if len(a) < 3 or a[-1] <= a[0]:
            return 0.0
        if time.time() - a[-1] > 1.0:
            return 0.0
        return (len(a) - 1) / (a[-1] - a[0])

    def set_sensors(self, sensors):
        """Apply exposure/projector settings live (subclasses)."""

    def stop(self, timeout: float = 5.0):
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=timeout)
