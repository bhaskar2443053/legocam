"""Publishing the cameras as ROS 2 topics.

ROS 2 is installed in WSL (Ubuntu 24.04, Jazzy), not on Windows, so the app starts small ROS 2 nodes there
(legocam/ros_bridge.py, with ROS 2's own Python) through wsl.exe: one per camera, so the cameras publish in parallel,
and one for the fused point cloud. Each gets its camera's newest frames over its stdin (~1 GB/s per pipe here).
Nothing here can slow the cameras or a recording: each node gets the newest frame of each stream when it is ready
for one; frames it is too slow for are skipped for ROS only.

Topics (namespace /legocam by default; names as in Intel's realsense-ros driver):

    /legocam/cam1/color/image_raw              sensor_msgs/Image bgr8     (or .../image_raw/compressed: JPEG)
    /legocam/cam1/color/camera_info            sensor_msgs/CameraInfo     (same stamp as the image)
    /legocam/cam1/depth/image_rect_raw         sensor_msgs/Image 16UC1, millimetres, 0 = no depth
    /legocam/cam1/depth/camera_info
    /legocam/cam1/infra1/image_rect_raw        mono8, left IR (pixel-aligned with depth); infra2 = right IR
    /legocam/points                            sensor_msgs/PointCloud2 x y z rgb, all cameras fused, world frame
    /tf_static                                 legocam_world -> legocam_camN_color_optical_frame (calibration),
                                               color optical -> depth / infra1 / infra2 optical (factory)

Stamps: each frame's camera timestamp in the host clock (librealsense global time, ns since 1970), so frames of the
three cameras can be matched in ROS (message_filters ApproximateTime) the same way sync.csv matches them.
"""
from __future__ import annotations

import json
import re
import shlex
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

BRIDGE_SCRIPT = Path(__file__).with_name("ros_bridge.py")
IMAGE_STREAMS = ("color", "depth", "ir_left", "ir_right")
OPTICAL = {"color": "color", "depth": "depth", "ir_left": "infra1", "ir_right": "infra2"}
ENCODING = {"color": "bgr8", "depth": "16UC1", "ir_left": "mono8", "ir_right": "mono8"}
JPEG_FORMAT = "bgr8; jpeg compressed bgr8"                  # as compressed_image_transport writes it
RATES = {"every camera frame": 0.0, "15 per second": 15.0, "10 per second": 10.0, "5 per second": 5.0,
         "2 per second": 2.0, "1 per second": 1.0}


# --------------------------------------------------------------------------- #
# names and static data
# --------------------------------------------------------------------------- #
def clean_namespace(ns: str) -> str:
    parts = [re.sub(r"[^A-Za-z0-9_]", "_", p) for p in str(ns).split("/") if p]
    parts = [p if not p[0].isdigit() else "_" + p for p in parts]
    return "/" + "/".join(parts) if parts else ""


def frame_prefix(ns: str) -> str:
    """legocam_ for /legocam: frame names are global in TF, so they carry the namespace."""
    ns = clean_namespace(ns)
    return ns.strip("/").replace("/", "_") + "_" if ns else ""


def frame_id(ns: str, key: str, stream: str) -> str:
    return f"{frame_prefix(ns)}{key}_{OPTICAL[stream]}_optical_frame"


def node_name(ns: str, part: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", f"{frame_prefix(ns) or 'legocam_'}{part}")


def image_topic(ns: str, key: str, stream: str, jpeg: bool = False) -> str:
    base = f"{clean_namespace(ns)}/{key}/{OPTICAL[stream]}"
    if stream == "color":
        return base + "/image_raw" + ("/compressed" if jpeg else "")
    return base + "/image_rect_raw"


def camera_info(intr: dict, refined=None, Tx: float = 0.0) -> dict:
    """CameraInfo fields: the factory intrinsics, or the calibration's refined ones when they are for this size."""
    w, h = int(intr["width"]), int(intr["height"])
    K = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]], float)
    d = [float(c) for c in (list(intr.get("coeffs", [])) + [0.0] * 5)[:5]]
    if refined is not None and tuple(refined[2]) == (w, h):
        K, d = np.asarray(refined[0], float), [float(c) for c in refined[1]]
    P = np.zeros((3, 4))
    P[:, :3] = K
    P[0, 3] = Tx
    return {"width": w, "height": h, "distortion_model": "plumb_bob", "d": d, "k": K.ravel().tolist(),
            "r": np.eye(3).ravel().tolist(), "p": P.ravel().tolist()}


def tf_entry(parent: str, child: str, T) -> dict:
    from scipy.spatial.transform import Rotation
    T = np.asarray(T, float)
    return {"parent": parent, "child": child, "t": T[:3, 3].tolist(),
            "q": Rotation.from_matrix(T[:3, :3]).as_quat().tolist()}       # x y z w


def camera_setup(cam, calib, ros, streams: list[str]) -> dict:
    """The setup message of one camera's node: its topics, camera infos and static transforms."""
    ns, key, info = ros.namespace, cam.key, cam.info
    intr = info.get("intrinsics", {})
    out = {}
    for s in streams:
        jpeg = s == "color" and ros.color_jpeg
        Tx = 0.0
        if s == "ir_right" and "T_color_from_ir_left" in info and "T_color_from_ir_right" in info:
            T_lr = np.linalg.inv(np.asarray(info["T_color_from_ir_left"])) @ np.asarray(info["T_color_from_ir_right"])
            Tx = -float(intr[s]["fx"]) * float(T_lr[0, 3])          # ROS stereo: P[0,3] = -fx * baseline
        refined = calib.refined_intrinsics(key) if calib is not None and s == "color" else None
        out[s] = {"topic": image_topic(ns, key, s, jpeg), "type": "compressed" if jpeg else "image",
                  "frame": frame_id(ns, key, s), "info_topic": f"{clean_namespace(ns)}/{key}/{OPTICAL[s]}/camera_info",
                  "info": camera_info(intr[s], refined, Tx)}
    tf = []
    color = frame_id(ns, key, "color")
    T_wc = calib.T_world_from_color(key) if calib is not None else None
    if T_wc is not None:
        tf.append(tf_entry(ros.world_frame, color, T_wc))
    for s in ("depth", "ir_left", "ir_right"):
        T = info.get("T_color_from_depth" if s == "depth" else f"T_color_from_{s}")
        if s in intr and T is not None:
            tf.append(tf_entry(color, frame_id(ns, key, s), T))
    return {"k": "setup", "streams": out, "tf_static": tf, "reliable": bool(ros.reliable), "depth": 2}


def stamp_ns(fs, stream: str) -> int:
    """The frame's own timestamp when it is in the host clock, else the frame set's (host arrival) time."""
    m = fs.meta.get(stream, {})
    ms = m["ts_ms"] if "ts_ms" in m and m.get("domain") not in (None, "hardware_clock") else fs.timestamp_ms
    return int(round(ms * 1e6))


def pack_points(pts: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """(N, 4) float32: x y z and rgb as PCL packs it (0x00RRGGBB's bits in a float)."""
    out = np.empty((len(pts), 4), np.float32)
    out[:, :3] = pts
    c = rgb.astype(np.uint32)
    out[:, 3] = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
    return out


# --------------------------------------------------------------------------- #
# WSL process
# --------------------------------------------------------------------------- #
def wsl_path(path: str | Path) -> str:
    p = Path(path).resolve()
    if len(p.drive) != 2 or p.drive[1] != ":":
        raise ValueError(f"{p} is not on a drive WSL mounts under /mnt")
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def wsl_command(ros, name: str) -> list[str]:
    steps = [f"source {s}" for s in ros.setup] + [f"export ROS_DOMAIN_ID={int(ros.domain_id)}"]
    steps += [f"export {k}={shlex.quote(str(v))}" for k, v in dict(ros.env or {}).items()]
    steps.append(f"exec python3 -u {shlex.quote(wsl_path(BRIDGE_SCRIPT))} --name {name}")
    return ["wsl.exe", "-d", ros.distro, "-e", "bash", "-lc", " && ".join(steps)]


def dry_run_command(name: str) -> list[str]:
    """The bridge without ROS, on Windows: for tests."""
    return [sys.executable, "-u", str(BRIDGE_SCRIPT), "--dry-run", "--name", name]


def _text(line: bytes) -> str:
    if b"\x00" in line:                                     # wsl.exe's own messages are UTF-16
        line = line.replace(b"\x00", b"")
    return line.decode("utf-8", "replace").strip()


class Bridge:
    """One bridge process and the pipe to it."""

    def __init__(self, name: str, command: list[str]):
        self.name = name
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.hello: dict | None = None
        self.stats: dict = {}                               # last "stats" (or "bye") message
        self.errors: deque[str] = deque(maxlen=5)
        self.log: deque[str] = deque(maxlen=20)             # anything else it printed
        self.dead: str | None = None
        self.sent_bytes = 0
        self.clock_offset_ms: float | None = None           # WSL clock - Windows clock, over the last ~10 s
        self._offsets: deque[float] = deque(maxlen=10)      # (WSL re-syncs its clock now and then: keep it recent)
        threading.Thread(target=self._read_out, daemon=True, name=f"ros-{name}-out").start()
        threading.Thread(target=self._read_err, daemon=True, name=f"ros-{name}-err").start()

    def _read_out(self):
        for raw in self.proc.stdout:
            line = _text(raw)
            if not line.startswith("{"):
                if line:
                    self.log.append(line)
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.log.append(line)
                continue
            kind = msg.get("k")
            if kind == "hello":
                self.hello = msg
            elif kind in ("stats", "bye"):
                self.stats = msg
                if "now_ns" in msg:                         # sent before it arrived: the largest is closest
                    self._offsets.append((msg["now_ns"] - time.time_ns()) / 1e6)
                    self.clock_offset_ms = max(self._offsets)
            elif kind == "err":
                self.errors.append(msg.get("message", ""))

    def _read_err(self):
        for raw in self.proc.stderr:
            line = _text(raw)
            if line:
                self.log.append(line)

    @property
    def alive(self) -> bool:
        return self.dead is None and self.proc.poll() is None

    def send(self, header: dict, payload=None) -> bool:
        mv = None if payload is None else memoryview(np.ascontiguousarray(payload)).cast("B")
        header["n"] = 0 if mv is None else mv.nbytes
        h = json.dumps(header, separators=(",", ":")).encode()
        try:
            self._write(memoryview(struct.pack("<I", len(h)) + h))
            if mv is not None:
                self._write(mv)
        except (OSError, ValueError) as e:
            self.dead = f"the ROS node stopped ({e.__class__.__name__})"
            return False
        self.sent_bytes += 4 + len(h) + header["n"]
        return True

    def _write(self, mv: memoryview):
        while len(mv):
            k = self.proc.stdin.write(mv)
            mv = mv[k or 0:]

    def problem(self) -> str | None:
        """Why this node is not publishing (None while it runs)."""
        if self.alive:
            return None
        if self.errors:
            return self.errors[-1]
        tail = [line for line in self.log if line][-2:]
        return self.dead or ("; ".join(tail) if tail else f"the ROS node exited (code {self.proc.poll()})")

    def close(self, timeout: float = 3.0):
        try:
            self.proc.stdin.close()                         # the node exits at the end of its input
        except OSError:
            pass
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# --------------------------------------------------------------------------- #
# senders
# --------------------------------------------------------------------------- #
class _Channel(threading.Thread):
    def __init__(self, pub: "RosPublisher", part: str, after: "_Channel | None" = None):
        super().__init__(daemon=True, name=f"ros-{part}")
        self.pub, self.part, self.after = pub, part, after
        self.up = threading.Event()                         # its node is running (or failed to start)
        self.bridge: Bridge | None = None
        self.note = ""                                      # why nothing is published right now
        self.error: str | None = None
        self._sig = None

    def run(self):
        # one node at a time: ROS 2 nodes (DDS participants) that start at the same moment on one machine can end
        # up unreachable for each other or for other nodes (seen here with Fast DDS: a topic never arrived)
        if self.after is not None:
            while not self.after.up.wait(0.1):
                if self.pub.stop_event.is_set():
                    return
        ros = self.pub.source()["ros"]
        name = node_name(ros.namespace, self.part)
        try:
            self.bridge = Bridge(name, self.pub.command(ros, name))
        except Exception as e:  # noqa: BLE001
            self.error = f"could not start WSL: {e}"
            self.up.set()
            return
        t = time.time()
        while self.bridge.hello is None and self.bridge.alive and time.time() - t < 30 \
                and not self.pub.stop_event.is_set():
            time.sleep(0.05)
        self.up.set()
        while not self.pub.stop_event.is_set():
            if not self.bridge.alive:
                time.sleep(0.2)
                continue
            try:
                busy = self.step(self.pub.source())
                self.error = None
            except Exception as e:  # noqa: BLE001
                self.error = repr(e)
                busy = False
                time.sleep(0.2)
            if not busy:
                time.sleep(0.002)

    def step(self, st: dict) -> bool:
        raise NotImplementedError

    @staticmethod
    def due(last_t: float, rate_hz: float, now: float) -> bool:
        return rate_hz <= 0 or now - last_t >= 0.9 / rate_hz


class CameraChannel(_Channel):
    """One camera's images and camera infos."""

    def __init__(self, pub, key: str, after=None):
        super().__init__(pub, key, after)
        self.key = key
        self.last: dict[str, object] = {}
        self.last_t: dict[str, float] = {}

    def step(self, st: dict) -> bool:
        ros, calib = st["ros"], st["calibration"]
        cam = next((c for c in st["cameras"] if c.key == self.key), None)
        if cam is None:
            self.note = "camera not streaming"
            time.sleep(0.05)
            return False
        intr = cam.info.get("intrinsics", {})
        streams = [s for s in IMAGE_STREAMS if s in ros.streams and s in intr]
        missing = [s for s in IMAGE_STREAMS if s in ros.streams and s not in intr]
        self.note = ("not streaming: " + ", ".join(missing)) if missing else ""
        sig = (id(cam), ros.namespace, tuple(streams), ros.color_jpeg, ros.reliable, ros.world_frame,
               None if calib is None else id(calib.data))
        if sig != self._sig:
            if not self.bridge.send(camera_setup(cam, calib, ros, streams)):
                return False
            self._sig, self.last, self.last_t = sig, {}, {}
        now, sent = time.time(), False
        for s in streams:
            fs = cam.latest_with(s)
            if fs is None or fs is self.last.get(s) or not self.due(self.last_t.get(s, 0.0), ros.rate_hz, now):
                continue
            self.last[s], self.last_t[s] = fs, now
            self.send_image(cam, s, fs, ros)
            sent = True
        return sent

    def send_image(self, cam, s: str, fs, ros):
        img = fs.get(s)
        h = {"k": "data", "s": s, "t": stamp_ns(fs, s)}
        if s == "color" and ros.color_jpeg:
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(ros.jpeg_quality)])
            if ok:
                self.bridge.send({**h, "format": JPEG_FORMAT}, jpg)
            return
        if s == "depth":
            scale = float(cam.info.get("depth_scale", 0.001))
            if abs(scale - 0.001) > 1e-9:                        # ROS 16UC1 depth is millimetres
                img = np.clip(np.rint(img * (scale * 1000.0)), 0, 65535).astype(np.uint16)
        img = np.ascontiguousarray(img)
        self.bridge.send({**h, "w": img.shape[1], "h": img.shape[0], "enc": ENCODING[s], "step": img.strides[0]},
                         img)


class CloudChannel(_Channel):
    """All cameras' points in the world frame, as one PointCloud2 (needs a calibration)."""

    def __init__(self, pub, after=None):
        super().__init__(pub, "points", after)
        self.builder = None
        self._gpu = None
        self._ids = None
        self._t = 0.0
        self.points = 0

    def step(self, st: dict) -> bool:
        from .pointcloud import make_cloud_builder
        from .sync import match_latest, nearest_with
        ros, calib, preview, cams = st["ros"], st["calibration"], st["preview"], st["cameras"]
        if "points" not in ros.streams:
            self.note = ""
            time.sleep(0.1)
            return False
        if calib is None:
            self.note = "point cloud: needs a calibration (Calibrate tab)"
            time.sleep(0.2)
            return False
        self.note = ""
        sig = (ros.namespace, ros.reliable, ros.world_frame)
        if sig != self._sig:
            setup = {"k": "setup", "reliable": bool(ros.reliable), "depth": 2,
                     "streams": {"points": {"topic": f"{clean_namespace(ros.namespace)}/points", "type": "points",
                                            "frame": ros.world_frame}}}
            if not self.bridge.send(setup):
                return False
            self._sig = sig
        now = time.time()
        if not self.due(self._t, ros.rate_hz, now):
            return False
        sets, _ = match_latest(cams, "depth")
        ids = tuple((k, id(fs)) for k, fs in sorted(sets.items()))
        if not sets or ids == self._ids:
            return False
        if self.builder is None or self._gpu != preview.gpu:
            self._gpu, self.builder = preview.gpu, make_cloud_builder(preview.gpu)
        t0 = time.perf_counter()
        parts, stamps = [], []
        for cam in cams:
            fs = sets.get(cam.key)
            T = calib.T_world_from_color(cam.key)
            if fs is None or T is None or "depth" not in cam.info.get("intrinsics", {}):
                continue
            cfs = fs if fs.color is not None else nearest_with(cam, "color", fs.timestamp_ms)
            box = (preview.crop_min_m, preview.crop_max_m) if calib.world_is_board and preview.crop else None
            pts, rgb, _ = self.builder.build(cam.info, fs.depth, T, cfs.color if cfs is not None else None,
                                             fs.ir_left, max(1, int(preview.cloud_decimate)), preview.depth_min_m,
                                             preview.depth_max_m, calib.refined_intrinsics(cam.key), box, None)
            parts.append(pack_points(pts, rgb))
            stamps.append(stamp_ns(fs, "depth"))
        self._ids, self._t = ids, now
        if not parts:
            return False
        cloud = np.concatenate(parts)
        self.points = len(cloud)
        self.bridge.send({"k": "data", "s": "points", "t": max(stamps), "points": len(cloud)}, cloud)
        busy = time.perf_counter() - t0
        time.sleep(min(busy, 0.2))                         # busy at most about half the time (CPU builder)
        return True


# --------------------------------------------------------------------------- #
class RosPublisher:
    """Publishes the cameras as ROS 2 topics until close(). source() -> {"cameras": [CameraWorker] (streaming),
    "calibration": Calibration | None, "preview": PreviewConfig, "ros": RosConfig}, read live: stream, rate and
    namespace changes apply without a restart; a new domain ID or distro needs a new RosPublisher."""

    def __init__(self, source: Callable[[], dict], keys: list[str],
                 command: Callable[[object, str], list[str]] | None = None):
        self.source = source
        self.command = command or wsl_command
        self.stop_event = threading.Event()
        ros = source()["ros"]
        self.domain_id, self.distro = int(ros.domain_id), ros.distro
        self.channels: list[_Channel] = []
        for k in keys:
            self.channels.append(CameraChannel(self, k, self.channels[-1] if self.channels else None))
        self.channels.append(CloudChannel(self, self.channels[-1] if self.channels else None))
        for c in self.channels:
            c.start()

    def close(self):
        self.stop_event.set()
        for c in self.channels:
            c.join(timeout=2)
        for c in self.channels:
            if c.bridge is not None:
                c.bridge.close()

    def status(self) -> dict:
        """For the UI: the ROS side (distro, domain, middleware), every topic with its rate, data rate and
        subscribers, and problems."""
        hello, topics, problems, notes = None, [], [], []
        for c in self.channels:
            b = c.bridge
            if c.error:
                problems.append(f"{c.part}: {c.error}")
            if c.note:
                notes.append(f"{c.part}: {c.note}" if c.part != "points" else c.note)
            if b is None:
                continue
            hello = hello or b.hello
            p = b.problem()
            if p:
                problems.append(f"{c.part}: {p}")
            elif b.errors:
                problems.append(f"{c.part}: {b.errors[-1]}")
            for name, s in sorted(b.stats.get("streams", {}).items()):
                if "topic" not in s:
                    continue
                topics.append({"topic": s["topic"], "type": s.get("type", ""), "hz": s.get("hz", 0.0),
                               "mbps": s.get("mbps", 0.0), "subs": s.get("subs", 0), "lag_ms": s.get("lag_ms")})
                if s.get("info_topic"):
                    topics.append({"topic": s["info_topic"], "type": "info", "hz": s.get("hz", 0.0), "mbps": 0.0,
                                   "subs": None, "lag_ms": None})
        starting = hello is None and not problems
        offsets = [c.bridge.clock_offset_ms for c in self.channels if c.bridge and c.bridge.clock_offset_ms is not None]
        clock = max(offsets) if offsets else None
        if clock is not None and abs(clock) > 10:
            notes.append(f"WSL's clock is {abs(clock):.0f} ms {'behind' if clock < 0 else 'ahead of'} Windows "
                         f"(stamps are Windows time, as in the recordings)")
        return {"hello": hello, "starting": starting, "topics": topics, "problems": problems, "notes": notes,
                "clock_offset_ms": clock,
                "hz": sum(t["hz"] for t in topics if t["type"] != "info"),
                "mbps": sum(t["mbps"] for t in topics)}
