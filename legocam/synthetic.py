"""Simulated D435 rig: a table with LEGO-sized bricks and the ChArUco board, seen by three RGB-D cameras.

Color is rendered from the color camera, depth and IR from the depth camera 15 mm beside it (like a D435), by ray
casting. The app runs on it with --synthetic, and the tests use it to check calibration and point clouds against known
camera poses. World frame of the scene = the world frame the calibration defines with the board flat on the table:
origin at the bottom-left corner of the board's checker grid, X right, Y up the page, Z up, table at z = 0.
"""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .board import Board
from .camera import CameraWorker, FrameSet
from .config import BoardConfig, Config, SensorConfig, StreamConfig
from .geometry import inv_T, make_T

T_COLOR_FROM_DEPTH = make_T(Rotation.from_euler("xyz", [0.1, -0.15, 0.05], degrees=True).as_matrix(),
                            (0.0150, 0.0001, 0.0000))
T_DEPTH_FROM_IR_RIGHT = make_T(np.eye(3), (0.050, 0.0, 0.0))
BOARD_LIFT_M = 0.001          # the board (paper on a 1 mm plate) lies on the table: set board.thickness_m = 0.001


@dataclass
class Brick:
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    bgr: tuple[int, int, int]


def default_bricks() -> list[Brick]:
    """LEGO bricks around the board (2x4 = 32 x 16 x 9.6 mm)."""
    def brick(x, y, z, sx, sy, sz, bgr):
        return Brick((x, y, z), (x + sx, y + sy, z + sz), bgr)
    return [brick(0.180, 0.040, 0.0, 0.032, 0.016, 0.0096, (40, 40, 200)),        # red 2x4
            brick(0.180, 0.040, 0.0096, 0.032, 0.016, 0.0096, (230, 230, 230)),   # white 2x4 on top
            brick(-0.070, 0.120, 0.0, 0.016, 0.032, 0.0096, (190, 90, 20)),       # blue 2x4, turned
            brick(0.200, 0.170, 0.0, 0.016, 0.016, 0.0192, (30, 200, 240)),       # yellow 2x2, two high
            brick(0.030, -0.060, 0.0, 0.048, 0.008, 0.0096, (60, 160, 40))]       # green 1x6


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """T_world_from_cam of an OpenCV camera at `eye` looking at `target`."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.column_stack([x, y, z]), eye)


def board_flat_pose(board: Board, xy=(0.0, 0.0), lift: float = BOARD_LIFT_M) -> np.ndarray:
    """T_world_from_board of the board lying face up with its grid's bottom-left corner at (x, y)."""
    _, h = board.size_m
    return make_T(np.diag([1.0, -1.0, -1.0]), (xy[0], xy[1] + h, lift))


def color_K(size) -> np.ndarray:
    w, h = size
    f = 0.709 * w                                         # D435 RGB: ~69 deg horizontal field of view
    return np.array([[f, 0, w / 2 + 0.004 * w], [0, f * 1.001, h / 2 - 0.003 * h], [0, 0, 1]])


def depth_K(size) -> np.ndarray:
    w, h = size
    f = 0.502 * w                                         # D435 depth: ~87 deg horizontal field of view
    return np.array([[f, 0, w / 2 - 0.003 * w], [0, f, h / 2 + 0.002 * h], [0, 0, 1]])


def intr_dict(K, size) -> dict:
    return {"width": int(size[0]), "height": int(size[1]), "fx": float(K[0, 0]), "fy": float(K[1, 1]),
            "ppx": float(K[0, 2]), "ppy": float(K[1, 2]), "model": "brown_conrady", "coeffs": [0.0] * 5}


def default_rig_poses(target=(0.075, 0.105, 0.0)) -> list[np.ndarray]:
    """Three cameras around the table, 0.65-0.75 m from the middle, looking down at ~40 degrees."""
    target = np.asarray(target, float)
    out = []
    for az, r, h in ((-90, 0.55, 0.45), (30, 0.60, 0.40), (150, 0.52, 0.50)):
        a = np.radians(az)
        out.append(look_at(target + [r * np.cos(a), r * np.sin(a), h], target))
    return out


def calibration_poses(board: Board, cams_T: list[np.ndarray], n: int, seed: int = 0,
                      target=(0.075, 0.105, 0.0)) -> list[np.ndarray]:
    """Board poses held over the table, each facing at least two of the cameras."""
    rng = np.random.default_rng(seed)
    w, h = board.size_m
    eyes = [T[:3, 3] for T in cams_T]
    out = []
    while len(out) < n:
        center = np.asarray(target) + rng.uniform([-0.06, -0.06, 0.03], [0.06, 0.06, 0.18])
        yaw = Rotation.from_euler("z", rng.uniform(0, 360), degrees=True)
        axis = rng.normal(size=3)
        axis[2] = 0
        tilt = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(rng.uniform(5, 35)))
        R = (tilt * yaw).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        normal = R @ [0, 0, -1.0]                             # printed face direction
        facing = sum(np.dot(normal, (e - center) / np.linalg.norm(e - center)) > np.cos(np.radians(62)) for e in eyes)
        if facing >= 2:
            out.append(make_T(R, center - R @ [w / 2, h / 2, 0]))
    return out


class Scene:
    def __init__(self, board_cfg: BoardConfig, bricks: list[Brick] | None = None):
        self.board = Board(board_cfg)
        self.ppm, self.margin = 3000.0, 0.012
        self.texture = cv2.GaussianBlur(self.board.image(self.ppm, self.margin), (0, 0), 0.8)
        self.T_world_from_board: np.ndarray | None = board_flat_pose(self.board)
        self.bricks = default_bricks() if bricks is None else bricks
        self.version = 0
        self.lock = threading.Lock()
        self._rays: dict = {}
        self._anim: threading.Thread | None = None
        self._anim_stop = threading.Event()

    def set_board(self, T_world_from_board: np.ndarray | None):
        with self.lock:
            self.T_world_from_board = None if T_world_from_board is None else np.asarray(T_world_from_board)
            self.version += 1

    def animate(self, poses: list[np.ndarray], dwell_s: float = 3.0):
        """Move the board through `poses` (then flat on the table), over and over, `dwell_s` seconds each."""
        self.stop_animation()
        self._anim_stop.clear()
        seq = list(poses) + [board_flat_pose(self.board)]

        def loop():
            i = 0
            while not self._anim_stop.wait(dwell_s if i else 0.0):
                self.set_board(seq[i % len(seq)])
                i += 1
        self._anim = threading.Thread(target=loop, daemon=True, name="scene-animation")
        self._anim.start()

    def stop_animation(self):
        self._anim_stop.set()

    def _dirs(self, K, size) -> np.ndarray:
        key = (tuple(np.round(K.ravel(), 6)), tuple(size))
        d = self._rays.get(key)
        if d is None:
            w, h = size
            u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
            self._rays[key] = d
        return d

    def render(self, K, size, T_world_from_cam) -> tuple[np.ndarray, np.ndarray]:
        """(BGR image uint8 (h, w, 3), depth along the optical axis in metres (h, w), inf = nothing)."""
        with self.lock:
            T_board = None if self.T_world_from_board is None else self.T_world_from_board.copy()
        w, h = size
        dirs = self._dirs(K, size)
        R, C = T_world_from_cam[:3, :3], T_world_from_cam[:3, 3]
        D = dirs @ R.T
        n = len(D)
        t_best = np.full(n, np.inf)
        col = np.zeros((n, 3))
        with np.errstate(divide="ignore", invalid="ignore"):
            # table z = 0
            t = -C[2] / D[:, 2]
            hit = (D[:, 2] < -1e-9) & (t > 0)
            P = C + t[hit, None] * D[hit]
            checker = (np.floor(P[:, 0] / 0.02) + np.floor(P[:, 1] / 0.02)) % 2
            base = 150 + 16 * checker + 10 * np.sin(P[:, 0] * 37) * np.cos(P[:, 1] * 29)
            col[hit] = np.stack([base * 0.80, base * 0.92, base], -1)
            t_best[hit] = t[hit]
            # bricks (axis-aligned boxes)
            light = np.array([0.3, -0.45, 0.84])
            light /= np.linalg.norm(light)
            for b in self.bricks:
                t1 = (np.asarray(b.lo) - C) / D
                t2 = (np.asarray(b.hi) - C) / D
                tn = np.minimum(t1, t2)
                tmin, tmax = np.nanmax(tn, axis=1), np.nanmin(np.maximum(t1, t2), axis=1)
                hit = (tmax >= tmin) & (tmin > 0) & (tmin < t_best)
                if not hit.any():
                    continue
                axis = np.nanargmax(tn[hit], axis=1)
                normal = np.zeros((hit.sum(), 3))
                normal[np.arange(len(axis)), axis] = -np.sign(D[hit][np.arange(len(axis)), axis])
                shade = 0.45 + 0.55 * np.clip(normal @ light, 0, 1)
                col[hit] = np.asarray(b.bgr, float) * shade[:, None]
                t_best[hit] = tmin[hit]
            # board
            if T_board is not None:
                Tbw = inv_T(T_board)
                Cb = Tbw[:3, :3] @ C + Tbw[:3, 3]
                if Cb[2] < 0:                                 # printed side faces the camera
                    Db = D @ Tbw[:3, :3].T
                    t = -Cb[2] / Db[:, 2]
                    hit = (Db[:, 2] > 1e-9) & (t > 0) & (t < t_best)
                    pb = Cb + t[:, None] * Db
                    bw, bh = self.board.size_m
                    m = self.margin
                    hit &= (pb[:, 0] >= -m) & (pb[:, 0] <= bw + m) & (pb[:, 1] >= -m) & (pb[:, 1] <= bh + m)
                    if hit.any():
                        mx = np.full(n, -10.0, np.float32)
                        my = np.full(n, -10.0, np.float32)
                        mx[hit] = (pb[hit, 0] + m) * self.ppm - 0.5
                        my[hit] = (pb[hit, 1] + m) * self.ppm - 0.5
                        tex = cv2.remap(self.texture, mx.reshape(h, w), my.reshape(h, w), cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE).reshape(-1).astype(float)
                        col[hit] = (tex[hit] * 0.92 + 8)[:, None]
                        t_best[hit] = t[hit]
        col[~np.isfinite(t_best)] = 60
        img = np.clip(col, 0, 255).astype(np.uint8).reshape(h, w, 3)
        return img, t_best.reshape(h, w)


class SyntheticCamera(CameraWorker):
    """Behaves like RealSenseCamera, rendering `scene` from a known pose (ground truth: T_world_from_color)."""
    backend = "synthetic"

    def __init__(self, key: str, serial: str, label: str, scene: Scene, T_world_from_color: np.ndarray,
                 streams: StreamConfig, sensors: SensorConfig | None = None, phase_s: float = 0.0, seed: int = 0,
                 max_fps: float = 15.0):
        super().__init__(key, serial, label)
        self.scene = scene
        self.T_world_from_color = np.asarray(T_world_from_color, float)
        self.streams = copy.deepcopy(streams)
        self.sensors = copy.deepcopy(sensors or SensorConfig())
        self.phase_s = phase_s
        self.fps_target = min(float(streams.fps), max_fps)
        self.rng = np.random.default_rng(seed)
        self.Kc, self.Kd = color_K(streams.color_size), depth_K(streams.depth_size)
        self._cache_version = None
        self._cache: dict = {}
        intr = {}
        if streams.color:
            intr["color"] = intr_dict(self.Kc, streams.color_size)
        for name in ("depth", "ir_left", "ir_right"):
            if getattr(streams, name):
                intr[name] = intr_dict(self.Kd, streams.depth_size)
        self.info.update(name="Simulated D435", firmware="sim", usb="3.2", fps=self.fps_target,
                         streams=streams.__dict__.copy(), intrinsics=intr, depth_scale=0.001,
                         T_color_from_depth=T_COLOR_FROM_DEPTH.tolist(), T_color_from_ir_left=T_COLOR_FROM_DEPTH.tolist(),
                         T_color_from_ir_right=(T_COLOR_FROM_DEPTH @ T_DEPTH_FROM_IR_RIGHT).tolist(),
                         metadata=True, timestamp_domain="global_time", sync_role=0,
                         ground_truth_T_world_from_color=self.T_world_from_color.tolist())

    def set_sensors(self, sensors: SensorConfig):
        self.sensors = copy.deepcopy(sensors)

    def _render_all(self):
        st, s = self.streams, self.sensors
        out = {}
        if st.color:
            img, _ = self.scene.render(self.Kc, st.color_size, self.T_world_from_color)
            gain = 1.0 if s.color_auto_exposure else np.clip(s.color_exposure / 156 * (s.color_gain / 64), 0.1, 4)
            noise = self.rng.normal(0, 2.0, img.shape)
            out["color"] = np.clip(cv2.GaussianBlur(img, (0, 0), 0.6) * gain + noise, 0, 255).astype(np.uint8)
        if st.depth or st.ir_left or st.ir_right:
            T_d = self.T_world_from_color @ T_COLOR_FROM_DEPTH
            img, z = self.scene.render(self.Kd, st.depth_size, T_d)
            if st.depth:
                sigma = 0.0004 + 0.0012 * z ** 2
                zn = z + self.rng.normal(0, 1, z.shape) * np.where(np.isfinite(sigma), sigma, 0)
                valid = np.isfinite(zn) & (zn > 0.1) & (zn < 10) & (self.rng.random(z.shape) > 0.01)
                out["depth"] = np.where(valid, np.round(zn * 1000), 0).astype(np.uint16)
            for name, T in (("ir_left", T_d), ("ir_right", T_d @ T_DEPTH_FROM_IR_RIGHT)):
                if getattr(st, name):
                    gimg = img if name == "ir_left" else self.scene.render(self.Kd, st.depth_size, T)[0]
                    gray = cv2.cvtColor(gimg, cv2.COLOR_BGR2GRAY).astype(float) * 0.8
                    if s.emitter:
                        dots = self.rng.random(gray.shape) < 0.02
                        gray[dots] += 60
                    out[name] = np.clip(gray + self.rng.normal(0, 3, gray.shape), 0, 255).astype(np.uint8)
        return out

    def frameset(self, seq: int = 0, t_host: float | None = None) -> FrameSet:
        """Render one frame set now (used by the thread, and directly by tests)."""
        version = self.scene.version
        if version != self._cache_version:
            self._cache = self._render_all()
            self._cache_version = version
        t_host = time.time() if t_host is None else t_host
        fs = FrameSet(self.key, seq, t_host, t_host * 1000.0)
        for name, img in self._cache.items():
            setattr(fs, name, img)
            fs.meta[name] = {"frame": seq, "ts_ms": t_host * 1000.0, "domain": "global_time"}
        return fs

    def run(self):
        self.status = "streaming"
        self.ready.set()
        period = 1.0 / self.fps_target
        t_next = time.time() + self.phase_s
        seq = 0
        while not self.stop_event.wait(max(0.0, t_next - time.time())):
            t_next += period
            if time.time() - t_next > period:                    # fell behind (slow render): skip ahead
                t_next = time.time() + period
            seq += 1
            self.publish(self.frameset(seq))
        self.status = "stopped"


def make_synthetic_rig(cfg: Config, animate: bool = True) -> tuple[Scene, list[SyntheticCamera]]:
    scene = Scene(cfg.board)
    poses = default_rig_poses()
    cams = []
    for i, slot in enumerate(cfg.cameras):
        T = poses[i % len(poses)].copy()
        if i >= len(poses):
            T[:3, 3] += [0.05 * i, 0.0, 0.05]
        cams.append(SyntheticCamera(slot.key, f"SIM{i + 1:06d}", slot.label or f"simulated {slot.key}", scene, T,
                                    cfg.streams, cfg.sensors, phase_s=0.011 * i, seed=i))
    if animate:
        scene.animate(calibration_poses(scene.board, poses, 14, seed=1))
    return scene, cams
