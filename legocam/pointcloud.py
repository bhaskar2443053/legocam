"""Depth -> coloured 3D points in the world frame, fused over cameras; PLY export; a top-down preview image."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .geometry import apply_T, dist5, project  # noqa: F401 (apply_T: re-exported for callers)


def K_of(intr: dict) -> np.ndarray:
    return np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]], dtype=float)


class DepthProjector:
    """Back-projects depth images of one camera straight into its color frame: the pixel rays, rotated by
    T_color_from_depth, are cached, so a point is ray * depth + t (float32, ~4x faster than transforming points).
    D400 depth streams have no lens distortion."""

    def __init__(self, intr: dict, decimate: int = 1, T_color_from_depth=None):
        self.decimate = max(1, int(decimate))
        w, h = intr["width"], intr["height"]
        u, v = np.meshgrid(np.arange(0, w, self.decimate, dtype=float), np.arange(0, h, self.decimate, dtype=float))
        rays = np.stack([(u - intr["ppx"]) / intr["fx"], (v - intr["ppy"]) / intr["fy"], np.ones_like(u)], -1)
        T = np.eye(4) if T_color_from_depth is None else np.asarray(T_color_from_depth, dtype=float)
        self.rays = (rays.reshape(-1, 3) @ T[:3, :3].T).astype(np.float32)
        self.t = T[:3, 3].astype(np.float32)
        self.key = self.key_for(intr, self.decimate, T_color_from_depth)

    @staticmethod
    def key_for(intr: dict, decimate: int, T_color_from_depth=None) -> tuple:
        T = None if T_color_from_depth is None else tuple(np.ravel(T_color_from_depth))
        return intr["width"], intr["height"], intr["fx"], intr["fy"], intr["ppx"], intr["ppy"], max(1, int(decimate)), T

    def points(self, depth: np.ndarray, scale: float, zmin: float = 0.1, zmax: float = 3.0):
        """(N, 3) float32 points in the color frame (the depth frame without T_color_from_depth), and the mask of
        the used (decimated) pixels."""
        d = self.decimate
        z = depth[::d, ::d].ravel() * np.float32(scale)
        m = (z > zmin) & (z < zmax)
        pts = self.rays[m] * z[m][:, None]
        pts += self.t
        return pts, m


class CloudBuilder:
    """Builds world-frame point clouds for frame sets of calibrated cameras (projectors cached per camera)."""

    def __init__(self):
        self._proj: dict[str, DepthProjector] = {}

    def camera_cloud(self, info: dict, depth: np.ndarray, T_world_from_color: np.ndarray | None,
                     color: np.ndarray | None = None, ir: np.ndarray | None = None, decimate: int = 2,
                     zmin: float = 0.1, zmax: float = 3.0, color_intrinsics=None):
        """(points (N, 3) float32 in world, colors (N, 3) uint8 RGB). Without a pose: the camera's color frame."""
        di = info["intrinsics"]["depth"]
        T_cd = info.get("T_color_from_depth", np.eye(4))
        p = self._proj.get(info["key"])
        if p is None or p.key != DepthProjector.key_for(di, decimate, T_cd):
            p = self._proj[info["key"]] = DepthProjector(di, decimate, T_cd)
        pts_c, mask = p.points(depth, info.get("depth_scale", 0.001), zmin, zmax)
        if color is not None and "color" in info["intrinsics"]:
            if color_intrinsics is not None:
                K, dist, _ = color_intrinsics
            else:
                ci = info["intrinsics"]["color"]
                K = K_of(ci)
                dist = dist5(ci["coeffs"]) if ci.get("model") == "brown_conrady" else np.zeros(5)
            if np.any(np.abs(dist5(dist)) > 1e-12):
                uv = np.round(project(pts_c, K, dist)).astype(np.int32)
            else:                                                    # pinhole (factory color intrinsics): float32
                iz = np.float32(1.0) / pts_c[:, 2]
                uv = np.empty((len(pts_c), 2), np.int32)
                uv[:, 0] = np.floor(pts_c[:, 0] * iz * np.float32(K[0, 0]) + np.float32(K[0, 2] + 0.5))
                uv[:, 1] = np.floor(pts_c[:, 1] * iz * np.float32(K[1, 1]) + np.float32(K[1, 2] + 0.5))
            h, w = color.shape[:2]
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & (pts_c[:, 2] > 0)
            rgb = np.full((len(pts_c), 3), 128, np.uint8)
            rgb[ok] = color[uv[ok, 1], uv[ok, 0], ::-1]
        elif ir is not None:
            g = ir[::decimate, ::decimate].ravel()[mask]
            rgb = np.repeat(g[:, None], 3, axis=1)
        else:
            z = pts_c[:, 2]
            g = np.clip((z - zmin) / max(zmax - zmin, 1e-6) * 255, 0, 255).astype(np.uint8)
            rgb = cv2.applyColorMap(g.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
        if T_world_from_color is None:
            return pts_c, rgb
        T = np.asarray(T_world_from_color, dtype=float)
        pts_w = pts_c @ T[:3, :3].T.astype(np.float32)
        pts_w += T[:3, 3].astype(np.float32)
        return pts_w, rgb

    name = "CPU"

    def build(self, info: dict, depth: np.ndarray, T_world_from_color: np.ndarray | None,
              color: np.ndarray | None = None, ir: np.ndarray | None = None, decimate: int = 1,
              zmin: float = 0.1, zmax: float = 3.0, color_intrinsics=None, box=None, point_size: float | None = None):
        """camera_cloud, then only the points inside box = (lo, hi) (output frame), and per-point radii if point_size
        is given: point_size x half the patch one (decimated) depth pixel covers at the point's distance.
        Returns (points (N, 3) float32, colors (N, 3) uint8 RGB, radii (N,) float32 or None)."""
        pts, rgb = self.camera_cloud(info, depth, None, color, ir, decimate, zmin, zmax, color_intrinsics)
        radii = None
        if point_size is not None:
            k = 0.5 * max(1, int(decimate)) * point_size / info["intrinsics"]["depth"]["fx"]
            radii = pts[:, 2] * np.float32(k)
        if T_world_from_color is not None:
            T = np.asarray(T_world_from_color, dtype=float)
            pts = pts @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
        if box is not None:
            m = box_mask(pts, *box)
            pts, rgb, radii = pts[m], rgb[m], None if radii is None else radii[m]
        return pts, rgb, radii


def make_cloud_builder(prefer_gpu: bool = True):
    """The GPU builder (CuPy, NVIDIA) if asked for and it works here, else the CPU one."""
    if prefer_gpu:
        try:
            from .gpu import GpuCloudBuilder
            return GpuCloudBuilder()
        except Exception:  # noqa: BLE001 -- no CuPy, no NVIDIA GPU or driver: numpy is fine, only slower
            pass
    return CloudBuilder()


def colorize_depth(depth: np.ndarray, scale: float, zmin: float, zmax: float) -> np.ndarray:
    """Depth image for viewing: near red, far blue (turbo colormap over zmin..zmax metres), no depth black."""
    z = depth.astype(np.float32) * scale
    g = np.clip((z - zmin) / max(zmax - zmin, 1e-6) * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(255 - g, cv2.COLORMAP_TURBO)
    img[depth == 0] = 0
    return img


def box_mask(points: np.ndarray, lo, hi) -> np.ndarray:
    return np.all((points >= np.asarray(lo, np.float32)) & (points <= np.asarray(hi, np.float32)), axis=1)


def crop(points: np.ndarray, colors: np.ndarray, lo, hi):
    m = box_mask(points, lo, hi)
    return points[m], colors[m]


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> Path:
    """Binary little-endian PLY (x, y, z float32 [, red, green, blue uchar])."""
    path = Path(path)
    n = len(points)
    if colors is None:
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    else:
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr = np.empty(n, dtype=dt)
    arr["x"], arr["y"], arr["z"] = points[:, 0], points[:, 1], points[:, 2]
    if colors is not None:
        arr["red"], arr["green"], arr["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    ply_type = {"f": "float", "u": "uchar"}
    props = "".join(f"property {ply_type[dt[name].kind]} {name}\n" for name in dt.names)
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{props}end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
    return path


def top_view(clouds: list[tuple[np.ndarray, np.ndarray]], lo, hi, width_px: int = 640, height_px: int = 480,
             cameras: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Orthographic view from above (world Z up) of the area lo..hi (x, y); higher points drawn over lower ones."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi[:2] - lo[:2]
    s = min(width_px / span[0], height_px / span[1])           # px per metre
    img = np.full((height_px, width_px, 3), 24, np.uint8)
    ox = (width_px - span[0] * s) / 2
    oy = (height_px - span[1] * s) / 2

    def to_px(x, y):
        return ox + (x - lo[0]) * s, oy + (hi[1] - y) * s
    # grid every 8 mm stud is too dense; draw 32 mm (4 studs) lines
    step = 0.032
    for gx in np.arange(np.ceil(lo[0] / step) * step, hi[0], step):
        x, _ = to_px(gx, 0)
        cv2.line(img, (int(x), 0), (int(x), height_px), (45, 45, 45), 1)
    for gy in np.arange(np.ceil(lo[1] / step) * step, hi[1], step):
        _, y = to_px(0, gy)
        cv2.line(img, (0, int(y)), (width_px, int(y)), (45, 45, 45), 1)
    if clouds:
        pts = np.concatenate([c[0] for c in clouds])
        rgb = np.concatenate([c[1] for c in clouds])
        if len(pts):
            order = np.argsort(pts[:, 2], kind="stable")          # low first, high last (drawn on top)
            pts, rgb = pts[order], rgb[order]
            u, v = to_px(pts[:, 0], pts[:, 1])
            u, v = u.astype(np.int32), v.astype(np.int32)
            ok = (u >= 0) & (u < width_px) & (v >= 0) & (v < height_px)
            img[v[ok], u[ok]] = rgb[ok, ::-1]
            img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))  # fill sub-pixel holes
    o = to_px(0, 0)
    cv2.arrowedLine(img, (int(o[0]), int(o[1])), (int(o[0] + 0.05 * s), int(o[1])), (60, 60, 255), 2, tipLength=0.2)
    cv2.arrowedLine(img, (int(o[0]), int(o[1])), (int(o[0]), int(o[1] - 0.05 * s)), (60, 255, 60), 2, tipLength=0.2)
    for key, T in (cameras or {}).items():
        x, y = to_px(T[0, 3], T[1, 3])
        x, y = int(np.clip(x, 8, width_px - 8)), int(np.clip(y, 8, height_px - 8))
        cv2.circle(img, (x, y), 5, (255, 255, 255), -1)
        cv2.putText(img, key, (x + 7, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img
