"""Multi-camera calibration of the RGB-D rig from ChArUco board poses. Units: metres.

What is solved: the pose of every camera's color optical frame in one frame (first the reference camera, then the
world frame defined by the board lying on the table). Intrinsics are the factory ones by default; they are refined
only on request. Depth joins through each camera's factory depth->color extrinsics, so a calibration stays valid when
you change resolutions (the color frame does not move), but not when a camera moves.

Pipeline
  1. each capture: the board seen by several cameras at the same moment (board held still)
  2. per camera and capture: board pose by PnP (IPPE + LM), rejected if it fits badly
  3. initial camera poses: maximum spanning tree over camera pairs (most shared captures first), robust mean
  4. bundle adjustment: all camera poses and board poses (and optionally intrinsics) minimise the reprojection
     error of every corner in every camera (Huber loss), one outlier-rejection pass
  5. checks: per-camera RMS, pair consistency, and depth vs. the RGB board pose (depth offset in mm)
  6. world frame: the board lying flat on the table: origin at the bottom-left corner of its checker grid (as
     printed: marker 0 at the top), X right, Y up the page, Z up; z = 0 at the table under the board
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from .board import Board, Detection
from .camera import FrameSet
from .config import BoardConfig
from .files import imread, imwrite, read_json, write_json
from .geometry import (T_from_rt, apply_T, dist5, intr_from_vec, intr_vec, inv_T, make_T, project, project_intr,
                       robust_pose_mean, rotation_angle_deg, rt_from_T)

MIN_CORNERS = 8
MAX_PNP_RMS_PX = 3.0
CONVENTION = ("T_a_from_b @ p_b = p_a (4x4, metres). Camera frames: OpenCV optical axes of the RGB sensor "
              "(x right, y down, z forward).")


class CalibrationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Camera models and capture sessions
# --------------------------------------------------------------------------- #
@dataclass
class CameraModel:
    """What the solver needs from one camera (taken from the camera's info when capturing)."""
    key: str
    serial: str
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    depth: dict | None = None    # {"intrinsics": {...}, "scale": m per unit, "T_color_from_depth": 4x4}
    notes: list = field(default_factory=list)

    @classmethod
    def from_info(cls, info: dict) -> "CameraModel":
        ci = info.get("intrinsics", {}).get("color")
        if ci is None:
            raise CalibrationError(f"{info.get('key')}: calibration needs the color stream")
        K = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1]], dtype=float)
        notes = []
        coeffs = np.asarray(ci.get("coeffs", [0] * 5), dtype=float)
        if ci.get("model", "brown_conrady") == "brown_conrady":
            dist = dist5(coeffs)
        else:                                  # librealsense "inverse" models are not OpenCV's model
            dist = np.zeros(5)
            if np.any(np.abs(coeffs) > 1e-9):
                notes.append(f"factory color distortion ({ci.get('model')}) ignored; consider refining intrinsics")
        depth = None
        di = info.get("intrinsics", {}).get("depth")
        if di is not None and info.get("T_color_from_depth") is not None:
            depth = {"intrinsics": di, "scale": info.get("depth_scale", 0.001),
                     "T_color_from_depth": info["T_color_from_depth"]}
        return cls(info["key"], str(info.get("serial", "")), K, dist, (ci["width"], ci["height"]), depth, notes)

    def to_dict(self) -> dict:
        return {"key": self.key, "serial": self.serial, "K": self.K.tolist(), "dist": self.dist.tolist(),
                "image_size": list(self.image_size), "depth": self.depth, "notes": self.notes}

    @classmethod
    def from_dict(cls, d) -> "CameraModel":
        return cls(d["key"], d.get("serial", ""), np.asarray(d["K"], float), dist5(d["dist"]),
                   tuple(d["image_size"]), d.get("depth"), list(d.get("notes", [])))


@dataclass
class Capture:
    id: int
    detections: dict[str, Detection]          # cameras that saw the board
    files: dict[str, dict[str, str]]          # key -> {"color": relpath, "depth": relpath}
    spread_ms: float = 0.0
    time: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "time": self.time, "spread_ms": round(self.spread_ms, 3),
                "detections": {k: d.to_dict() for k, d in self.detections.items()}, "files": self.files}

    @classmethod
    def from_dict(cls, d) -> "Capture":
        return cls(int(d["id"]), {k: Detection.from_dict(v) for k, v in d.get("detections", {}).items()},
                   d.get("files", {}), float(d.get("spread_ms", 0)), d.get("time", ""))


class CaptureSession:
    """A calibration session folder:  session.json, captures/NNNN/<key>_color.png, <key>_depth.png,
    and after solving calibration.json + summary.txt."""

    def __init__(self, folder: str | Path, board_cfg: BoardConfig, cameras: dict[str, CameraModel],
                 reference: str):
        self.folder = Path(folder)
        self.board_cfg = board_cfg
        self.cameras = cameras
        self.reference = reference
        self.captures: list[Capture] = []

    @classmethod
    def create(cls, root: str | Path, board_cfg: BoardConfig, cameras: dict[str, CameraModel],
               reference: str) -> "CaptureSession":
        folder = Path(root) / datetime.now().strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True, exist_ok=False)
        s = cls(folder, board_cfg, cameras, reference)
        s.save()
        return s

    @classmethod
    def load(cls, folder: str | Path) -> "CaptureSession":
        folder = Path(folder)
        d = read_json(folder / "session.json")
        s = cls(folder, BoardConfig(**d["board"]), {k: CameraModel.from_dict(v) for k, v in d["cameras"].items()},
                d["reference"])
        s.captures = [Capture.from_dict(c) for c in d.get("captures", [])]
        return s

    def save(self):
        write_json(self.folder / "session.json", {
            "app": "legocam", "board": asdict(self.board_cfg), "reference": self.reference,
            "cameras": {k: m.to_dict() for k, m in self.cameras.items()},
            "captures": [c.to_dict() for c in self.captures]})

    def add(self, framesets: dict[str, FrameSet], detections: dict[str, Detection | None],
            spread_ms: float = 0.0, save_images: bool = True) -> Capture:
        cid = max((c.id for c in self.captures), default=0) + 1
        files: dict[str, dict[str, str]] = {}
        if save_images:
            d = self.folder / "captures" / f"{cid:04d}"
            d.mkdir(parents=True, exist_ok=True)
            for key, fs in framesets.items():
                entry = {}
                if fs.color is not None:
                    imwrite(d / f"{key}_color.png", fs.color)
                    entry["color"] = f"captures/{cid:04d}/{key}_color.png"
                if fs.depth is not None:
                    imwrite(d / f"{key}_depth.png", fs.depth)
                    entry["depth"] = f"captures/{cid:04d}/{key}_depth.png"
                files[key] = entry
        cap = Capture(cid, {k: v for k, v in detections.items() if v is not None}, files, spread_ms,
                      datetime.now().isoformat(timespec="seconds"))
        self.captures.append(cap)
        self.save()
        return cap

    def remove(self, capture_id: int):
        self.captures = [c for c in self.captures if c.id != capture_id]
        self.save()

    def depth_image(self, capture: Capture, key: str) -> np.ndarray | None:
        rel = capture.files.get(key, {}).get("depth")
        return imread(self.folder / rel) if rel and (self.folder / rel).exists() else None

    def redetect(self, board: Board):
        """Detect the board again in the saved color images (e.g. after changing the board size in the config)."""
        for cap in self.captures:
            dets = {}
            for key, f in cap.files.items():
                if f.get("color") and (self.folder / f["color"]).exists():
                    det = board.detect(imread(self.folder / f["color"], cv2.IMREAD_COLOR))
                    if det is not None:
                        dets[key] = det
            cap.detections = dets
        self.save()


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
def solve_pnp(det: Detection, board: Board, K, dist) -> tuple[np.ndarray, float] | None:
    """T_cam_from_board and RMS reprojection error (px), or None."""
    if len(det) < 4:
        return None
    obj = board.corners3d[det.ids].astype(np.float64)
    img = det.points.astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    if tvec[2, 0] <= 0:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return T_from_rt(rvec, tvec), rms


def _bundle_adjust(keys, ref, intr0: dict, cam_T0: dict, board_T0: dict, obs: list, corners3d,
                   refine_intrinsics: bool):
    """Joint refinement. cam_T0: key -> T_cam_from_ref; board_T0: capture id -> T_ref_from_board;
    obs: [(capture id, key, ids, uv)]. Returns (cam_T, board_T, intrinsics, per-observation errors)."""
    free = [k for k in keys if k != ref]
    caps = sorted(board_T0)
    kidx, cidx = {k: i for i, k in enumerate(keys)}, {c: i for i, c in enumerate(caps)}
    ci = np.concatenate([np.full(len(ids), kidx[k]) for _, k, ids, _ in obs])
    fi = np.concatenate([np.full(len(ids), cidx[c]) for c, _, ids, _ in obs])
    X = np.concatenate([corners3d[ids] for _, _, ids, _ in obs])
    uv = np.concatenate([u for _, _, _, u in obs])
    n_obs = len(uv)
    I0 = np.array([intr_vec(*intr0[k]) for k in keys])
    mask = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0], bool)            # k3 stays 0
    n_i = int(mask.sum()) if refine_intrinsics else 0
    off_b = 6 * len(free)
    off_i = off_b + 6 * len(caps)
    x0 = np.concatenate([np.concatenate(rt_from_T(cam_T0[k])) for k in free]
                        + [np.concatenate(rt_from_T(board_T0[c])) for c in caps]
                        + ([I0[:, mask].ravel()] if refine_intrinsics else []))
    slot = np.array([free.index(k) if k != ref else -1 for k in keys])
    has = slot >= 0

    def unpack(x):
        cam = np.zeros((len(keys), 6))
        cam[has] = x[:off_b].reshape(-1, 6)[slot[has]]
        brd = x[off_b:off_i].reshape(-1, 6)
        intr = I0.copy()
        if refine_intrinsics:
            intr[:, mask] = x[off_i:].reshape(len(keys), n_i)
        return cam, brd, intr

    def residuals(x):
        cam, brd, intr = unpack(x)
        Rc = Rotation.from_rotvec(cam[:, :3]).as_matrix()
        Rb = Rotation.from_rotvec(brd[:, :3]).as_matrix()
        Xr = np.einsum("nij,nj->ni", Rb[fi], X) + brd[fi, 3:]
        Xc = np.einsum("nij,nj->ni", Rc[ci], Xr) + cam[ci, 3:]
        return (project_intr(Xc, intr[ci]) - uv).ravel()

    rows, cols = [], []
    o = np.arange(n_obs)

    def block(start, width, valid):
        for j in range(width):
            for r in (0, 1):
                rows.append(2 * o[valid] + r)
                cols.append(start[valid] + j)
    block(6 * np.maximum(slot[ci], 0), 6, slot[ci] >= 0)
    block(off_b + 6 * fi, 6, np.ones(n_obs, bool))
    if refine_intrinsics:
        block(off_i + n_i * ci, n_i, np.ones(n_obs, bool))
    r, c = np.concatenate(rows), np.concatenate(cols)
    S = coo_matrix((np.ones(len(r)), (r, c)), shape=(2 * n_obs, len(x0))).tocsr()
    res = least_squares(residuals, x0, jac_sparsity=S, method="trf", loss="huber", f_scale=1.0, x_scale="jac",
                        max_nfev=300)
    cam, brd, intr = unpack(res.x)
    cam_T = {k: T_from_rt(cam[kidx[k], :3], cam[kidx[k], 3:]) for k in keys}
    board_T = {c: T_from_rt(brd[cidx[c], :3], brd[cidx[c], 3:]) for c in caps}
    intrinsics = {k: intr_from_vec(intr[kidx[k]]) for k in keys}
    err = np.linalg.norm(res.fun.reshape(-1, 2), axis=1)
    # split errors back per observation
    out, start = [], 0
    for item in obs:
        out.append(err[start:start + len(item[2])])
        start += len(item[2])
    return cam_T, board_T, intrinsics, out


def solve_rig(cameras: dict[str, CameraModel], captures: list[Capture], board: Board, reference: str,
              refine_intrinsics: bool = False, progress: Callable[[str], None] = lambda m: None) -> dict:
    """Calibrate the rig. Returns the calibration as a dict (frame: the reference camera's color frame)."""
    keys = list(cameras)
    if reference not in keys:
        raise CalibrationError(f"reference camera {reference} is not part of the session")
    warnings = [f"{k}: {n}" for k, m in cameras.items() for n in m.notes]

    # 1-2. per-camera board poses
    pnp: dict[tuple[int, str], tuple[np.ndarray, float, int]] = {}
    rejected = []
    for cap in captures:
        for k, det in cap.detections.items():
            if k not in cameras or len(det) < MIN_CORNERS or board.is_degenerate(det.ids):
                continue
            m = cameras[k]
            r = solve_pnp(det, board, m.K, m.dist)
            if r is None or r[1] > MAX_PNP_RMS_PX:
                rejected.append(f"capture {cap.id} / {k}" + (f" ({r[1]:.1f} px)" if r else ""))
                continue
            pnp[(cap.id, k)] = (r[0], r[1], len(det))
    progress(f"{len(pnp)} board views usable ({len(rejected)} rejected by PnP)")

    # 3. initial camera poses through the pair graph
    by_cap: dict[int, dict[str, np.ndarray]] = {}
    for (cid, k), (T, _, _) in pnp.items():
        by_cap.setdefault(cid, {})[k] = T
    pair_est: dict[tuple[str, str], list[np.ndarray]] = {}
    for views in by_cap.values():
        for a in views:
            for b in views:
                if a != b:
                    pair_est.setdefault((a, b), []).append(views[a] @ inv_T(views[b]))   # T_a_from_b
    cam_T = {reference: np.eye(4)}                                                       # T_cam_from_ref
    path = {reference: []}
    while True:
        cand = [(len(v), a, b) for (a, b), v in pair_est.items() if b in cam_T and a not in cam_T]
        if not cand:
            break
        _, a, b = max(cand)
        T_ab, _ = robust_pose_mean(pair_est[(a, b)])
        cam_T[a] = T_ab @ cam_T[b]
        path[a] = path[b] + [f"{b}->{a}"]
    missing = [k for k in keys if k not in cam_T]
    if missing:
        counts = ", ".join(f"{a}-{b}: {len(v)}" for (a, b), v in sorted(pair_est.items()) if a < b) or "none"
        raise CalibrationError(
            f"cannot link {', '.join(missing)} to {reference}: no capture where it saw the board together with "
            f"an already linked camera. Shared captures per pair: {counts}. Capture the board where these cameras "
            f"see it at the same time.")

    # initial board poses (captures seen by >= 2 cameras; all of them when refining intrinsics)
    min_views = 1 if refine_intrinsics else 2
    board_T0 = {}
    for cid, views in by_cap.items():
        if len(views) < min_views:
            continue
        best = max(views, key=lambda k: pnp[(cid, k)][2])
        board_T0[cid] = inv_T(cam_T[best]) @ views[best]
    if not board_T0:
        raise CalibrationError("no capture with the board seen by two cameras at once")
    obs = [(cap.id, k, det.ids, det.points) for cap in captures for k, det in cap.detections.items()
           if (cap.id, k) in pnp and cap.id in board_T0]

    # 4. bundle adjustment + one outlier pass
    progress(f"bundle adjustment: {len(keys)} cameras, {len(board_T0)} board poses, "
             f"{sum(len(o[2]) for o in obs)} corners")
    intr0 = {k: (m.K, m.dist) for k, m in cameras.items()}
    t0 = time.time()
    cam_T, board_T, intr, errs = _bundle_adjust(keys, reference, intr0, cam_T, board_T0, obs, board.corners3d,
                                                refine_intrinsics)
    all_err = np.concatenate(errs)
    limit = max(2.0, 4.0 * float(np.median(all_err)))
    n_out = int((all_err > limit).sum())
    if n_out:
        obs = [(c, k, ids[e <= limit], uv[e <= limit]) for (c, k, ids, uv), e in zip(obs, errs)]
        obs = [o for o in obs if len(o[2]) >= 4]
        cam_T, board_T, intr, errs = _bundle_adjust(keys, reference, intr, cam_T, board_T, obs, board.corners3d,
                                                    refine_intrinsics)
    progress(f"solved in {time.time() - t0:.1f} s ({n_out} outlier corners removed)")

    # 5. statistics
    cams_out = {}
    for k in keys:
        e = np.concatenate([er for o, er in zip(obs, errs) if o[1] == k]) if any(o[1] == k for o in obs) else np.zeros(0)
        K, dist = intr[k]
        T_ref_from_color = inv_T(cam_T[k])
        m = cameras[k]
        rms = float(np.sqrt(np.mean(e ** 2))) if e.size else None
        entry = {
            "serial": m.serial, "image_size": list(m.image_size),
            "K": K.tolist(), "dist": dist.tolist(),
            "intrinsics_source": "refined" if refine_intrinsics else "factory",
            "T_world_from_color": T_ref_from_color.tolist(),
            "T_color_from_world": cam_T[k].tolist(),
            "T_color_from_depth": (m.depth or {}).get("T_color_from_depth"),
            "rms_px": rms, "corners": int(e.size), "poses": int(sum(1 for o in obs if o[1] == k)),
            "link": path[k],
        }
        if refine_intrinsics:
            entry["factory_K"] = m.K.tolist()
            df = abs(K[0, 0] / m.K[0, 0] - 1)
            if df > 0.03:
                warnings.append(f"{k}: refined focal length differs {df * 100:.1f}% from factory; check the poses")
        if rms is not None and rms > 1.0:
            warnings.append(f"{k}: reprojection RMS {rms:.2f} px (aim below 0.5-1 px): board moving, blurry or bent?")
        cams_out[k] = entry
    pairs = []
    for (a, b), lst in sorted(pair_est.items()):
        if a >= b:
            continue
        entry = {"cameras": [a, b], "shared_captures": len(lst)}
        if len(lst) >= 2:
            T_ab, used = robust_pose_mean(lst)
            final = cam_T[a] @ inv_T(cam_T[b])
            d = inv_T(T_ab) @ final
            entry.update(pair_only_vs_rig_mm=float(np.linalg.norm(d[:3, 3]) * 1000),
                         pair_only_vs_rig_deg=rotation_angle_deg(d[:3, :3]))
            if entry["pair_only_vs_rig_mm"] > 10 or entry["pair_only_vs_rig_deg"] > 1.0:
                warnings.append(f"{a}-{b}: direct pair estimate differs from the rig by "
                                f"{entry['pair_only_vs_rig_mm']:.1f} mm / {entry['pair_only_vs_rig_deg']:.2f} deg")
        pairs.append(entry)
    for k in keys:
        if cams_out[k]["poses"] < 4:
            warnings.append(f"{k}: only {cams_out[k]['poses']} board poses; capture more where it sees the board")
    all_err = np.concatenate(errs)
    return {
        "version": 1, "app": "legocam", "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "units": "metres", "convention": CONVENTION,
        "reference_camera": reference,
        "world": {"frame": "camera", "description": f"{reference} RGB optical frame (no world frame set yet)"},
        "board": asdict(board.cfg),
        "cameras": cams_out, "pairs": pairs,
        "rms_px": float(np.sqrt(np.mean(all_err ** 2))),
        "captures_used": sorted(board_T),
        "board_poses": {str(c): T.tolist() for c, T in board_T.items()},
        "pnp_rejected": rejected, "outlier_corners": n_out,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Depth check
# --------------------------------------------------------------------------- #
def depth_check(calib: dict, session: CaptureSession, board: Board, decimate: int = 2) -> dict:
    """Compare each camera's depth with the board plane from the RGB calibration.

    offset_mm > 0: the depth camera measures the board farther away than the RGB calibration places it. A few mm is
    normal for a D435 at 0.5-1 m; the fused point cloud shows such offsets as doubled surfaces."""
    out = {}
    w, h = board.size_m
    sq = board.cfg.square_length_m
    for key, cam in calib["cameras"].items():
        model = session.cameras.get(key)
        if model is None or model.depth is None:
            continue
        di = model.depth["intrinsics"]
        T_cd = np.asarray(model.depth["T_color_from_depth"], float)
        T_cw = np.asarray(cam["T_color_from_world"], float)
        offsets, noise = [], []
        for cap in session.captures:
            T_wb = calib["board_poses"].get(str(cap.id))
            if T_wb is None or key not in cap.detections:
                continue
            depth = session.depth_image(cap, key)
            if depth is None:
                continue
            z = depth[::decimate, ::decimate].astype(float) * model.depth["scale"]
            vs, us = np.mgrid[0:depth.shape[0]:decimate, 0:depth.shape[1]:decimate]
            ok = z > 0
            p = np.stack([(us[ok] - di["ppx"]) / di["fx"] * z[ok], (vs[ok] - di["ppy"]) / di["fy"] * z[ok], z[ok]], 1)
            T_board_from_depth = inv_T(T_cw @ np.asarray(T_wb, float)) @ T_cd
            pb = apply_T(T_board_from_depth, p)
            sel = ((pb[:, 0] > sq) & (pb[:, 0] < w - sq) & (pb[:, 1] > sq) & (pb[:, 1] < h - sq)
                   & (np.abs(pb[:, 2]) < 0.03))
            if sel.sum() < 50:
                continue
            offsets.append(float(np.median(pb[sel, 2])))
            noise.append(float(np.std(pb[sel, 2])))
        if offsets:
            out[key] = {"offset_mm": float(np.median(offsets) * 1000), "noise_mm": float(np.median(noise) * 1000),
                        "spread_mm": float(np.std(offsets) * 1000), "poses": len(offsets)}
    return out


# --------------------------------------------------------------------------- #
# World frame
# --------------------------------------------------------------------------- #
def board_pose(calib: dict, detections: dict[str, Detection], board: Board) -> tuple[np.ndarray, float, list[str]]:
    """T_world_from_board (in the calibration's current world frame) from all cameras that see it, RMS px, cameras."""
    views = []
    for key, det in detections.items():
        cam = calib["cameras"].get(key)
        if cam is None or det is None or len(det) < MIN_CORNERS:
            continue
        K, dist = np.asarray(cam["K"], float), dist5(cam["dist"])
        views.append((key, det, K, dist, np.asarray(cam["T_color_from_world"], float)))
    if not views:
        raise CalibrationError("no calibrated camera sees the board")
    best = None
    for key, det, K, dist, T_cw in views:
        r = solve_pnp(det, board, K, dist)
        if r is not None and (best is None or len(det) > best[0]):
            best = (len(det), inv_T(T_cw) @ r[0])
    if best is None:
        raise CalibrationError("board pose could not be solved")
    x0 = np.concatenate(rt_from_T(best[1]))

    def residuals(x):
        T_wb = T_from_rt(x[:3], x[3:])
        out = []
        for _, det, K, dist, T_cw in views:
            Xc = apply_T(T_cw @ T_wb, board.corners3d[det.ids])
            out.append((project(Xc, K, dist) - det.points).ravel())
        return np.concatenate(out)

    res = least_squares(residuals, x0, loss="huber", f_scale=1.0)
    rms = float(np.sqrt(np.mean(res.fun ** 2) * 2))
    return T_from_rt(res.x[:3], res.x[3:]), rms, [v[0] for v in views]


def set_world_from_board(calib: dict, detections: dict[str, Detection], board: Board) -> dict:
    """New calibration whose world frame is the board lying flat on the table (see module docs)."""
    T_ref_from_board, rms, used = board_pose(calib, detections, board)
    _, h = board.size_m
    T_board_from_up = make_T(np.diag([1.0, -1.0, -1.0]), (0.0, h, 0.0))     # board-up: X right, Y up page, Z up
    T_up_from_world = make_T(np.eye(3), (0.0, 0.0, -board.cfg.thickness_m))  # z = 0 under the board
    T_ref_from_world = T_ref_from_board @ T_board_from_up @ T_up_from_world
    out = copy.deepcopy(calib)
    T_world_from_ref = inv_T(T_ref_from_world)
    for cam in out["cameras"].values():
        T_wc = T_world_from_ref @ np.asarray(cam["T_world_from_color"], float)
        cam["T_world_from_color"] = T_wc.tolist()
        cam["T_color_from_world"] = inv_T(T_wc).tolist()
    out["board_poses"] = {c: (T_world_from_ref @ np.asarray(T, float)).tolist() for c, T in out["board_poses"].items()}
    out["world"] = {
        "frame": "board",
        "description": ("board lying on the table: origin at the bottom-left corner of the checker grid (marker 0 "
                        "at the top), X right, Y up the page, Z up; z = 0 at the table under the board"),
        "board_thickness_m": board.cfg.thickness_m,
        "board_rms_px": rms, "seen_by": used,
        "T_previous_from_world": T_ref_from_world.tolist(),
        "set": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out.setdefault("warnings", [])
    if len(used) < 2:
        out["warnings"].append("world frame: board seen by one camera only")
    if rms > 1.5:
        out["warnings"].append(f"world frame: board fits with {rms:.2f} px RMS; was it lying flat and still?")
    for k, cam in out["cameras"].items():
        if cam["T_world_from_color"][2][3] <= 0:
            out["warnings"].append(f"world frame: {k} is below the table (z <= 0); was the board face up?")
    return out


# --------------------------------------------------------------------------- #
# Calibration file
# --------------------------------------------------------------------------- #
class Calibration:
    """A calibration file, as used by the app, the recorder and the point cloud tools."""

    def __init__(self, data: dict, path: Path | None = None):
        self.data = data
        self.path = path

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        path = Path(path)
        return cls(read_json(path), path)

    @property
    def keys(self) -> list[str]:
        return list(self.data["cameras"])

    @property
    def world_is_board(self) -> bool:
        return self.data.get("world", {}).get("frame") == "board"

    def T_world_from_color(self, key: str) -> np.ndarray | None:
        cam = self.data["cameras"].get(key)
        return None if cam is None else np.asarray(cam["T_world_from_color"], float)

    def refined_intrinsics(self, key: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int]] | None:
        cam = self.data["cameras"].get(key)
        if cam is None or cam.get("intrinsics_source") != "refined":
            return None
        return np.asarray(cam["K"], float), dist5(cam["dist"]), tuple(cam["image_size"])

    def serial(self, key: str) -> str | None:
        cam = self.data["cameras"].get(key)
        return None if cam is None else cam.get("serial")

    def mismatches(self, serials: dict[str, str]) -> list[str]:
        """Warnings for cameras whose serial differs from the calibration's."""
        out = []
        for k, s in serials.items():
            cs = self.serial(k)
            if cs is None:
                out.append(f"{k} is not in the calibration")
            elif cs and s and cs != s:
                out.append(f"{k}: calibrated with camera {cs}, now {s}")
        return out

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        self.path = write_json(folder / "calibration.json", self.data)
        (folder / "summary.txt").write_text(self.summary(), encoding="utf-8")
        return self.path

    def summary(self) -> str:
        d = self.data
        lines = [f"Calibration {d.get('created', '')}",
                 f"World frame: {d['world']['description']}. Units: metres.",
                 f"Overall reprojection RMS: {d.get('rms_px', float('nan')):.3f} px over "
                 f"{len(d.get('captures_used', []))} board poses", ""]
        for k, cam in d["cameras"].items():
            T = np.asarray(cam["T_world_from_color"])
            rms = cam.get("rms_px")
            lines.append(f"{k} [{cam.get('serial', '')}]: RMS {rms:.3f} px, {cam['poses']} poses, "
                         f"intrinsics {cam['intrinsics_source']}; position "
                         f"({T[0, 3]:+.3f}, {T[1, 3]:+.3f}, {T[2, 3]:+.3f}) m"
                         if rms is not None else f"{k}: no observations")
            dc = d.get("depth_check", {}).get(k)
            if dc:
                lines.append(f"    depth vs RGB: {dc['offset_mm']:+.1f} mm (noise {dc['noise_mm']:.1f} mm, "
                             f"{dc['poses']} poses)")
        if d.get("pairs"):
            lines.append("")
            for p in d["pairs"]:
                a, b = p["cameras"]
                extra = (f", direct estimate vs rig {p['pair_only_vs_rig_mm']:.1f} mm / {p['pair_only_vs_rig_deg']:.2f} deg"
                         if "pair_only_vs_rig_mm" in p else "")
                lines.append(f"{a}-{b}: {p['shared_captures']} shared captures{extra}")
        if d["world"]["frame"] == "board":
            lines += ["", f"World set from the board: {d['world']['board_rms_px']:.2f} px RMS, seen by "
                          f"{', '.join(d['world']['seen_by'])}"]
        lines += ["", "Warnings:"] + ([f"  - {w}" for w in d.get("warnings", [])] or ["  none"])
        return "\n".join(lines)


def find_latest(calibration_dir: str | Path) -> Path | None:
    files = sorted(Path(calibration_dir).glob("*/calibration.json"))
    return files[-1] if files else None


def calibrate_session(session: CaptureSession, refine_intrinsics: bool = False,
                      progress: Callable[[str], None] = print) -> Calibration:
    """Solve a capture session, run the depth check, save calibration.json + summary.txt in its folder."""
    board = Board(session.board_cfg)
    data = solve_rig(session.cameras, session.captures, board, session.reference, refine_intrinsics, progress)
    data["depth_check"] = depth_check(data, session, board)
    for k, dc in data["depth_check"].items():
        if abs(dc["offset_mm"]) > 6:
            data["warnings"].append(f"{k}: depth is {dc['offset_mm']:+.1f} mm off the RGB board pose")
    data["session"] = str(session.folder)
    cal = Calibration(data)
    cal.save(session.folder)
    return cal
