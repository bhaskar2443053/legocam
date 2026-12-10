"""Rigid transforms, projection and small fitting helpers. Units: metres.

Convention: T_a_from_b is a 4x4 matrix that maps a point from frame b to frame a: p_a = T_a_from_b @ p_b.
Camera frames are OpenCV optical frames: x right, y down, z forward.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def inv_T(T) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply_T(T, points) -> np.ndarray:
    """Transform (N, 3) points."""
    T = np.asarray(T, dtype=float)
    return np.asarray(points, dtype=float) @ T[:3, :3].T + T[:3, 3]


def T_from_rt(rvec, tvec) -> np.ndarray:
    return make_T(Rotation.from_rotvec(np.ravel(rvec)).as_matrix(), tvec)


def rt_from_T(T) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=float)
    return Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3].copy()


def rotation_angle_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def rotation_mean(Rs) -> np.ndarray:
    """Chordal L2 mean of rotation matrices."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def robust_pose_mean(Ts) -> tuple[np.ndarray, int]:
    """Mean of several estimates of one rigid transform, ignoring outliers (e.g. a flipped planar PnP solution).

    Takes the medoid by rotation distance, keeps the estimates close to it in rotation and translation, and
    averages those. Returns (T, number of estimates used)."""
    Ts = np.asarray(Ts, dtype=float)
    if len(Ts) == 1:
        return Ts[0].copy(), 1
    Rs, ts = Ts[:, :3, :3], Ts[:, :3, 3]
    ang = np.array([[rotation_angle_deg(a.T @ b) for b in Rs] for a in Rs])
    medoid = int(np.argmin(ang.sum(axis=1)))
    d_ang = ang[medoid]
    d_t = np.linalg.norm(ts - ts[medoid], axis=1)
    keep = (d_ang <= max(2.0, 3 * np.median(d_ang))) & (d_t <= max(0.01, 3 * np.median(d_t)))
    return make_T(rotation_mean(Rs[keep]), np.median(ts[keep], axis=0)), int(keep.sum())


# --------------------------------------------------------------------------- #
# Projection: OpenCV pinhole + Brown-Conrady (k1, k2, p1, p2, k3)
# --------------------------------------------------------------------------- #
def dist5(dist) -> np.ndarray:
    """Distortion as exactly 5 coefficients (k1, k2, p1, p2, k3). Higher-order models are not supported."""
    d = np.zeros(5)
    v = np.ravel(dist) if dist is not None else np.zeros(0)
    if len(v) > 5 and np.any(np.abs(v[5:]) > 1e-12):
        raise ValueError("Only the 5-coefficient distortion model (k1, k2, p1, p2, k3) is supported.")
    d[:min(5, len(v))] = v[:5]
    return d


def intr_vec(K, dist) -> np.ndarray:
    """[fx, fy, cx, cy, k1, k2, p1, p2, k3]"""
    K = np.asarray(K, dtype=float)
    return np.concatenate([[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dist5(dist)])


def intr_from_vec(v) -> tuple[np.ndarray, np.ndarray]:
    K = np.array([[v[0], 0, v[2]], [0, v[1], v[3]], [0, 0, 1]], dtype=float)
    return K, np.asarray(v[4:9], dtype=float).copy()


def project_intr(Xc, intr) -> np.ndarray:
    """Project camera-frame points (N, 3). `intr` is one (9,) vector or one per point (N, 9)."""
    Xc = np.asarray(Xc, dtype=float)
    intr = np.asarray(intr, dtype=float)
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = (intr[..., i] for i in range(9))
    z = Xc[:, 2]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)
    x, y = Xc[:, 0] / z, Xc[:, 1] / z
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], axis=-1)


def project(Xc, K, dist=None) -> np.ndarray:
    return project_intr(Xc, intr_vec(K, dist))


def undistort_normalized(uv, K, dist=None, iterations: int = 20) -> np.ndarray:
    """Pixels (N, 2) -> normalized image coordinates (x, y) on the z = 1 plane (inverse of `project`)."""
    K = np.asarray(K, dtype=float)
    d = dist5(dist)
    uv = np.asarray(uv, dtype=float)
    xd = (uv[:, 0] - K[0, 2]) / K[0, 0]
    yd = (uv[:, 1] - K[1, 2]) / K[1, 1]
    if not np.any(d):
        return np.stack([xd, yd], axis=-1)
    k1, k2, p1, p2, k3 = d
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    return np.stack([x, y], axis=-1)


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def rigid_fit(A, B) -> np.ndarray:
    """T (4x4) minimising ||T A - B|| for corresponding (N, 3) point sets (Kabsch)."""
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return make_T(R, cb - R @ ca)


def triangulate(points_by_view, projections) -> np.ndarray:
    """Linear (DLT) triangulation.

    points_by_view: list over views of (N, 2) normalized (undistorted) image coordinates, NaN where unseen.
    projections:    list over views of 3x4 matrices [R | t] (world -> camera).
    Returns (N, 3) world points, NaN where fewer than two views saw the point."""
    xs = np.stack([np.asarray(p, dtype=float) for p in points_by_view])        # (V, N, 2)
    Ps = np.stack([np.asarray(P, dtype=float) for P in projections])            # (V, 3, 4)
    seen = np.all(np.isfinite(xs), axis=2)                                       # (V, N)
    scale = max(1e-6, float(np.mean(np.linalg.norm(Ps[:, :, 3], axis=1))))      # condition the solve
    Ps = Ps.copy()
    Ps[:, :, 3] /= scale
    x = np.nan_to_num(xs[..., 0])[..., None]
    y = np.nan_to_num(xs[..., 1])[..., None]
    rows1 = x * Ps[:, None, 2, :] - Ps[:, None, 0, :]                            # (V, N, 4)
    rows2 = y * Ps[:, None, 2, :] - Ps[:, None, 1, :]
    w = seen[..., None].astype(float)
    A = np.concatenate([rows1 * w, rows2 * w], axis=0).transpose(1, 0, 2)        # (N, 2V, 4)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[:, -1, :]
    X = Xh[:, :3] / Xh[:, 3:4] * scale
    X[seen.sum(axis=0) < 2] = np.nan
    return X
