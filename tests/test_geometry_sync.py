import cv2
import numpy as np

from legocam.geometry import (inv_T, make_T, project, rigid_fit, robust_pose_mean, rotation_angle_deg, T_from_rt,
                              triangulate, undistort_normalized)
from legocam.sync import match_timestamps, write_sync_csv

rng = np.random.default_rng(0)


def random_T(scale=0.5):
    return T_from_rt(rng.normal(size=3) * 0.5, rng.normal(size=3) * scale)


def test_project_matches_opencv():
    K = np.array([[900.0, 0, 640], [0, 905, 360], [0, 0, 1]])
    dist = np.array([-0.12, 0.05, 0.001, -0.0007, 0.0])
    X = rng.uniform([-0.3, -0.2, 0.4], [0.3, 0.2, 1.2], (200, 3))
    ours = project(X, K, dist)
    cv, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, dist)
    assert np.abs(ours - cv.reshape(-1, 2)).max() < 1e-6
    xy = undistort_normalized(ours, K, dist)
    assert np.abs(xy - X[:, :2] / X[:, 2:]).max() < 1e-7


def test_transforms_and_fits():
    T = random_T()
    assert np.allclose(T @ inv_T(T), np.eye(4))
    A = rng.normal(size=(30, 3))
    B = A @ T[:3, :3].T + T[:3, 3]
    assert np.allclose(rigid_fit(A, B), T, atol=1e-9)
    # robust mean ignores one bad estimate
    est = [T @ T_from_rt(rng.normal(size=3) * 1e-3, rng.normal(size=3) * 1e-3) for _ in range(8)]
    est.append(T @ T_from_rt([0.5, 0, 0], [0.1, 0, 0]))
    M, used = robust_pose_mean(est)
    assert used == 8
    D = inv_T(T) @ M
    assert rotation_angle_deg(D[:3, :3]) < 0.2 and np.linalg.norm(D[:3, 3]) < 2e-3


def test_triangulate():
    X = rng.uniform([-0.1, -0.1, -0.1], [0.1, 0.1, 0.1], (50, 3))
    Ts = [make_T(np.eye(3), (0, 0, 0.8)), T_from_rt([0, 0.6, 0], [-0.4, 0, 0.8]), T_from_rt([0.4, 0, 0], [0, 0.3, 0.8])]
    views = [(X @ T[:3, :3].T + T[:3, 3]) for T in Ts]
    xs = [v[:, :2] / v[:, 2:] for v in views]
    xs[2][:10] = np.nan                       # unseen in one view: still two views
    Y = triangulate(xs, [T[:3] for T in Ts])
    assert np.abs(Y - X).max() < 1e-9


def test_match_timestamps():
    period = 33.3
    ref = np.arange(100) * period
    other = ref + 7.0 + rng.normal(0, 1, 100)
    other = np.delete(other, [10, 11])        # two dropped frames
    third = ref[::2] + 3.0                    # half rate
    rows = match_timestamps({"a": ref, "b": other, "c": third}, "a", period / 2)
    assert len(rows) == 100
    assert rows[10]["b"] == -1 and rows[11]["b"] == -1 and rows[12]["b"] == 10
    assert sum(r["c"] >= 0 for r in rows) == 50
    used = [r["b"] for r in rows if r["b"] >= 0]
    assert len(used) == len(set(used)) == 98


def test_sync_tolerance_follows_actual_frame_rate(tmp_path):
    """Configured 30 fps, cameras deliver 15 fps 25 ms apart: still paired (tolerance from the measured interval)."""
    period = 1000 / 15
    for k, offset in (("cam1", 0.0), ("cam2", 25.0), ("cam3", -25.0)):
        (tmp_path / k).mkdir()
        lines = ["index,t_host_s,timestamp_ms"] + [f"{i},0,{1000 + i * period + offset:.3f}" for i in range(40)]
        (tmp_path / k / "frames.csv").write_text("\n".join(lines) + "\n")
    stats = write_sync_csv(tmp_path, ["cam1", "cam2", "cam3"], "cam1", fps=30)
    assert abs(stats["tolerance_ms"] - period / 2) < 0.01
    assert stats["complete_sets"] >= 39 and abs(stats["spread_ms_median"] - 50) < 1e-3
    assert (tmp_path / "sync.csv").read_text().count("\n") == 41


def test_match_offset_near_half_period_and_drift():
    """Free-running cameras: an offset near half a frame period (jittered arrival times) and slow clock drift must
    not lose frame sets."""
    period = 1000 / 30
    jitter = np.random.default_rng(3)
    ref = np.arange(3000) * period + jitter.normal(0, 1.0, 3000)
    near_half = np.arange(3000) * period + 16.4 + jitter.normal(0, 1.0, 3000)
    drifting = np.arange(3000) * period * (1 + 2e-4) - 5 + jitter.normal(0, 1.0, 3000)   # 20 ms in 100 s
    rows = match_timestamps({"a": ref, "b": near_half, "c": drifting}, "a", period / 2, period)
    lag = [r["b"] - i for i, r in enumerate(rows) if r["b"] >= 0]           # 16.4 ms: frame i or i-1 is fine,
    assert max(lag.count(0), lag.count(-1)) >= 2990                           # but always the same one
    assert sum(r["c"] >= 0 for r in rows) >= 2980                             # one or two lost where it wraps
    used = [r["c"] for r in rows if r["c"] >= 0]
    assert len(used) == len(set(used)) and used == sorted(used)
