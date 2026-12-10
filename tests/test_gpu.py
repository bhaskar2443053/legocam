"""The GPU point cloud (CuPy) gives the same points, colours and radii as the CPU version. Skipped without CuPy/GPU."""
import numpy as np
import pytest

from legocam.geometry import T_from_rt
from legocam.pointcloud import CloudBuilder

try:
    from legocam.gpu import GpuCloudBuilder
    GPU = GpuCloudBuilder()
except Exception:  # noqa: BLE001
    GPU = None

pytestmark = pytest.mark.skipif(GPU is None, reason="no CuPy / CUDA GPU")


def make_camera(w=848, h=480):
    f = w / (2 * np.tan(np.radians(87 / 2)))
    fc = 1280 / (2 * np.tan(np.radians(69 / 2)))
    return {"key": f"test{w}", "depth_scale": 0.001,
            "intrinsics": {"depth": {"width": w, "height": h, "fx": f, "fy": f * 1.002, "ppx": w / 2 + 3, "ppy": h / 2 - 2},
                           "color": {"width": 1280, "height": 720, "fx": fc, "fy": fc * 0.999, "ppx": 641, "ppy": 362,
                                     "model": "inverse_brown_conrady", "coeffs": [0.0] * 5}},
            "T_color_from_depth": T_from_rt([0.003, -0.002, 0.001], [-0.015, 0.0003, 0.0002]).tolist()}


rng = np.random.default_rng(1)
INFO = make_camera()
DEPTH = rng.integers(300, 1200, (480, 848)).astype(np.uint16)
DEPTH[rng.random(DEPTH.shape) < 0.1] = 0                                   # holes
COLOR = rng.integers(0, 255, (720, 1280, 3), np.uint8)
IR = rng.integers(0, 255, (480, 848), np.uint8)
T_WORLD = T_from_rt([2.2, 0.1, -0.4], [0.05, -0.45, 0.35])


@pytest.mark.parametrize("decimate", [1, 2])
@pytest.mark.parametrize("distorted", [False, True])
def test_gpu_matches_cpu(decimate, distorted):
    ci = INFO["intrinsics"]["color"]
    K = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1]])
    intr = (K, np.array([0.08, -0.15, 0.001, -0.0005, 0.05]), None) if distorted else None
    args = (INFO, DEPTH, T_WORLD, COLOR, None, decimate, 0.15, 1.5, intr)
    p0, c0, r0 = CloudBuilder().build(*args, point_size=2.0)
    p1, c1, r1 = GPU.build(*args, point_size=2.0)
    assert len(p0) == len(p1) > 0.8 * DEPTH[::decimate, ::decimate].size
    assert np.abs(p0 - p1).max() < 1e-5                                    # metres
    assert np.abs(r0 - r1).max() < 1e-7
    assert np.mean(np.any(c0 != c1, axis=1)) < 1e-3                        # pixel-border rounding only


def test_gpu_crop_and_ir():
    full, _, _ = CloudBuilder().build(INFO, DEPTH, T_WORLD, COLOR, None, 1, 0.15, 1.5)
    box = (tuple(np.percentile(full, 15, axis=0)), tuple(np.percentile(full, 85, axis=0)))   # keeps a part
    for color, ir in ((COLOR, None), (None, IR)):
        args = (INFO, DEPTH, T_WORLD, color, ir, 1, 0.15, 1.5)
        p0, c0, _ = CloudBuilder().build(*args, box=box)
        p1, c1, r1 = GPU.build(*args, box=box)
        assert r1 is None
        assert 0 < len(p0) < 0.9 * DEPTH.size
        assert abs(len(p0) - len(p1)) <= 3                                 # points on the box surface
        n = min(len(p0), len(p1))
        if len(p0) == len(p1):
            assert np.abs(p0 - p1).max() < 1e-5
            assert np.mean(np.any(c0[:n] != c1[:n], axis=1)) < 1e-3


def test_gpu_without_image_falls_back():
    p0, c0, _ = CloudBuilder().build(INFO, DEPTH, None, None, None, 2, 0.15, 1.5)
    p1, c1, _ = GPU.build(INFO, DEPTH, None, None, None, 2, 0.15, 1.5)
    assert np.array_equal(p0, p1) and np.array_equal(c0, c1)
