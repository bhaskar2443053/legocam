"""Point clouds on an NVIDIA GPU (CuPy).

One CUDA thread per (decimated) depth pixel does everything `CloudBuilder.build` does on the CPU in one pass:
back-projection into the color frame, the colour lookup (color camera lens model incl. distortion) or IR grey value,
the world transform, the crop-box test and the point radius. Only the kept points are copied back.
For three 848x480 cameras this takes ~3 ms instead of ~60 ms with numpy, so the 3D view can follow the cameras'
frame rate. Same results as the CPU version (tests/test_gpu.py).

Needs CuPy for the installed CUDA (pip install cupy-cuda13x); without it the app uses the CPU builder.
"""
from __future__ import annotations

import numpy as np

from .geometry import dist5
from .pointcloud import CloudBuilder, DepthProjector, K_of

_KERNEL = r"""
extern "C" __global__ void depth_cloud(
        const unsigned short* depth, const int dw, const int dec, const int gw, const int n,
        const float* rays, const float* p,
        const unsigned char* color, const int cw, const int ch, const unsigned char* ir, const int mode,
        float* xyz, unsigned char* rgb, float* rad, unsigned char* keep)
{
    // p: 0-2 t_color_from_depth, 3 depth scale, 4 zmin, 5 zmax, 6-9 color fx fy cx cy, 10-14 k1 k2 p1 p2 k3,
    //    15-26 T_world_from_color (3x4, row-major), 27-29 box lo, 30-32 box hi, 33 crop on, 34 radius per metre
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keep[i] = 0;
    const int di = (i / gw) * dec * dw + (i % gw) * dec;
    const float z = depth[di] * p[3];
    if (!(z > p[4] && z < p[5])) return;
    const float x = rays[3 * i] * z + p[0], y = rays[3 * i + 1] * z + p[1], zc = rays[3 * i + 2] * z + p[2];
    const float wx = p[15] * x + p[16] * y + p[17] * zc + p[18];
    const float wy = p[19] * x + p[20] * y + p[21] * zc + p[22];
    const float wz = p[23] * x + p[24] * y + p[25] * zc + p[26];
    if (p[33] > 0.5f && (wx < p[27] || wy < p[28] || wz < p[29] || wx > p[30] || wy > p[31] || wz > p[32])) return;
    unsigned char r = 128, g = 128, b = 128;
    if (mode == 0) {
        if (zc > 0.0f) {
            const float xn = x / zc, yn = y / zc, r2 = xn * xn + yn * yn;
            const float radial = 1.0f + r2 * (p[10] + r2 * (p[11] + r2 * p[14]));
            const float xd = xn * radial + 2.0f * p[12] * xn * yn + p[13] * (r2 + 2.0f * xn * xn);
            const float yd = yn * radial + p[12] * (r2 + 2.0f * yn * yn) + 2.0f * p[13] * xn * yn;
            const int u = (int)floorf(p[6] * xd + p[8] + 0.5f), v = (int)floorf(p[7] * yd + p[9] + 0.5f);
            if (u >= 0 && u < cw && v >= 0 && v < ch) {
                const unsigned char* c = color + 3 * (v * cw + u);      // BGR
                b = c[0]; g = c[1]; r = c[2];
            }
        }
    } else {
        r = g = b = ir[di];                                              // IR images have the depth resolution
    }
    xyz[3 * i] = wx; xyz[3 * i + 1] = wy; xyz[3 * i + 2] = wz;
    rgb[3 * i] = r; rgb[3 * i + 1] = g; rgb[3 * i + 2] = b;
    rad[i] = zc * p[34];
    keep[i] = 1;
}
"""


class GpuCloudBuilder:
    name = "GPU"

    def __init__(self):
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA device")
        self.cp = cp
        self.kernel = cp.RawKernel(_KERNEL, "depth_cloud")
        self.kernel.compile()
        self.cpu = CloudBuilder()                        # clouds coloured by depth (no color or IR image)
        self._rays: dict[str, tuple] = {}                # camera -> (projector key, rays on the GPU, n, gw)
        self._out: dict[int, tuple] = {}                 # n -> output buffers
        self._dummy = cp.zeros(1, cp.uint8)
        self.device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()

    def _buffers(self, n: int):
        if n not in self._out:
            cp = self.cp
            self._out[n] = (cp.empty((n, 3), cp.float32), cp.empty((n, 3), cp.uint8), cp.empty(n, cp.float32),
                            cp.empty(n, cp.uint8))
        return self._out[n]

    def build(self, info: dict, depth: np.ndarray, T_world_from_color: np.ndarray | None,
              color: np.ndarray | None = None, ir: np.ndarray | None = None, decimate: int = 1,
              zmin: float = 0.1, zmax: float = 3.0, color_intrinsics=None, box=None, point_size: float | None = None):
        """Same as CloudBuilder.build (see there)."""
        di = info["intrinsics"]["depth"]
        if (color is None or "color" not in info["intrinsics"]) and (ir is None or ir.shape != depth.shape):
            return self.cpu.build(info, depth, T_world_from_color, None, None, decimate, zmin, zmax,
                                  color_intrinsics, box, point_size)
        cp = self.cp
        dec = max(1, int(decimate))
        T_cd = info.get("T_color_from_depth", np.eye(4))
        key = DepthProjector.key_for(di, dec, T_cd)
        cached = self._rays.get(info["key"])
        if cached is None or cached[0] != key:
            proj = DepthProjector(di, dec, T_cd)
            gw = len(range(0, di["width"], dec))
            cached = self._rays[info["key"]] = (key, cp.asarray(proj.rays), len(proj.rays), gw, proj.t)
        _, rays, n, gw, t_cd = cached

        p = np.zeros(35, np.float32)
        p[0:3] = t_cd
        p[3], p[4], p[5] = info.get("depth_scale", 0.001), zmin, zmax
        use_color = color is not None and "color" in info["intrinsics"]
        if use_color:
            if color_intrinsics is not None:
                K, dist, _ = color_intrinsics
            else:
                ci = info["intrinsics"]["color"]
                K = K_of(ci)
                dist = dist5(ci["coeffs"]) if ci.get("model") == "brown_conrady" else np.zeros(5)
            K = np.asarray(K, dtype=float)
            p[6:10] = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            p[10:15] = dist5(dist)
        T = np.eye(4) if T_world_from_color is None else np.asarray(T_world_from_color, dtype=float)
        p[15:27] = T[:3, :4].ravel()
        if box is not None:
            p[27:30], p[30:33], p[33] = box[0], box[1], 1.0
        if point_size is not None:
            p[34] = 0.5 * dec * point_size / di["fx"]

        xyz, rgb, rad, keep = self._buffers(n)
        d_depth = cp.asarray(np.ascontiguousarray(depth))
        if use_color:
            d_img, cw, ch, mode = cp.asarray(np.ascontiguousarray(color)), color.shape[1], color.shape[0], 0
            d_ir = self._dummy
        else:
            d_img, cw, ch, mode = self._dummy, 0, 0, 1
            d_ir = cp.asarray(np.ascontiguousarray(ir))
        threads = 256
        self.kernel(((n + threads - 1) // threads,), (threads,),
                    (d_depth, np.int32(depth.shape[1]), np.int32(dec), np.int32(gw), np.int32(n), rays, cp.asarray(p),
                     d_img, np.int32(cw), np.int32(ch), d_ir, np.int32(mode), xyz, rgb, rad, keep))
        idx = cp.flatnonzero(keep)
        return xyz[idx].get(), rgb[idx].get(), rad[idx].get() if point_size is not None else None
