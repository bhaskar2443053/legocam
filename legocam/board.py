"""ChArUco calibration board: definition, robust detection and a true-scale printable PDF.

Detection follows MCHOI's detector (zed/MCHOI/hand_tracking/src/mchoi/calibration/board.py): ArUco markers elsewhere in
the scene can share IDs with the board (e.g. DICT_4X4_50 tags from the markers project), so the markers are first fitted
to the board layout with a RANSAC homography and only the consistent ones are used to find the ChArUco corners.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import BoardConfig

MIN_CORNERS = 6


@dataclass
class Detection:
    ids: np.ndarray          # (N,) int, sorted
    points: np.ndarray       # (N, 2) float64, pixels
    markers: int = 0         # ArUco markers used

    def __len__(self):
        return len(self.ids)

    def scaled(self, s: float) -> "Detection":
        return Detection(self.ids, self.points * s, self.markers)

    def to_dict(self) -> dict:
        return {"ids": self.ids.tolist(), "points": np.round(self.points, 4).tolist(), "markers": self.markers}

    @classmethod
    def from_dict(cls, d) -> "Detection":
        return cls(np.asarray(d["ids"], dtype=int), np.asarray(d["points"], dtype=float).reshape(-1, 2),
                   int(d.get("markers", 0)))


class Board:
    def __init__(self, cfg: BoardConfig):
        self.cfg = cfg
        if not hasattr(cv2.aruco, cfg.dictionary):
            raise ValueError(f"unknown ArUco dictionary {cfg.dictionary!r}")
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg.dictionary))
        self.board = cv2.aruco.CharucoBoard((cfg.squares_x, cfg.squares_y), cfg.square_length_m,
                                            cfg.marker_length_m, self.dictionary)
        self.corners3d = self.board.getChessboardCorners().astype(np.float64)   # (N, 3), board frame, metres
        self.n_corners = len(self.corners3d)
        self._marker_xy = {int(i): np.asarray(p, dtype=np.float64)[:, :2]
                           for i, p in zip(self.board.getIds().ravel(), self.board.getObjPoints())}
        self._local = threading.local()

    # -- geometry ----------------------------------------------------------- #
    @property
    def size_m(self) -> tuple[float, float]:
        return self.cfg.squares_x * self.cfg.square_length_m, self.cfg.squares_y * self.cfg.square_length_m

    def describe(self) -> str:
        c = self.cfg
        return (f"{c.squares_x}x{c.squares_y} ChArUco, {c.square_length_m * 1000:g} mm squares, "
                f"{c.marker_length_m * 1000:g} mm markers, {c.dictionary}")

    def is_degenerate(self, ids) -> bool:
        """True if the corners lie on one row or one column (no unique pose)."""
        ids = np.asarray(ids)
        cols = self.cfg.squares_x - 1
        return len(np.unique(ids // cols)) < 2 or len(np.unique(ids % cols)) < 2

    # -- detection ---------------------------------------------------------- #
    def _detectors(self):
        d = getattr(self._local, "d", None)
        if d is None:
            params = cv2.aruco.DetectorParameters()
            params.adaptiveThreshWinSizeMax = 53
            params.adaptiveThreshWinSizeStep = 4
            d = self._local.d = (cv2.aruco.ArucoDetector(self.dictionary, params),
                                 cv2.aruco.CharucoDetector(self.board))
        return d

    def detect(self, image: np.ndarray, min_corners: int = MIN_CORNERS) -> Detection | None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        aruco, charuco = self._detectors()
        corners, ids, _ = aruco.detectMarkers(gray)
        if ids is None:
            return None
        cand = [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners) if int(i) in self._marker_xy]
        if len(cand) < 3:
            return None
        obj = np.concatenate([self._marker_xy[i] for i, _ in cand]).astype(np.float32)
        img = np.concatenate([c for _, c in cand]).astype(np.float32)
        thr = max(3.0, gray.shape[1] / 450)
        H, _ = cv2.findHomography(obj, img, cv2.RANSAC, thr, maxIters=2000, confidence=0.995)
        if H is None:
            return None
        best: dict[int, tuple[float, np.ndarray]] = {}
        for i, c in cand:
            pred = cv2.perspectiveTransform(self._marker_xy[i].reshape(1, 4, 2).astype(np.float32), H).reshape(4, 2)
            err = float(np.mean(np.linalg.norm(pred - c, axis=1)))
            if err < 2.5 * thr and (i not in best or err < best[i][0]):
                best[i] = (err, c)
        if len(best) < 3:
            return None
        mids = np.array(sorted(best), dtype=np.int32).reshape(-1, 1)
        mcorners = [best[int(i)][1].reshape(1, 4, 2).astype(np.float32) for i in mids.ravel()]
        cc, ci, _, _ = charuco.detectBoard(gray, markerCorners=mcorners, markerIds=mids)
        if ci is None or len(ci) < min_corners:
            return None
        order = np.argsort(ci.ravel())
        det = Detection(ci.ravel()[order].astype(int), cc.reshape(-1, 2)[order].astype(np.float64), len(best))
        return None if self.is_degenerate(det.ids) else det

    # -- drawing / printing ------------------------------------------------- #
    @staticmethod
    def draw(image: np.ndarray, det: Detection | None, scale: float = 1.0, offset=(0, 0), color=(80, 235, 100)):
        if det is None:
            return
        for u, v in det.points * scale + np.asarray(offset, float):
            cv2.circle(image, (int(round(u)), int(round(v))), 3, color, -1, cv2.LINE_AA)

    def image(self, px_per_m: float, margin_m: float = 0.0) -> np.ndarray:
        w, h = self.size_m
        m = int(round(margin_m * px_per_m))
        size = (int(round(w * px_per_m)) + 2 * m, int(round(h * px_per_m)) + 2 * m)
        return self.board.generateImage(size, marginSize=m, borderBits=1)

    def save_printable(self, folder: str | Path, dpi: int = 300) -> tuple[Path, Path]:
        """True-scale PDF (A4 if it fits) with a 100 mm check bar, and a PNG with DPI metadata."""
        from matplotlib.backends.backend_pdf import FigureCanvasPdf
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        import matplotlib.image as mpimg

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        c = self.cfg
        stem = (f"charuco_{c.squares_x}x{c.squares_y}_{c.square_length_m * 1000:g}mm_"
                f"{c.marker_length_m * 1000:g}mm_{c.dictionary}")
        img = self.image(dpi / 0.0254)
        png = folder / f"{stem}.png"
        mpimg.imsave(png, img, cmap="gray", vmin=0, vmax=255, dpi=dpi)

        w_mm, h_mm = (v * 1000 for v in self.size_m)
        page_w, page_h = 210.0, 297.0                          # A4 portrait
        if w_mm > h_mm:
            page_w, page_h = page_h, page_w
        if w_mm > page_w - 20 or h_mm > page_h - 40:
            page_w, page_h = w_mm + 20, h_mm + 40
        fig = Figure(figsize=(page_w / 25.4, page_h / 25.4))
        FigureCanvasPdf(fig)
        left, bottom = (page_w - w_mm) / 2, (page_h - h_mm) / 2 + 8
        ax = fig.add_axes((left / page_w, bottom / page_h, w_mm / page_w, h_mm / page_h))
        ax.imshow(self.image(dpi / 0.0254), cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="auto")
        ax.set_axis_off()
        y = (bottom - 9) / page_h
        x0 = left / page_w
        fig.add_artist(Line2D([x0, x0 + 100 / page_w], [y, y], color="k", lw=1.0))
        for x in (x0, x0 + 100 / page_w):
            fig.add_artist(Line2D([x, x], [y - 1.5 / page_h, y + 1.5 / page_h], color="k", lw=1.0))
        fig.text(x0 + 102 / page_w, y, "100 mm", va="center", fontsize=8)
        fig.text(x0, y - 6 / page_h,
                 f"{self.describe()}. Print at 100 % / actual size; check the bar and one square, then glue flat to a "
                 f"rigid plate.\nIf a square is not {c.square_length_m * 1000:g} mm, enter the measured sizes in "
                 f"config/rig.json (board).", fontsize=6.5, va="top")
        pdf = folder / f"{stem}.pdf"
        fig.savefig(pdf)
        return pdf, png
