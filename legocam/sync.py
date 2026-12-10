"""Matching frames of several cameras by timestamp.

Live: `match_latest` picks, from each camera's last ~second of frame sets, the ones taken closest to a common time
(the oldest of the cameras' newest frames), for the preview, calibration captures and the point cloud.
Recordings: every frame is written as it arrives with its timestamps; `write_sync_csv` pairs them afterwards into
frame sets (one row per frame of the reference camera), so the pairing can be redone with other settings.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .camera import CameraWorker, FrameSet


def match_latest(cameras: list[CameraWorker], stream: str | None = None) -> tuple[dict[str, FrameSet], float]:
    """Newest frame sets (containing `stream`, if given) taken at about the same time. Returns (sets, spread_ms)."""
    rings = {}
    for cam in cameras:
        ring = [fs for fs in cam.recent() if stream is None or fs.get(stream) is not None]
        if ring:
            rings[cam.key] = ring
    if not rings:
        return {}, float("inf")
    anchor = min(r[-1].timestamp_ms for r in rings.values())
    chosen = {k: min(r, key=lambda fs: abs(fs.timestamp_ms - anchor)) for k, r in rings.items()}
    ts = [fs.timestamp_ms for fs in chosen.values()]
    return chosen, (max(ts) - min(ts)) if len(ts) > 1 else 0.0


def nearest_with(cam: CameraWorker, stream: str, t_ms: float) -> FrameSet | None:
    """The frame set of `cam` containing `stream` that is closest in time to t_ms."""
    ring = [fs for fs in cam.recent() if fs.get(stream) is not None]
    return min(ring, key=lambda fs: abs(fs.timestamp_ms - t_ms)) if ring else None


def _nearest(ts: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the element of sorted ts nearest to each t."""
    if len(ts) == 1:
        return np.zeros(len(t), int)
    pos = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    return np.where(np.abs(ts[pos] - t) < np.abs(ts[pos - 1] - t), pos, pos - 1)


def phase_offsets(ref: np.ndarray, ts: np.ndarray, period_ms: float, window: int = 31) -> np.ndarray:
    """Per reference frame: the other camera's time offset, modulo the frame period (circular mean of the
    nearest-frame differences over `window` frames, so slow clock drift is followed); 0 where undefined
    (e.g. a camera at another frame rate)."""
    if len(ts) < 2 or len(ref) < 2:
        return np.zeros(len(ref))
    d = ts[_nearest(ts, ref)] - ref
    z = np.exp(2j * np.pi * d / period_ms)
    k = np.ones(min(window, len(z)))
    zm = np.convolve(z, k, mode="same") / np.convolve(np.ones(len(z)), k, mode="same")
    valid = np.flatnonzero(np.abs(zm) >= 0.5)
    if len(valid) == 0:
        return np.zeros(len(ref))
    angle = np.angle(zm)[valid[np.clip(np.searchsorted(valid, np.arange(len(zm))), 0, len(valid) - 1)]]
    off = np.unwrap(angle) * period_ms / (2 * np.pi)
    # continuous, so an offset near half a period does not flip between the frame before and after; re-centred
    # (by a whole period) only once it is clearly beyond half a period, i.e. when clock drift has moved it there
    half, margin, shift = period_ms / 2, 0.15 * period_ms, 0.0
    out = np.empty_like(off)
    for i, o in enumerate(off):
        if o + shift > half + margin:
            shift -= period_ms
        elif o + shift < -half - margin:
            shift += period_ms
        out[i] = o + shift
    return out


def match_timestamps(times: dict[str, np.ndarray], reference: str, tolerance_ms: float,
                     period_ms: float | None = None) -> list[dict[str, int]]:
    """One row per frame of `reference`: {camera: index of its matching frame, else -1}.

    Free-running cameras keep a steady offset to each other (anything up to a frame period). Each camera's frames
    are matched around that offset (estimated from the data, see phase_offsets) rather than to the plain nearest
    frame: with an offset near half a period, nearest-frame matching flips between the frame before and after and
    loses sets. A frame counts if it is within tolerance of where it is expected; each frame of another camera is
    used at most once."""
    period_ms = period_ms or 2.0 * tolerance_ms
    ref = np.asarray(times[reference], dtype=float)
    rows = [{reference: i} for i in range(len(ref))]
    for key, ts in times.items():
        if key == reference:
            continue
        ts = np.asarray(ts, dtype=float)
        best: dict[int, tuple[float, int]] = {}            # frame of `key` -> (deviation, reference row)
        if len(ts):
            target = ref + phase_offsets(ref, ts, period_ms)
            js = _nearest(ts, target)
            for i, j in enumerate(js):
                dt = abs(ts[j] - target[i])
                if dt <= tolerance_ms and (j not in best or dt < best[j][0]):
                    best[j] = (dt, i)
        for row in rows:
            row[key] = -1
        for j, (_, i) in best.items():
            rows[i][key] = j
    return rows


def read_frames_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(index, timestamp_ms) arrays from a camera's frames.csv."""
    idx, ts = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            idx.append(int(row["index"]))
            ts.append(float(row["timestamp_ms"]))
    return np.asarray(idx, dtype=int), np.asarray(ts, dtype=float)


def write_sync_csv(folder: str | Path, keys: list[str], reference: str, fps: float,
                   tolerance_ms: float | None = None) -> dict:
    """Pair the frames of a recording into frame sets: writes <folder>/sync.csv and returns statistics.

    Default tolerance: half a frame period, taking the period from the slowest camera's actual frame interval
    (cameras can deliver fewer frames than configured, e.g. with long manual exposures)."""
    folder = Path(folder)
    data = {}
    for k in keys:
        p = folder / k / "frames.csv"
        if p.exists():
            idx, ts = read_frames_csv(p)
            order = np.argsort(ts, kind="stable")
            data[k] = (idx[order], ts[order])
    if reference not in data:
        if not data:
            return {"sets": 0}
        reference = next(iter(data))
    times = {k: ts for k, (_, ts) in data.items()}
    period = 1000.0 / max(fps, 1e-6)
    for ts in times.values():
        if len(ts) > 2:
            period = max(period, float(np.median(np.diff(ts))))
    if tolerance_ms is None:
        tolerance_ms = 0.5 * period
    rows = match_timestamps(times, reference, tolerance_ms, period)
    spreads, complete = [], 0
    with open(folder / "sync.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "timestamp_ms"] + [f"{k}_index" for k in data] + ["spread_ms", "complete"])
        for s, row in enumerate(rows):
            t = [times[k][row[k]] for k in data if row[k] >= 0]
            spread = max(t) - min(t) if len(t) > 1 else 0.0
            full = all(row[k] >= 0 for k in data)
            complete += full
            if full:
                spreads.append(spread)
            ref_t = times[reference][row[reference]]
            w.writerow([s, f"{ref_t:.3f}"] + [int(data[k][0][row[k]]) if row[k] >= 0 else -1 for k in data]
                       + [f"{spread:.3f}", int(full)])
    sp = np.asarray(spreads) if spreads else np.zeros(0)
    return {"reference": reference, "tolerance_ms": tolerance_ms, "sets": len(rows), "complete_sets": complete,
            "frames": {k: int(len(ts)) for k, ts in times.items()},
            "spread_ms_median": float(np.median(sp)) if sp.size else None,
            "spread_ms_p95": float(np.percentile(sp, 95)) if sp.size else None,
            "spread_ms_max": float(sp.max()) if sp.size else None}
