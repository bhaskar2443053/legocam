"""Reading a recording: its frame sets (sync.csv), each camera's frames (frames.csv) and their images, whether color
was saved as JPEG/PNG files or as video.

    rec = Recording("data/recordings/20261209_150000_tower")
    for s in rec.sets():                       # time-matched frame sets
        i = s["index"]["cam2"]                 # cam2's frame in this set (-1: none)
        color, depth = rec.color("cam2", i), rec.depth("cam2", i)
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .files import imread, read_json


class Recording:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.meta = read_json(self.folder / "session.json")
        self.keys = list(self.meta["cameras"])
        self.color_format = self.meta.get("color_format", "jpg")
        self.fps = self.meta.get("config", {}).get("streams", {}).get("fps")
        self._frames: dict[str, list[dict]] = {}
        self._video = {}

    def frames(self, key: str) -> list[dict]:
        """The camera's frames.csv rows (row i = frame index i)."""
        if key not in self._frames:
            with open(self.folder / key / "frames.csv", newline="") as f:
                self._frames[key] = list(csv.DictReader(f))
        return self._frames[key]

    def sets(self) -> list[dict]:
        """sync.csv rows: {"set", "timestamp_ms", "index": {camera: frame index or -1}, "spread_ms", "complete"}."""
        path = self.folder / "sync.csv"
        if not path.exists():
            return []
        out = []
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out.append({"set": int(r["set"]), "timestamp_ms": float(r["timestamp_ms"]),
                            "index": {k: int(r.get(f"{k}_index", -1)) for k in self.keys},
                            "spread_ms": float(r["spread_ms"]), "complete": r["complete"] == "1"})
        return out

    def has(self, key: str, stream: str) -> bool:
        return stream in self.meta.get("saved_streams", []) and any(stream in r["files"].split()
                                                                     for r in self.frames(key)[:30])

    def image(self, key: str, stream: str, index: int) -> np.ndarray | None:
        """One image: color BGR uint8, depth uint16 (metres = value x depth_scale), IR uint8; None if not saved."""
        rows = self.frames(key)
        if not 0 <= index < len(rows) or stream not in rows[index]["files"].split():
            return None
        row = rows[index]
        if stream == "color" and row.get("color_video_pts_ms"):
            reader = self._video.get(key)
            if reader is None:
                from .video import VideoReader
                reader = self._video[key] = VideoReader(self.folder / key / "color.mkv")
            return reader.read(float(row["color_video_pts_ms"]))
        if stream == "color":
            path = self.folder / key / "color" / f"{index:06d}.{'png' if self.color_format == 'png' else 'jpg'}"
            return imread(path, cv2.IMREAD_COLOR)
        return imread(self.folder / key / stream / f"{index:06d}.png", cv2.IMREAD_UNCHANGED)

    def color(self, key: str, index: int) -> np.ndarray | None:
        return self.image(key, "color", index)

    def depth(self, key: str, index: int) -> np.ndarray | None:
        return self.image(key, "depth", index)

    def ir_left(self, key: str, index: int) -> np.ndarray | None:
        return self.image(key, "ir_left", index)

    def close(self):
        for r in self._video.values():
            r.close()
        self._video.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
