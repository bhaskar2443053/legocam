"""File helpers: image read/write that work with non-ASCII Windows paths, and JSON with numpy values."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, image, params=None) -> int:
    """Encode by extension and write. Returns the number of bytes written."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix, image, params or [])
    if not ok:
        raise IOError(f"could not encode {path.name}")
    buf.tofile(str(path))
    return int(buf.size)


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def write_json(path, value) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=_default), encoding="utf-8")
    tmp.replace(path)
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
