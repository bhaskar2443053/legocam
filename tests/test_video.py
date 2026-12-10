"""Color video: written with camera timestamps, read back exactly by frame (any order)."""
import time

import numpy as np
import pytest

av = pytest.importorskip("av")

from legocam.video import VideoReader, VideoWriter, pick_encoder  # noqa: E402


def frames(n=45, w=320, h=240):
    """Distinct frames: a moving bar and the frame number as a block pattern."""
    out = []
    for i in range(n):
        im = np.full((h, w, 3), 40, np.uint8)
        im[:, (i * 7) % w:(i * 7) % w + 20] = (60, 200, 255)
        for b in range(6):
            if (i >> b) & 1:
                im[180:230, 10 + b * 50:50 + b * 50] = 255
        out.append(im)
    return out


def test_write_and_read_back_any_order(tmp_path):
    imgs = frames()
    rng = np.random.default_rng(0)
    t = 1_700_000_000_000.0 + np.cumsum(rng.uniform(25, 45, len(imgs)))     # irregular camera times (ms)
    t[10] = t[9]                                                             # a repeated timestamp
    w = VideoWriter(tmp_path / "color.mkv", 320, 240, fps=30)
    pts = []
    for im, ti in zip(imgs, t):
        n, p = w.next_frame(ti)
        while not w.put(im, p):                                              # queue full: let it encode
            time.sleep(0.01)
        pts.append(p)
    stats = w.close()
    assert stats["frames"] == len(imgs) and stats["errors"] == 0 and stats["bytes"] > 0
    assert pts == sorted(set(pts))                                           # strictly increasing
    r = VideoReader(tmp_path / "color.mkv")
    order = list(range(len(imgs)))
    rng.shuffle(order)
    for i in order + list(range(len(imgs))):                                 # random, then sequential
        got = r.read(pts[i])
        assert got is not None and got.shape == imgs[i].shape
        err = [np.abs(got.astype(int) - im.astype(int)).mean() for im in imgs]
        assert int(np.argmin(err)) == i and err[i] < 4, (i, err[i])
    assert r.read(pts[-1] + 5) is None
    r.close()


def test_encoder_choice():
    name, _ = pick_encoder(640, 480)
    assert name in ("h264_nvenc", "libx264")
