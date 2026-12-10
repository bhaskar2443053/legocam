"""Video files, via PyAV (FFmpeg): color video for recordings, reading frames back, and preview videos.

Encoder: the NVIDIA GPU's hardware encoder (h264_nvenc) when it works here, else x264 on the CPU. Both at a quality
that is visually transparent on these cameras' images (~41 dB PSNR in brightness; 1080p30 ~2 MB/s instead of
~15 MB/s as JPEG files).

Recordings: <cam>/color.mkv, H.264, a keyframe every second, no B-frames. Each video frame's presentation time is the
camera timestamp in ms since the camera's first recorded frame; frames.csv links every row to its video frame
(color_video_frame, color_video_pts_ms), so VideoReader returns exactly that frame, in any order. MKV, because a file
cut off by a crash stays readable up to about the last second.
"""
from __future__ import annotations

import os
import queue
import threading
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

MS = Fraction(1, 1000)
ENCODERS = (
    ("h264_nvenc", {"preset": "p5", "tune": "hq", "rc": "vbr", "cq": "19", "b": "0", "bf": "0"}),
    ("libx264", {"preset": "veryfast", "crf": "18", "bf": "0"}),
)
_working: dict[tuple, tuple[str, dict]] = {}
_lock = threading.Lock()


def pick_encoder(width: int, height: int, fps: float = 30.0) -> tuple[str, dict]:
    """The first encoder in ENCODERS that opens for this size here (cached)."""
    import av
    key = (width, height, round(fps))
    with _lock:
        if key in _working:
            return _working[key]
        errors = []
        for name, opts in ENCODERS:
            try:
                cc = av.CodecContext.create(name, "w")
                cc.width, cc.height, cc.pix_fmt = width, height, "yuv420p"
                cc.time_base = MS
                cc.framerate = Fraction(round(fps), 1)
                cc.options = dict(opts)
                cc.open()
                getattr(cc, "close", lambda: None)()        # frees the (limited) NVENC session
                _working[key] = (name, opts)
                return name, opts
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {e}")
        raise RuntimeError("no video encoder works here: " + "; ".join(errors))


def _open_output(path: Path, width: int, height: int, fps: float, container_options: dict | None = None):
    import av
    name, opts = pick_encoder(width, height, fps)
    container = av.open(str(path), "w", options=container_options or {})
    stream = container.add_stream(name, rate=round(fps), options=dict(opts))
    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
    stream.time_base = MS
    stream.codec_context.time_base = MS                         # keep the ms timestamps exactly (not 1/fps steps)
    stream.codec_context.gop_size = max(1, round(fps))          # a keyframe every second: quick seeking
    # open the encoder and write the header now: PyAV would do it on the first frame, and opening NVENC holds Python
    # for ~100 ms, long enough to make the cameras skip frames when it happens while recording
    container.start_encoding()
    return container, stream, name


class VideoWriter:
    """Encodes one camera's color frames on its own thread. put() never blocks: it returns False when the queue is
    full (the recorder then drops that frame set and counts it)."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float = 30.0, queue_size: int = 30):
        self.path = Path(path)
        self.width, self.height, self.fps = width, height, fps
        # opened here, before the recording starts taking frames: opening a (hardware) encoder holds Python for a few
        # hundred ms, which made every camera skip frames when it happened at the start of a recording
        self._container, self._stream, self.encoder = _open_output(
            self.path, width, height, fps, {"cluster_time_limit": "1000", "flush_packets": "1"})  # crash: lose <~1 s
        self.frames = 0                                       # assigned (put) frames
        self.encoded = 0
        self.errors = 0
        self.last_error: str | None = None
        self._t0: float | None = None
        self._last_pts = -1
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"video-{self.path.parent.name}")
        self._thread.start()

    def full(self) -> bool:
        return self._q.full()

    def next_frame(self, t_ms: float) -> tuple[int, int]:
        """(video frame number, pts in ms) for the next frame, taken at camera time t_ms. Call from one thread."""
        if self._t0 is None:
            self._t0 = t_ms
        pts = max(int(round(t_ms - self._t0)), self._last_pts + 1)
        self._last_pts = pts
        n = self.frames
        self.frames += 1
        return n, pts

    def put(self, image: np.ndarray, pts: int) -> bool:
        try:
            self._q.put_nowait((image, pts))
            return True
        except queue.Full:
            return False

    @property
    def bytes(self) -> int:
        try:
            return os.path.getsize(self.path)
        except OSError:
            return 0

    def _run(self):
        import av
        container, stream = self._container, self._stream
        while True:
            item = self._q.get()
            if item is None:
                break
            image, pts = item
            try:
                if image.shape[1] != self.width or image.shape[0] != self.height:
                    image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="bgr24")
                frame.pts, frame.time_base = pts, MS
                for packet in stream.encode(frame):
                    container.mux(packet)
                self.encoded += 1
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self.last_error = repr(e)
        try:
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.last_error = repr(e)

    def close(self, timeout: float = 60.0) -> dict:
        self._q.put(None)
        self._thread.join(timeout)
        return {"file": self.path.name, "encoder": self.encoder, "frames": self.encoded, "errors": self.errors,
                "bytes": self.bytes}


class VideoReader:
    """Frames of a video by presentation time in ms (as stored in frames.csv). Reading forward decodes on; going
    back or far ahead seeks to the keyframe before and decodes from there."""

    def __init__(self, path: str | Path):
        import av
        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self._frames = None
        self._pos_ms = None                                   # pts of the last decoded frame
        self._cached: tuple[int, np.ndarray] | None = None

    def _pts_ms(self, frame) -> int:
        return int(round(float(frame.pts * frame.time_base) * 1000))

    def read(self, pts_ms: float) -> np.ndarray | None:
        """BGR image of the frame with this presentation time (None if there is none)."""
        pts_ms = int(round(pts_ms))
        if self._cached is not None and self._cached[0] == pts_ms:
            return self._cached[1]
        if self._frames is None or self._pos_ms is None or not (self._pos_ms < pts_ms <= self._pos_ms + 3000):
            self.container.seek(int(pts_ms / 1000 / self.stream.time_base), stream=self.stream, backward=True,
                                any_frame=False)
            self._frames = self.container.decode(self.stream)
        for frame in self._frames:
            t = self._pts_ms(frame)
            self._pos_ms = t
            if t == pts_ms:
                image = frame.to_ndarray(format="bgr24")
                self._cached = (t, image)
                return image
            if t > pts_ms:
                return None
        self._frames = None
        return None

    def close(self):
        self.container.close()


def export_preview(recording, out: str | Path | None = None, tile_width: int = 640, depth: bool = True,
                   progress=print) -> Path:
    """An MP4 to watch a recording: every camera side by side (color; depth below it), one video frame per frame set
    of sync.csv, at the recording's frame rate."""
    import av

    from .pointcloud import colorize_depth
    from .recording import Recording
    rec = recording if isinstance(recording, Recording) else Recording(recording)
    sets = rec.sets()
    if not sets:
        raise RuntimeError("the recording has no frame sets (sync.csv)")
    keys = rec.keys
    fps = float(rec.meta.get("config", {}).get("streams", {}).get("fps") or rec.fps or 30)
    tw = tile_width - tile_width % 2
    th = (tw * 9 // 16) & ~1
    rows = 2 if depth and any(rec.has(k, "depth") for k in keys) else 1
    W, H = tw * len(keys), th * rows
    out = Path(out) if out else rec.folder / "preview.mp4"
    container, stream, encoder = _open_output(out, W, H, fps, {"movflags": "+faststart"})
    t0 = float(sets[0]["timestamp_ms"])
    try:
        for n, s in enumerate(sets):
            canvas = np.zeros((H, W, 3), np.uint8)
            for c, key in enumerate(keys):
                idx = s["index"].get(key, -1)
                tiles = [rec.color(key, idx) if idx >= 0 else None]
                if rows == 2:
                    d = rec.depth(key, idx) if idx >= 0 else None
                    info = rec.meta["cameras"][key]
                    tiles.append(None if d is None else colorize_depth(d, info.get("depth_scale", 0.001), 0.15, 1.5))
                for r, img in enumerate(tiles):
                    if img is None:
                        continue
                    if img.ndim == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(img, (tw, th),
                                                                                    interpolation=cv2.INTER_AREA)
                cv2.putText(canvas, key + ("" if idx >= 0 else "  (no frame)"), (c * tw + 10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{(float(s['timestamp_ms']) - t0) / 1000:7.2f} s   set {s['set']}"
                        + ("" if s["complete"] else "   incomplete"), (10, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            frame = av.VideoFrame.from_ndarray(canvas, format="bgr24")
            frame.pts, frame.time_base = int(round(n * 1000 / fps)), MS
            for packet in stream.encode(frame):
                container.mux(packet)
            if progress and (n + 1) % 100 == 0:
                progress(f"{n + 1}/{len(sets)} frames")
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
        rec.close()
    if progress:
        progress(f"{len(sets)} frames ({encoder}) -> {out}")
    return out
