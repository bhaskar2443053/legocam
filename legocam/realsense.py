"""Intel RealSense (D400 series) camera worker: color + depth + left/right IR, live exposure settings, timestamps.

Timing: `global_time_enabled` is switched on, so frame timestamps of all cameras are in one host-clock domain (ms).
With frame metadata (Windows: Intel's registry patch, realsense_metadata_win10.ps1) that is the mid-exposure hardware
time mapped to the host clock; without it, the time the driver delivered the frame (a few ms of jitter). Cameras are
matched by these timestamps (legocam.sync). With a sync cable, `hardware_sync` makes the first camera master and the
others slaves so their depth/IR exposures start together (the D435 RGB sensor cannot be hardware-synchronised).
"""
from __future__ import annotations

import copy
import threading
import time

import numpy as np

from .camera import CameraWorker, FrameSet
from .config import SensorConfig, StreamConfig

try:
    import pyrealsense2 as rs
except ImportError:  # the simulated cameras and the offline tools work without it
    rs = None


def _require():
    if rs is None:
        raise RuntimeError("pyrealsense2 is not installed: pip install pyrealsense2")


def _info(dev, field):
    key = getattr(rs.camera_info, field)
    return dev.get_info(key) if dev.supports(key) else "?"


def list_devices() -> list[dict]:
    """Connected RealSense devices: [{serial, name, firmware, usb}]."""
    if rs is None:
        return []
    out = []
    for d in rs.context().query_devices():
        out.append({"serial": _info(d, "serial_number"), "name": _info(d, "name"),
                    "firmware": _info(d, "firmware_version"), "usb": _info(d, "usb_type_descriptor")})
    return out


def device_modes(serial: str) -> dict[str, list[tuple[int, int, int]]]:
    """Stream modes {color, depth, ir: [(w, h, fps)]} offered by one camera (bgr8 / z16 / y8)."""
    _require()
    dev = next((d for d in rs.context().query_devices() if _info(d, "serial_number") == serial), None)
    if dev is None:
        return {}
    want = {(rs.stream.color, rs.format.bgr8): "color", (rs.stream.depth, rs.format.z16): "depth",
            (rs.stream.infrared, rs.format.y8): "ir"}
    modes: dict[str, set] = {"color": set(), "depth": set(), "ir": set()}
    for s in dev.query_sensors():
        for p in s.get_stream_profiles():
            name = want.get((p.stream_type(), p.format()))
            if name and p.is_video_stream_profile():
                v = p.as_video_stream_profile()
                modes[name].add((v.width(), v.height(), p.fps()))
    return {k: sorted(v) for k, v in modes.items()}


def intrinsics_dict(profile) -> dict:
    i = profile.as_video_stream_profile().get_intrinsics()
    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
            "model": str(i.model).split(".")[-1], "coeffs": [float(c) for c in i.coeffs]}


def extrinsics_T(src_profile, dst_profile) -> list:
    """T_dst_from_src (4x4, metres) from librealsense extrinsics (rotation stored column-major)."""
    e = src_profile.get_extrinsics_to(dst_profile)
    T = np.eye(4)
    T[:3, :3] = np.array(e.rotation, dtype=float).reshape(3, 3, order="F")
    T[:3, 3] = e.translation
    return T.tolist()


class RealSenseCamera(CameraWorker):
    backend = "realsense"

    def __init__(self, key: str, serial: str, label: str, streams: StreamConfig, sensors: SensorConfig,
                 sync_role: int = 0, start_delay: float = 0.0):
        super().__init__(key, serial, label)
        self.streams = copy.deepcopy(streams)
        self.sensors = copy.deepcopy(sensors)
        self.sync_role = sync_role            # 0 = free running, 1 = master, 2 = slave
        self.start_delay = start_delay
        self._pending: SensorConfig | None = None
        self._settings_due = threading.Event()
        self._applied: SensorConfig | None = None
        self._dev = None
        self.exposure_state = ""

    # -- settings ------------------------------------------------------------ #
    def set_sensors(self, sensors: SensorConfig):
        self._pending = copy.deepcopy(sensors)
        self._settings_due.set()

    def _settings_loop(self):
        """Applies settings changed while streaming. Each option is a USB read/write of 10-20 ms: done in the frame
        loop, a change of exposure or projector made every camera skip frames."""
        while not self.stop_event.is_set():
            if not self._settings_due.wait(0.2):
                continue
            self._settings_due.clear()
            s, self._pending = self._pending, None
            if s is not None:
                try:
                    self._apply_sensors(s)
                except Exception as e:  # noqa: BLE001
                    self.note(f"could not apply settings: {e}")

    def _opt(self, sensor, option, value):
        if sensor is None or not sensor.supports(option):
            return
        try:
            if abs(sensor.get_option(option) - float(value)) > 1e-6:
                sensor.set_option(option, float(value))
        except RuntimeError as e:
            self.note(f"could not set {str(option).split('.')[-1]} = {value}: {e}")

    def _apply_sensors(self, s: SensorConfig):
        prev, self._applied = self._applied, copy.deepcopy(s)
        dev = self._dev
        try:
            color = dev.first_color_sensor()
        except RuntimeError:
            color = None
        stereo = dev.first_depth_sensor()
        o = rs.option
        if color is not None:
            self._opt(color, o.auto_exposure_priority, 0)    # keep the frame rate in dim light
            self._opt(color, o.enable_auto_exposure, int(s.color_auto_exposure))
            if not s.color_auto_exposure:
                self._opt(color, o.exposure, s.color_exposure)
                self._opt(color, o.gain, s.color_gain)
            self._opt(color, o.enable_auto_white_balance, int(s.color_auto_white_balance))
            if not s.color_auto_white_balance:
                self._opt(color, o.white_balance, s.color_white_balance)
        if prev is None or prev.depth_preset != s.depth_preset:
            self._opt(stereo, o.emitter_on_off, 0)           # alternating laser blocks the presets
            preset = getattr(rs.rs400_visual_preset, s.depth_preset, None)
            if preset is not None:
                self._opt(stereo, o.visual_preset, int(preset))
        self._opt(stereo, o.enable_auto_exposure, int(s.depth_auto_exposure))
        if not s.depth_auto_exposure:
            self._opt(stereo, o.exposure, s.depth_exposure_us)
            self._opt(stereo, o.gain, s.depth_gain)
        self._opt(stereo, o.emitter_enabled, int(s.emitter))
        if s.emitter:
            self._opt(stereo, o.laser_power, s.laser_power)

    def _restore_defaults(self):
        """Leave the camera as other programs expect it: auto exposure, laser on, free running."""
        try:
            o = rs.option
            for x in self._dev.query_sensors():
                self._opt(x, o.enable_auto_exposure, 1)
            stereo = self._dev.first_depth_sensor()
            self._opt(stereo, o.emitter_enabled, 1)
            self._opt(stereo, o.inter_cam_sync_mode, 0)
        except Exception:  # noqa: BLE001
            pass

    # -- stream ------------------------------------------------------------- #
    def _describe(self) -> str:
        st = self.streams
        parts = []
        if st.color:
            parts.append(f"color {st.color_size[0]}x{st.color_size[1]}")
        ir = [n for n, on in (("depth", st.depth), ("IR left", st.ir_left), ("IR right", st.ir_right)) if on]
        if ir:
            parts.append(" + ".join(ir) + f" {st.depth_size[0]}x{st.depth_size[1]}")
        return ", ".join(parts) + f" at {st.fps} fps"

    def _start(self):
        _require()
        dev = next((d for d in rs.context().query_devices() if _info(d, "serial_number") == self.serial), None)
        if dev is None:
            raise RuntimeError(f"camera {self.serial} is not connected")
        self._dev = dev
        usb = _info(dev, "usb_type_descriptor")
        self.info.update(name=_info(dev, "name"), firmware=_info(dev, "firmware_version"), usb=usb,
                         fps=self.streams.fps, streams=self.streams.__dict__.copy())
        if usb.startswith("2"):
            self.note(f"connected over USB {usb}: use a USB 3 port and cable for full resolution and frame rate")
        for x in dev.query_sensors():
            self._opt(x, rs.option.global_time_enabled, 1)
        self._opt(dev.first_depth_sensor(), rs.option.inter_cam_sync_mode, self.sync_role)

        st = self.streams
        cfg = rs.config()
        cfg.enable_device(self.serial)
        if st.color:
            cfg.enable_stream(rs.stream.color, st.color_size[0], st.color_size[1], rs.format.bgr8, st.fps)
        if st.depth:
            cfg.enable_stream(rs.stream.depth, st.depth_size[0], st.depth_size[1], rs.format.z16, st.fps)
        if st.ir_left:
            cfg.enable_stream(rs.stream.infrared, 1, st.depth_size[0], st.depth_size[1], rs.format.y8, st.fps)
        if st.ir_right:
            cfg.enable_stream(rs.stream.infrared, 2, st.depth_size[0], st.depth_size[1], rs.format.y8, st.fps)
        if not (st.color or st.depth or st.ir_left or st.ir_right):
            raise RuntimeError("no stream enabled")
        pipe = rs.pipeline()
        if not cfg.can_resolve(rs.pipeline_wrapper(pipe)):
            hint = " It is on USB 2: use a USB 3 port/cable." if usb.startswith("2") else ""
            raise RuntimeError(f"this camera cannot stream {self._describe()}.{hint}")
        profile = None
        for attempt in range(3):                  # opening several cameras at once can fail on Windows
            try:
                profile = pipe.start(cfg)
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(0.5)
        self._apply_sensors(self.sensors)

        # intrinsics of the running streams, factory extrinsics to the color camera (also when color is off)
        intr = {}
        for name, stream, index in (("color", rs.stream.color, 0), ("depth", rs.stream.depth, 0),
                                    ("ir_left", rs.stream.infrared, 1), ("ir_right", rs.stream.infrared, 2)):
            if getattr(st, name):
                intr[name] = intrinsics_dict(profile.get_stream(stream, index) if index else profile.get_stream(stream))
        all_profiles = [p for s in dev.query_sensors() for p in s.get_stream_profiles()]
        color_p = next((p for p in all_profiles if p.stream_type() == rs.stream.color), None)
        depth_p = next((p for p in all_profiles if p.stream_type() == rs.stream.depth), None)
        ir_p = {i: next((p for p in all_profiles if p.stream_type() == rs.stream.infrared and p.stream_index() == i),
                        None) for i in (1, 2)}
        if color_p is not None:
            if depth_p is not None:
                self.info["T_color_from_depth"] = extrinsics_T(depth_p, color_p)
            for i, name in ((1, "ir_left"), (2, "ir_right")):
                if ir_p[i] is not None:
                    self.info[f"T_color_from_{name}"] = extrinsics_T(ir_p[i], color_p)
        self.info.update(intrinsics=intr, depth_scale=float(dev.first_depth_sensor().get_depth_scale()),
                         sync_role=self.sync_role)
        return pipe

    def run(self):
        if self.stop_event.wait(self.start_delay):
            self.ready.set()
            return
        try:
            pipe = self._start()
        except Exception as e:  # noqa: BLE001
            self.error, self.status = str(e), "error"
            self.ready.set()
            return
        self.status = "streaming"
        self.ready.set()
        last: dict[str, int] = {}
        seq = 0
        md = rs.frame_metadata_value
        meta_fields = {"sensor_ts_us": md.sensor_timestamp, "exposure": md.actual_exposure, "gain": md.gain_level}
        settings = threading.Thread(target=self._settings_loop, daemon=True, name=f"settings-{self.key}")
        settings.start()
        try:
            while not self.stop_event.is_set():
                try:
                    frames = pipe.wait_for_frames(2000)
                except RuntimeError:
                    self.status = "no frames (timeout)"
                    continue
                t_host = time.time()
                fs = FrameSet(self.key, seq, t_host, 0.0)
                for name, f in (("color", frames.get_color_frame()), ("depth", frames.get_depth_frame()),
                                ("ir_left", frames.get_infrared_frame(1)), ("ir_right", frames.get_infrared_frame(2))):
                    if not f:
                        continue
                    n = f.get_frame_number()
                    if last.get(name) == n:            # the syncer re-sent an old frame with a new one of another stream
                        continue
                    if name in last and n > last[name] + 1:
                        self.frame_gaps[name] += n - last[name] - 1
                    last[name] = n
                    setattr(fs, name, np.asanyarray(f.get_data()).copy())
                    domain = str(f.get_frame_timestamp_domain()).split(".")[-1]
                    m = {"frame": n, "ts_ms": f.get_timestamp(), "domain": domain}
                    for k, field in meta_fields.items():
                        if f.supports_frame_metadata(field):
                            m[k] = int(f.get_frame_metadata(field))
                    fs.meta[name] = m
                if not fs.meta:
                    continue
                first = fs.meta[fs.streams[0]]
                if "metadata" not in self.info:
                    self.info["metadata"] = "sensor_ts_us" in first
                    self.info["timestamp_domain"] = first["domain"]
                    if not self.info["metadata"]:
                        self.note("no frame metadata: timestamps are driver arrival times (apply Intel's metadata "
                                  "patch for hardware timestamps)")
                # hardware_clock = this camera's own clock, not comparable between cameras: use host time instead
                fs.timestamp_ms = t_host * 1000.0 if first["domain"] == "hardware_clock" else first["ts_ms"]
                seq += 1
                self.status = "streaming"
                self.publish(fs)
        finally:
            self.stop_event.set()                       # also ends the settings thread if the loop failed
            settings.join(timeout=3)
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001
                pass
            self._restore_defaults()
            self.status = "stopped"
