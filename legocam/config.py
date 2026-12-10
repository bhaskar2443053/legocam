"""Rig configuration (config/rig.json): which cameras, stream modes, sensor settings, board and preview options.

The app writes the file back whenever a setting changes in the UI, so the next start opens the same setup."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "rig.json"

DEPTH_PRESETS = ["default", "high_accuracy", "high_density", "medium_density", "hand", "remove_ir_pattern"]


@dataclass
class CameraSlot:
    key: str                 # stable name used in folders and calibrations (cam1, cam2, ...)
    serial: str = ""         # RealSense serial number; empty = the app picks a free connected camera
    label: str = ""          # free text shown in the UI, e.g. "front left"


@dataclass
class StreamConfig:
    """Stream modes. Changing any of these restarts the cameras."""
    color: bool = True
    depth: bool = True
    ir_left: bool = False
    ir_right: bool = False
    color_size: tuple[int, int] = (1280, 720)
    depth_size: tuple[int, int] = (848, 480)   # the IR streams use the depth resolution
    fps: int = 30
    hardware_sync: bool = False                # sync cable: first camera master, the others slaves (depth/IR only)


@dataclass
class SensorConfig:
    """Exposure and projector settings. Applied live, to every camera."""
    color_auto_exposure: bool = True
    color_exposure: int = 156                  # RGB sensor units of 100 us (156 = 15.6 ms)
    color_gain: int = 64
    color_auto_white_balance: bool = True
    color_white_balance: int = 4600            # kelvin
    depth_auto_exposure: bool = True           # stereo (IR) imagers: depth and IR streams
    depth_exposure_us: int = 8500
    depth_gain: int = 16
    emitter: bool = True                       # IR laser projector (dot pattern helps depth, shows in IR images)
    laser_power: int = 150                     # 0..360 mW
    depth_preset: str = "default"


@dataclass
class BoardConfig:
    """ChArUco calibration board. Default: the board printed for MCHOI (5 x 7, 30 mm squares)."""
    squares_x: int = 5
    squares_y: int = 7
    square_length_m: float = 0.030
    marker_length_m: float = 0.022
    dictionary: str = "DICT_4X4_50"
    thickness_m: float = 0.0                   # board (and backing plate) thickness: world z = 0 is under it


@dataclass
class PreviewConfig:
    """Point-cloud preview."""
    decimate: int = 2                          # top view: use every n-th depth pixel in x and y
    cloud_decimate: int = 1                    # 3D view: 1 = every depth pixel, 2 = every 2nd (1/4 of the points)...
    point_size: float = 2.0                    # 3D view: point diameter in depth-pixel footprints (1 = touching
                                               # on surfaces facing the camera; slanted ones need ~2)
    depth_min_m: float = 0.15
    depth_max_m: float = 1.5
    crop: bool = True                          # with a world frame: only show points inside the box below
    crop_min_m: tuple[float, float, float] = (-0.30, -0.30, -0.02)
    crop_max_m: tuple[float, float, float] = (0.45, 0.50, 0.40)
    rate_hz: float = 5.0                       # top view updates per second
    cloud_rate_hz: float = 30.0                # 3D view: at most this many updates per second
    gpu: bool = True                           # 3D view: build the cloud on an NVIDIA GPU (CuPy) if there is one


@dataclass
class RosConfig:
    """Publishing as ROS 2 topics (legocam/ros.py): through ROS 2 nodes in WSL, where ROS 2 is installed."""
    enabled: bool = False
    domain_id: int = 0                         # ROS_DOMAIN_ID (the MCHOI rig uses 42)
    namespace: str = "/legocam"                # topics /legocam/cam1/color/image_raw ..., frames legocam_cam1_...
    streams: tuple[str, ...] = ("color", "depth", "points")     # also "ir_left", "ir_right"
    color_jpeg: bool = False                   # color as sensor_msgs/CompressedImage (JPEG) instead of raw bgr8
    jpeg_quality: int = 90
    rate_hz: float = 0.0                       # images and point clouds per second per topic; 0 = every frame
    reliable: bool = True                      # reliable QoS: also matches best-effort subscribers
    world_frame: str = "legocam_world"         # TF frame of the calibration's world (the board on the table)
    distro: str = "Ubuntu-24.04"               # WSL distribution with ROS 2
    setup: tuple[str, ...] = ("/opt/ros/jazzy/setup.bash",)    # sourced before the node starts
    env: dict = field(default_factory=dict)    # extra environment, e.g. {"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}


@dataclass
class Config:
    cameras: list[CameraSlot] = field(default_factory=lambda: [CameraSlot("cam1"), CameraSlot("cam2"),
                                                                CameraSlot("cam3")])
    streams: StreamConfig = field(default_factory=StreamConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    board: BoardConfig = field(default_factory=BoardConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    ros: RosConfig = field(default_factory=RosConfig)
    reference: str = "cam1"                    # calibration frame until a world frame is set
    recordings_dir: str = "data/recordings"
    calibration_dir: str = "data/calibration"
    calibration_file: str = ""                 # calibration in use; empty = newest in calibration_dir
    path: Path | None = field(default=None, repr=False, compare=False)

    # -- paths --------------------------------------------------------------- #
    def resolve(self, value: str | Path) -> Path:
        p = Path(value)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def keys(self) -> list[str]:
        return [c.key for c in self.cameras]

    def slot(self, key: str) -> CameraSlot:
        return next(c for c in self.cameras if c.key == key)

    # -- (de)serialisation ---------------------------------------------------- #
    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("path", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        def build(kind, value):
            if not isinstance(value, dict):
                return kind()
            known = {f.name: f for f in fields(kind)}
            kwargs = {}
            for k, v in value.items():
                if k in known:
                    kwargs[k] = tuple(v) if isinstance(v, list) else v
            return kind(**kwargs)

        cfg = cls()
        if "cameras" in d:
            cfg.cameras = [build(CameraSlot, c) if "key" in c else CameraSlot(f"cam{i + 1}")
                           for i, c in enumerate(d["cameras"])]
        cfg.streams = build(StreamConfig, d.get("streams"))
        cfg.sensors = build(SensorConfig, d.get("sensors"))
        cfg.board = build(BoardConfig, d.get("board"))
        cfg.preview = build(PreviewConfig, d.get("preview"))
        cfg.ros = build(RosConfig, d.get("ros"))
        for k in ("reference", "recordings_dir", "calibration_dir", "calibration_file"):
            if k in d:
                setattr(cfg, k, d[k])
        if cfg.reference not in cfg.keys and cfg.cameras:
            cfg.reference = cfg.cameras[0].key
        return cfg


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = Config.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else Config()
    cfg.path = path
    return cfg


def save_config(cfg: Config, path: str | Path | None = None) -> Path:
    path = Path(path or cfg.path or DEFAULT_CONFIG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(path)
    cfg.path = path
    return path
