"""legocam: preview, record and calibrate three RealSense RGB-D cameras looking at LEGO; live point cloud.

Window
  top rows     cameras (by serial), stream modes (restart the cameras), exposure / projector (apply live)
  left         the three camera views (Color / Depth / IR) and a top-down view of the fused point cloud
  right        Record tab: record all cameras (Space).  Calibrate tab: capture board poses (C), solve, set the world
               frame, load a calibration.
  3D view      opens the Rerun viewer with the live fused point cloud.
Keys: Space = record / stop, C = capture a calibration pose (Calibrate tab).
"""
from __future__ import annotations

import copy
import os
import queue
import sys
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from .board import Board, Detection
from .calibration import (Calibration, CameraModel, CaptureSession, calibrate_session, find_latest,
                          set_world_from_board)
from .camera import STREAMS, CameraWorker, FrameSet
from .config import DEPTH_PRESETS, Config, save_config
from .pointcloud import CloudBuilder, colorize_depth, crop, top_view
from .recorder import Recorder, new_recording_folder
from .ros import RATES, clean_namespace
from .sync import match_latest, nearest_with

FONT = cv2.FONT_HERSHEY_SIMPLEX
VIEWS = {"Color": "color", "Depth": "depth", "IR left": "ir_left", "IR right": "ir_right"}
CLOUD_DETAIL = {"every depth pixel": 1, "every 2nd pixel (1/4)": 2, "every 4th pixel (1/16)": 4}   # 3D view
DEFAULT_COLOR = [(1920, 1080), (1280, 720), (960, 540), (848, 480), (640, 480), (640, 360)]
DEFAULT_DEPTH = [(1280, 720), (848, 480), (640, 480), (640, 360), (480, 270), (424, 240)]
COLOR_EXPOSURES_MS = ["0.1", "0.2", "0.5", "1", "2", "3.9", "7.8", "15.6", "31.2", "62.5", "125", "250"]


# --------------------------------------------------------------------------- #
# Cameras
# --------------------------------------------------------------------------- #
class CameraManager:
    """Starts/stops the camera workers (RealSense or simulated)."""

    def __init__(self, synthetic: bool):
        self.synthetic = synthetic
        self.cameras: list[CameraWorker] = []
        self.scene = None
        self.lock = threading.Lock()

    def start(self, cfg: Config):
        if self.synthetic:
            from .synthetic import make_synthetic_rig
            self.scene, cams = make_synthetic_rig(cfg)
        else:
            from .realsense import RealSenseCamera
            cams = []
            assigned = [s for s in cfg.cameras if s.serial]
            for i, slot in enumerate(assigned):
                role = (1 if i == 0 else 2) if cfg.streams.hardware_sync else 0
                cams.append(RealSenseCamera(slot.key, slot.serial, slot.label, cfg.streams, cfg.sensors,
                                            sync_role=role, start_delay=0.4 * i))
        for c in cams:
            c.start()
        with self.lock:
            self.cameras = cams

    def stop(self):
        with self.lock:
            cams, self.cameras = self.cameras, []
        for c in cams:
            c.stop_event.set()
        for c in cams:
            c.stop(timeout=8)
        if self.scene is not None:
            self.scene.stop_animation()

    def list(self) -> list[CameraWorker]:
        with self.lock:
            return list(self.cameras)

    def set_sensors(self, s):
        for c in self.list():
            c.set_sensors(s)


def fit(img: np.ndarray, w: int, h: int) -> tuple[np.ndarray, float, int, int]:
    """Letterbox `img` into w x h. Returns (tile, scale, x0, y0)."""
    tile = np.zeros((h, w, 3), np.uint8)
    ih, iw = img.shape[:2]
    k = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * k)), max(1, int(ih * k))
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    tile[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return tile, k, x0, y0


def safe_print(msg: str):
    """Console log that never fails (pipes on Windows are cp1252; pythonw has no console)."""
    try:
        print(msg, flush=True)
    except Exception:  # noqa: BLE001
        pass


def text(img, s, org, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, root: tk.Tk, cfg: Config, synthetic: bool = False):
        self.root, self.cfg = root, cfg
        self.synthetic = synthetic
        self.manager = CameraManager(synthetic)
        self.board = Board(cfg.board)
        self.devices: list[dict] = []
        self.modes: dict[str, list] = {}
        self.calibration: Calibration | None = None
        self.session: CaptureSession | None = None
        self.recorder: Recorder | None = None
        self.last_rec: dict | None = None                  # summary of the last recording, for the Record tab
        self.viewer = None
        self.ros = None                                    # RosPublisher while publishing ROS 2 topics
        self.events: queue.Queue = queue.Queue()         # (callable) to run on the Tk thread
        self.message, self.message_t = "", 0.0
        self.photo = None
        self.gen = 0
        self._restart_lock = threading.Lock()
        self._busy = False                                # calibration solve / capture running
        self.dets: dict[str, tuple[Detection | None, float, float]] = {}   # key -> (det, ts_ms, scale used)
        self.det_hist: dict[str, deque] = {}
        self.top_img: np.ndarray | None = None
        self.builder = CloudBuilder()
        self.spread_ms: float | None = None
        self.stop_event = threading.Event()
        self._save_due = 0.0

        self.flag_detect = False                          # mirrors of Tk state, read by background threads
        self.flag_top = True
        self._load_calibration_from_config()
        self._build_ui()
        self._refresh_devices()
        self._fill_modes()
        self._restart()
        if self.cfg.ros.enabled:
            self._start_ros()
        threading.Thread(target=self._detect_loop, daemon=True, name="board-detect").start()
        threading.Thread(target=self._top_loop, daemon=True, name="top-view").start()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.bind("<space>", lambda e: self._key(e, self.toggle_record))
        root.bind("<KeyPress-c>", lambda e: self._key(e, self.capture_pose))
        root.after(30, self._tick)

    # ================================================================ UI === #
    def _build_ui(self):
        r = self.root
        r.title("LEGO cameras: record, calibrate, point cloud" + ("  [simulated cameras]" if self.synthetic else ""))
        r.geometry("1680x980")
        r.minsize(1100, 700)
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Treeview", rowheight=20, font=("Consolas", 9))
        s = self.cfg.streams
        se = self.cfg.sensors

        # row 1: cameras
        row1 = ttk.Frame(r, padding=(8, 6, 8, 2))
        row1.pack(side="top", fill="x")
        ttk.Label(row1, text="Cameras", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        self.cam_boxes: dict[str, ttk.Combobox] = {}
        for slot in self.cfg.cameras:
            ttk.Label(row1, text=slot.key).pack(side="left")
            box = ttk.Combobox(row1, state="readonly", width=30)
            box.pack(side="left", padx=(3, 10))
            box.bind("<<ComboboxSelected>>", lambda e, k=slot.key: self._on_camera_pick(k))
            self.cam_boxes[slot.key] = box
        self.refresh_btn = ttk.Button(row1, text="⟳", width=3, takefocus=0, command=self._refresh_and_restart)
        self.refresh_btn.pack(side="left")
        ttk.Button(row1, text="Open data folder", takefocus=0,
                   command=lambda: self._open(self.cfg.resolve("data"))).pack(side="right")
        self.view3d_btn = ttk.Button(row1, text="3D point cloud…", takefocus=0, command=self.toggle_3d)
        self.view3d_btn.pack(side="right", padx=6)

        # row 2: streams (restart)
        row2 = ttk.Frame(r, padding=(8, 2))
        row2.pack(side="top", fill="x")
        ttk.Label(row2, text="Streams", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        self.v_color = tk.BooleanVar(value=s.color)
        self.v_depth = tk.BooleanVar(value=s.depth)
        self.v_irl = tk.BooleanVar(value=s.ir_left)
        self.v_irr = tk.BooleanVar(value=s.ir_right)
        self.v_hwsync = tk.BooleanVar(value=s.hardware_sync)
        self.stream_widgets = []
        w = ttk.Checkbutton(row2, text="Color", variable=self.v_color, takefocus=0, command=self._on_streams)
        w.pack(side="left")
        self.color_res = ttk.Combobox(row2, state="readonly", width=10)
        self.color_res.pack(side="left", padx=(2, 12))
        self.color_res.bind("<<ComboboxSelected>>", self._on_streams)
        self.stream_widgets += [w, self.color_res]
        for text_, var in (("Depth", self.v_depth), ("IR left", self.v_irl), ("IR right", self.v_irr)):
            w = ttk.Checkbutton(row2, text=text_, variable=var, takefocus=0, command=self._on_streams)
            w.pack(side="left")
            self.stream_widgets.append(w)
        self.depth_res = ttk.Combobox(row2, state="readonly", width=10)
        self.depth_res.pack(side="left", padx=(2, 12))
        self.depth_res.bind("<<ComboboxSelected>>", self._on_streams)
        ttk.Label(row2, text="FPS").pack(side="left")
        self.fps_box = ttk.Combobox(row2, state="readonly", width=4)
        self.fps_box.pack(side="left", padx=(2, 12))
        self.fps_box.bind("<<ComboboxSelected>>", self._on_streams)
        ttk.Label(row2, text="Depth preset").pack(side="left")
        self.preset_box = ttk.Combobox(row2, state="readonly", width=15, values=DEPTH_PRESETS)
        self.preset_box.set(se.depth_preset)
        self.preset_box.pack(side="left", padx=(2, 12))
        self.preset_box.bind("<<ComboboxSelected>>", self._on_sensors)
        w = ttk.Checkbutton(row2, text="Hardware sync (cable: first camera master)", variable=self.v_hwsync,
                            takefocus=0, command=self._on_streams)
        w.pack(side="left")
        self.stream_widgets += [self.depth_res, self.fps_box, w]

        # row 3: exposure (live)
        row3 = ttk.Frame(r, padding=(8, 2, 8, 6))
        row3.pack(side="top", fill="x")
        ttk.Label(row3, text="Exposure", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        self.v_cae = tk.BooleanVar(value=se.color_auto_exposure)
        ttk.Checkbutton(row3, text="Color auto", variable=self.v_cae, takefocus=0,
                        command=self._on_sensors).pack(side="left")
        self.v_cexp = tk.StringVar(value=f"{se.color_exposure / 10:g}")
        self.v_cgain = tk.StringVar(value=str(se.color_gain))
        self._spin(row3, "  ms", self.v_cexp, values=COLOR_EXPOSURES_MS, width=6)
        self._spin(row3, "  gain", self.v_cgain, 0, 128, 4)
        self.v_awb = tk.BooleanVar(value=se.color_auto_white_balance)
        ttk.Checkbutton(row3, text="auto white bal.", variable=self.v_awb, takefocus=0,
                        command=self._on_sensors).pack(side="left", padx=(8, 0))
        ttk.Separator(row3, orient="vertical").pack(side="left", fill="y", padx=10)
        self.v_dae = tk.BooleanVar(value=se.depth_auto_exposure)
        ttk.Checkbutton(row3, text="Depth/IR auto", variable=self.v_dae, takefocus=0,
                        command=self._on_sensors).pack(side="left")
        self.v_dexp = tk.StringVar(value=str(se.depth_exposure_us))
        self.v_dgain = tk.StringVar(value=str(se.depth_gain))
        self._spin(row3, "  µs", self.v_dexp, 20, 33000, 250, width=6)
        self._spin(row3, "  gain", self.v_dgain, 16, 248, 8)
        ttk.Separator(row3, orient="vertical").pack(side="left", fill="y", padx=10)
        self.v_emit = tk.BooleanVar(value=se.emitter)
        ttk.Checkbutton(row3, text="IR projector", variable=self.v_emit, takefocus=0,
                        command=self._on_sensors).pack(side="left")
        self.v_laser = tk.StringVar(value=str(se.laser_power))
        self._spin(row3, "  power mW", self.v_laser, 0, 360, 30)

        # status + warning bars
        self.status = ttk.Label(r, anchor="w", padding=(8, 3))
        self.status.pack(side="bottom", fill="x")
        self.warn = tk.Label(r, anchor="w", padx=8, fg="#7a4b00", bg="#fff3cd", font=("Segoe UI", 9),
                             justify="left")

        # main: view + side panel
        main = ttk.Frame(r)
        main.pack(side="top", fill="both", expand=True)
        side = ttk.Frame(main, padding=(6, 0, 8, 6), width=440)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=(0, 6))
        bar = ttk.Frame(left)
        bar.pack(side="top", fill="x", pady=(0, 4))
        ttk.Label(bar, text="View").pack(side="left")
        self.v_view = tk.StringVar(value="Color")
        for name in VIEWS:
            ttk.Radiobutton(bar, text=name, value=name, variable=self.v_view, takefocus=0).pack(side="left", padx=4)
        self.v_top = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Top view of point cloud", variable=self.v_top, takefocus=0).pack(side="left", padx=12)
        self.v_board = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Show board corners", variable=self.v_board, takefocus=0).pack(side="left")
        ttk.Label(bar, text="3D points").pack(side="left", padx=(16, 4))
        self.detail_box = ttk.Combobox(bar, values=list(CLOUD_DETAIL), state="readonly", width=20, takefocus=0)
        dec = max(1, int(self.cfg.preview.cloud_decimate))
        self.detail_box.set(next((k for k, v in CLOUD_DETAIL.items() if v == dec), f"every {dec}th pixel"))
        self.detail_box.bind("<<ComboboxSelected>>", self._on_detail)
        self.detail_box.pack(side="left")
        ttk.Label(bar, text="size").pack(side="left", padx=(8, 4))
        self.v_psize = tk.StringVar(value=f"{self.cfg.preview.point_size:g}")
        ttk.Spinbox(bar, from_=0.5, to=5, increment=0.5, width=4, textvariable=self.v_psize, takefocus=0,
                    command=self._on_detail).pack(side="left")
        self.v_psize.trace_add("write", lambda *_: self._on_detail())
        self.viewf = tk.Frame(left, bg="black")
        self.viewf.pack(fill="both", expand=True)
        self.view = tk.Label(self.viewf, bg="black", fg="#bbb", text="Starting cameras…", font=("Segoe UI", 14))
        self.view.place(x=0, y=0, relwidth=1, relheight=1)

        self.tabs = ttk.Notebook(side)
        self.tabs.pack(fill="both", expand=True)
        self._build_record_tab()
        self._build_calibrate_tab()
        self._build_ros_tab()

    def _build_ros_tab(self):
        t = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(t, text="ROS 2")
        r = self.cfg.ros
        self.v_ros = tk.BooleanVar(value=r.enabled)
        ttk.Checkbutton(t, text="Publish the cameras as ROS 2 topics", variable=self.v_ros, takefocus=0,
                        command=self._on_ros_toggle).pack(anchor="w")
        self.ros_state = ttk.Label(t, text="", wraplength=410, justify="left", padding=(0, 4))
        self.ros_state.pack(fill="x")
        f = ttk.Frame(t)
        f.pack(fill="x", pady=(2, 6))
        ttk.Label(f, text="Domain ID").grid(row=0, column=0, sticky="w")
        self.v_ros_domain = tk.StringVar(value=str(r.domain_id))
        sp = ttk.Spinbox(f, from_=0, to=232, width=5, textvariable=self.v_ros_domain, command=self._on_ros_settings)
        sp.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(f, text="Namespace").grid(row=0, column=2, sticky="w", padx=(12, 0))
        self.v_ros_ns = tk.StringVar(value=r.namespace)
        ns = ttk.Entry(f, textvariable=self.v_ros_ns, width=16)
        ns.grid(row=0, column=3, sticky="w", padx=4)
        for w in (sp, ns):
            w.bind("<Return>", self._on_ros_settings)
            w.bind("<FocusOut>", self._on_ros_settings)
        ttk.Label(f, text="Publish").grid(row=1, column=0, sticky="w", pady=(6, 0))
        sv = ttk.Frame(f)
        sv.grid(row=1, column=1, columnspan=3, sticky="w", pady=(6, 0))
        self.v_ros_streams = {k: tk.BooleanVar(value=k in r.streams) for k in ("color", "depth", "ir_left", "ir_right",
                                                                                "points")}
        for k, lbl in (("color", "color"), ("depth", "depth"), ("ir_left", "IR left"), ("ir_right", "IR right"),
                       ("points", "point cloud")):
            ttk.Checkbutton(sv, text=lbl, variable=self.v_ros_streams[k], takefocus=0,
                            command=self._on_ros_settings).pack(side="left", padx=(0, 6))
        ttk.Label(f, text="Color as").grid(row=2, column=0, sticky="w", pady=(6, 0))
        cf = ttk.Frame(f)
        cf.grid(row=2, column=1, columnspan=3, sticky="w", pady=(6, 0))
        self.v_ros_jpeg = tk.BooleanVar(value=r.color_jpeg)
        ttk.Radiobutton(cf, text="raw (bgr8)", value=False, variable=self.v_ros_jpeg, takefocus=0,
                        command=self._on_ros_settings).pack(side="left")
        ttk.Radiobutton(cf, text="JPEG (…/compressed, ~10x less data)", value=True, variable=self.v_ros_jpeg,
                        takefocus=0, command=self._on_ros_settings).pack(side="left", padx=8)
        ttk.Label(f, text="Rate").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.ros_rate = ttk.Combobox(f, values=list(RATES), state="readonly", width=20, takefocus=0)
        self.ros_rate.set(next((k for k, v in RATES.items() if v == r.rate_hz), f"{r.rate_hz:g} per second"))
        self.ros_rate.bind("<<ComboboxSelected>>", self._on_ros_settings)
        self.ros_rate.grid(row=3, column=1, columnspan=3, sticky="w", pady=(6, 0))
        cols = ("topic", "Hz", "MB/s", "subs")
        self.ros_tree = ttk.Treeview(t, columns=cols, show="headings", height=14)
        for c, w, a in zip(cols, (260, 45, 50, 40), ("w", "center", "center", "center")):
            self.ros_tree.heading(c, text=c, anchor=a)
            self.ros_tree.column(c, width=w, anchor=a, stretch=c == "topic")
        self.ros_tree.pack(fill="both", expand=True)
        ttk.Label(t, wraplength=410, justify="left", foreground="#555", text=(
            "Published by ROS 2 nodes in WSL (Ubuntu-24.04, ROS 2 Jazzy), the same way as MCHOI's bridge. Topics as "
            "in Intel's realsense-ros: <ns>/cam1/color/image_raw, .../camera_info, depth/image_rect_raw (16UC1, mm), "
            "infra1/2, plus <ns>/points (all cameras, world frame) and /tf_static (calibrated camera poses). "
            "Try in WSL: ros2 topic list, or rviz2 with Fixed Frame legocam_world. subs = subscribers.")
                  ).pack(fill="x", side="bottom", pady=(6, 0))

    def _on_ros_toggle(self):
        if self.v_ros.get():
            # a domain or namespace typed but not confirmed with Enter counts too: ticking the box takes no focus,
            # so the entries' FocusOut has not applied it yet
            self._on_ros_settings()
        self.cfg.ros.enabled = bool(self.v_ros.get())
        self._save_config()
        if self.cfg.ros.enabled:
            self._start_ros()
        else:
            self._stop_ros()

    def _on_ros_settings(self, *_):
        r = self.cfg.ros
        try:
            r.domain_id = max(0, min(232, int(self.v_ros_domain.get())))
        except ValueError:
            pass
        self.v_ros_domain.set(str(r.domain_id))
        r.namespace = clean_namespace(self.v_ros_ns.get()) or "/legocam"
        self.v_ros_ns.set(r.namespace)
        r.streams = tuple(k for k, v in self.v_ros_streams.items() if v.get())
        r.color_jpeg = bool(self.v_ros_jpeg.get())
        r.rate_hz = RATES.get(self.ros_rate.get(), r.rate_hz)
        self._save_config()
        # streams, namespace, color format and rate apply live; another domain needs new ROS 2 nodes
        if self.ros is not None and self.ros.domain_id != r.domain_id:
            self._stop_ros()
            self._start_ros()

    def _start_ros(self):
        if self.ros is not None:
            return
        from .ros import RosPublisher
        self.ros = RosPublisher(lambda: {"cameras": [c for c in self.manager.list() if c.status == "streaming"],
                                         "calibration": self.calibration, "preview": self.cfg.preview,
                                         "ros": self.cfg.ros}, self.cfg.keys)

    def _stop_ros(self):
        pub, self.ros = self.ros, None
        if pub is not None:
            threading.Thread(target=pub.close, daemon=True, name="ros-close").start()

    def _update_ros(self, parts: list[str]):
        self.ros_tree.delete(*self.ros_tree.get_children())
        if self.ros is None:
            self.ros_state.configure(foreground="", text="Off. Turn on to publish through ROS 2 in WSL "
                                                         f"({self.cfg.ros.distro}).")
            return
        st = self.ros.status()
        h = st["hello"]
        if st["problems"]:
            self.ros_state.configure(foreground="#b00020", text="⚠ " + "\n⚠ ".join(st["problems"][:3]))
            parts.append("ROS 2: problem (see the ROS 2 tab)")
        elif st["starting"] or h is None:
            self.ros_state.configure(foreground="", text="Starting the ROS 2 nodes in WSL…")
        else:
            text_ = f"Publishing: ROS 2 {h.get('distro')} in WSL, domain {h.get('domain')}, {h.get('rmw')}."
            if h.get("profile"):
                text_ += f"\nFast DDS: {h['profile']}."
            if st["notes"]:
                text_ += "\n" + "\n".join(st["notes"][:3])
            self.ros_state.configure(foreground="", text=text_)
            parts.append(f"ROS 2: {st['hz']:.0f} msgs/s, {st['mbps']:.0f} MB/s")
        for row in st["topics"]:
            info = row["type"] == "info"
            self.ros_tree.insert("", "end", values=(("    " if info else "") + row["topic"], f"{row['hz']:.0f}",
                                                    "" if info else f"{row['mbps']:.1f}",
                                                    "" if row["subs"] is None else row["subs"]))

    def _spin(self, parent, label, var, lo=None, hi=None, inc=None, width=5, values=None):
        ttk.Label(parent, text=label).pack(side="left")
        if values:
            sp = ttk.Spinbox(parent, values=values, textvariable=var, width=width, command=self._on_sensors)
        else:
            sp = ttk.Spinbox(parent, from_=lo, to=hi, increment=inc, textvariable=var, width=width,
                             command=self._on_sensors)
        sp.pack(side="left", padx=(2, 0))
        sp.bind("<Return>", self._on_sensors)
        sp.bind("<FocusOut>", self._on_sensors)
        return sp

    def _build_record_tab(self):
        t = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(t, text="Record")
        f = ttk.Frame(t)
        f.pack(fill="x")
        ttk.Label(f, text="Name").grid(row=0, column=0, sticky="w")
        self.v_name = tk.StringVar(value="")
        self.name_entry = tk.Entry(f, textvariable=self.v_name, width=30)
        self.name_entry.grid(row=0, column=1, sticky="we", padx=4)
        ttk.Label(f, text="Save").grid(row=1, column=0, sticky="w", pady=(6, 0))
        sv = ttk.Frame(f)
        sv.grid(row=1, column=1, sticky="w", pady=(6, 0))
        self.v_save = {s: tk.BooleanVar(value=True) for s in STREAMS}
        for s, lbl in (("color", "color"), ("depth", "depth"), ("ir_left", "IR left"), ("ir_right", "IR right")):
            ttk.Checkbutton(sv, text=lbl, variable=self.v_save[s], takefocus=0).pack(side="left", padx=(0, 6))
        ttk.Label(f, text="Color as").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.v_cfmt = tk.StringVar(value="jpg")
        self.v_cfmt.trace_add("write", self._on_color_format)
        cf = ttk.Frame(f)
        cf.grid(row=2, column=1, sticky="w", pady=(6, 0))
        ttk.Radiobutton(cf, text="JPEG 95 (small)", value="jpg", variable=self.v_cfmt, takefocus=0).pack(side="left")
        ttk.Radiobutton(cf, text="PNG (lossless)", value="png", variable=self.v_cfmt, takefocus=0).pack(side="left",
                                                                                                         padx=8)
        ttk.Radiobutton(cf, text="Video (H.264, ~8x smaller)", value="video", variable=self.v_cfmt,
                        takefocus=0).pack(side="left")
        f.columnconfigure(1, weight=1)
        self.rec_btn = tk.Button(t, text="●  Record (Space)", takefocus=0, relief="raised", bg="#c62828", fg="white",
                                 activebackground="#8e0000", activeforeground="white", font=("Segoe UI", 11, "bold"),
                                 command=self.toggle_record)
        self.rec_btn.pack(fill="x", pady=10)
        cols = ("cam", "fps", "frames", "written", "dropped")
        self.rec_tree = ttk.Treeview(t, columns=cols, show="headings", height=4)
        for c, w in zip(cols, (60, 60, 80, 80, 70)):
            self.rec_tree.heading(c, text=c)
            self.rec_tree.column(c, width=w, anchor="center")
        self.rec_tree.pack(fill="x")
        self.rec_info = ttk.Label(t, text="", wraplength=410, justify="left", padding=(0, 8))
        self.rec_info.pack(fill="x")
        ttk.Label(t, wraplength=410, justify="left", foreground="#555", text=(
            "Every frame of every camera is saved as it arrives (depth and IR as 16/8-bit PNG), with its "
            "timestamps. When you stop, sync.csv pairs the cameras' frames into time-matched sets. "
            "Folder: data/recordings/<date>_<time>_<name>/")).pack(fill="x", side="bottom")

    def _build_calibrate_tab(self):
        t = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(t, text="Calibrate")
        self.cal_tab = t
        ttk.Label(t, text=f"Board: {self.board.describe()}", wraplength=410).pack(anchor="w")
        b = ttk.Frame(t)
        b.pack(fill="x", pady=(4, 6))
        ttk.Button(b, text="Print board…", takefocus=0, command=self.print_board).pack(side="left")
        ttk.Button(b, text="New session", takefocus=0, command=self.new_session).pack(side="left", padx=6)
        ttk.Button(b, text="Load calibration…", takefocus=0, command=self.load_calibration).pack(side="left")
        self.cap_btn = ttk.Button(t, text="Capture board pose (C)", takefocus=0, command=self.capture_pose)
        self.cap_btn.pack(fill="x")
        cols = ["#"] + self.cfg.keys + ["spread"]
        self.cap_tree = ttk.Treeview(t, columns=cols, show="headings", height=8)
        for c in cols:
            self.cap_tree.heading(c, text=c)
            self.cap_tree.column(c, width=48 if c in ("#", "spread") else 70, anchor="center")
        self.cap_tree.pack(fill="x", pady=(6, 2))
        b2 = ttk.Frame(t)
        b2.pack(fill="x")
        ttk.Button(b2, text="Delete selected", takefocus=0, command=self.delete_captures).pack(side="left")
        self.cap_count = ttk.Label(b2, text="")
        self.cap_count.pack(side="left", padx=8)
        self.v_refine = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, text="Refine intrinsics too (needs 15+ poses per camera, incl. image corners)",
                        variable=self.v_refine, takefocus=0).pack(anchor="w", pady=(6, 0))
        self.solve_btn = ttk.Button(t, text="Solve calibration", takefocus=0, command=self.solve)
        self.solve_btn.pack(fill="x", pady=(4, 2))
        self.world_btn = ttk.Button(t, text="Set world frame: board lying flat on the table", takefocus=0,
                                    command=self.set_world)
        self.world_btn.pack(fill="x", pady=2)
        self.cal_label = ttk.Label(t, text="", wraplength=410, justify="left", foreground="#1b5e20")
        self.cal_label.pack(fill="x", pady=(4, 2))
        self.cal_text = tk.Text(t, height=14, wrap="word", font=("Consolas", 8), relief="flat", bg="#f6f6f6")
        self.cal_text.pack(fill="both", expand=True)
        self._show_calibration()

    def _key(self, ev, fn):
        if isinstance(ev.widget, (tk.Entry, ttk.Entry, ttk.Spinbox, tk.Text, ttk.Combobox)):
            return
        fn()

    def flash(self, msg: str):
        self.message, self.message_t = msg, time.time()
        safe_print(msg)

    def _open(self, path: Path):
        Path(path).mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))  # Windows

    def _later(self, fn):
        """Run fn on the Tk thread."""
        self.events.put(fn)

    # ======================================================= cameras/modes === #
    def _refresh_devices(self):
        if self.synthetic:
            self.devices = [{"serial": f"SIM{i + 1:06d}", "name": "Simulated D435", "usb": "3.2"}
                            for i in range(len(self.cfg.cameras))]
            for i, slot in enumerate(self.cfg.cameras):
                self.cam_boxes[slot.key]["values"] = [f"SIM{i + 1:06d}  simulated"]
                self.cam_boxes[slot.key].current(0)
                self.cam_boxes[slot.key].configure(state="disabled")
            return
        from .realsense import device_modes, list_devices
        self.devices = list_devices()
        serials = [d["serial"] for d in self.devices]
        used = {s.serial for s in self.cfg.cameras if s.serial in serials}
        free = [s for s in serials if s not in used]
        for slot in self.cfg.cameras:                       # fill empty / missing slots with free cameras
            if slot.serial not in serials and free:
                if not slot.serial:
                    slot.serial = free.pop(0)
        labels = ["—"] + [f"{d['serial']}  {d['name'].replace('Intel RealSense ', '')}  USB {d['usb']}"
                          for d in self.devices]
        for slot in self.cfg.cameras:
            box = self.cam_boxes[slot.key]
            box["values"] = labels
            if slot.serial in serials:
                box.current(serials.index(slot.serial) + 1)
            elif slot.serial:
                box.set(f"{slot.serial}  (not connected)")
            else:
                box.current(0)
        first = next((s.serial for s in self.cfg.cameras if s.serial in serials), None)
        self.modes = device_modes(first) if first else {}
        self._save_config()

    def _fill_modes(self):
        s = self.cfg.streams
        colors = sorted({(w, h) for w, h, _ in self.modes.get("color", [])}, key=lambda m: -m[0] * m[1]) or DEFAULT_COLOR
        depths = sorted({(w, h) for w, h, _ in self.modes.get("depth", [])}, key=lambda m: -m[0] * m[1]) or DEFAULT_DEPTH
        depths = [d for d in depths if d[1] >= 240]
        self.color_res["values"] = [f"{w}x{h}" for w, h in colors]
        self.depth_res["values"] = [f"{w}x{h}" for w, h in depths]
        self.color_res.set(f"{s.color_size[0]}x{s.color_size[1]}")
        self.depth_res.set(f"{s.depth_size[0]}x{s.depth_size[1]}")
        self.fps_box["values"] = [str(f) for f in self._fps_options()]
        self.fps_box.set(str(s.fps))

    def _fps_options(self) -> list[int]:
        s = self.cfg.streams
        if not self.modes:
            return [6, 15, 30, 60, 90]
        sets = []
        if s.color:
            sets.append({f for w, h, f in self.modes["color"] if (w, h) == tuple(s.color_size)})
        if s.depth or s.ir_left or s.ir_right:
            sets.append({f for w, h, f in self.modes["depth"] if (w, h) == tuple(s.depth_size)})
        common = set.intersection(*sets) if sets else {30}
        return sorted(common) or [30]

    def _on_camera_pick(self, key: str):
        box = self.cam_boxes[key]
        i = box.current()
        serial = "" if i <= 0 else self.devices[i - 1]["serial"]
        slot = self.cfg.slot(key)
        old = slot.serial
        for other in self.cfg.cameras:                      # one camera per slot: swap
            if other.key != key and serial and other.serial == serial:
                other.serial = old
        slot.serial = serial
        self._refresh_devices()
        self._restart()

    def _refresh_and_restart(self):
        self._refresh_devices()
        self._fill_modes()
        self._restart()

    def _on_streams(self, *_):
        if self.recorder is not None:
            return
        s = self.cfg.streams
        s.color, s.depth = self.v_color.get(), self.v_depth.get()
        s.ir_left, s.ir_right, s.hardware_sync = self.v_irl.get(), self.v_irr.get(), self.v_hwsync.get()
        try:
            s.color_size = tuple(int(v) for v in self.color_res.get().split("x"))
            s.depth_size = tuple(int(v) for v in self.depth_res.get().split("x"))
        except ValueError:
            pass
        opts = self._fps_options()
        try:
            fps = int(self.fps_box.get())
        except ValueError:
            fps = 30
        if fps not in opts:
            fps = max([f for f in opts if f <= fps] or opts)
            self.flash(f"{self.fps_box.get()} fps is not available with these resolutions: using {fps}")
        s.fps = fps
        self._fill_modes()
        self._save_config()
        self._restart()

    def _on_sensors(self, *_):
        se = self.cfg.sensors
        try:
            se.color_auto_exposure = self.v_cae.get()
            se.color_exposure = int(np.clip(round(float(self.v_cexp.get()) * 10), 1, 10000))
            se.color_gain = int(np.clip(int(float(self.v_cgain.get())), 0, 128))
            se.color_auto_white_balance = self.v_awb.get()
            se.depth_auto_exposure = self.v_dae.get()
            se.depth_exposure_us = int(np.clip(int(float(self.v_dexp.get())), 1, 165000))
            se.depth_gain = int(np.clip(int(float(self.v_dgain.get())), 16, 248))
            se.emitter = self.v_emit.get()
            se.laser_power = int(np.clip(int(float(self.v_laser.get())), 0, 360))
            se.depth_preset = self.preset_box.get() or "default"
        except (ValueError, tk.TclError):
            self.flash("Exposure: enter numbers (color ms, depth µs, gains, laser mW)")
            return
        self.manager.set_sensors(copy.deepcopy(se))
        self._save_config()

    def _save_config(self):
        self._save_due = time.time() + 0.5                  # debounced in _tick

    def _restart(self):
        if self.recorder is not None:
            return
        self.gen += 1
        gen = self.gen
        self.view.configure(image="", text="Starting cameras…")
        self.photo = None
        cfg = copy.deepcopy(self.cfg)

        def bg():
            with self._restart_lock:
                if gen != self.gen:
                    return
                self.manager.stop()
                if gen != self.gen:
                    return
                if not self.synthetic and not any(s.serial for s in cfg.cameras):
                    self._later(lambda: self.view.configure(text="No RealSense camera assigned / connected"))
                    return
                self.manager.start(cfg)
        threading.Thread(target=bg, daemon=True).start()

    # ========================================================== recording === #
    def toggle_record(self):
        if self._busy:
            return
        if self.recorder is not None:
            rec, self.recorder = self.recorder, None
            self.rec_btn.configure(text="Saving…", state="disabled")

            def bg():
                summary = rec.stop()
                self._later(lambda: self._recording_saved(rec, summary))
            threading.Thread(target=bg, daemon=True).start()
            return
        cams = [c for c in self.manager.list() if c.status == "streaming"]
        if not cams:
            self.flash("No camera is streaming yet.")
            return
        folder = new_recording_folder(self.cfg.resolve(self.cfg.recordings_dir), self.v_name.get())
        streams = [s for s in STREAMS if self.v_save[s].get()]
        meta = {"name": self.v_name.get(), "config": self.cfg.to_dict(), "synthetic": self.synthetic,
                "calibration_file": str(self.calibration.path) if self.calibration and self.calibration.path else None}
        try:
            self.recorder = Recorder(folder, cams, save_streams=streams, color_format=self.v_cfmt.get(), meta=meta,
                                     calibration_file=self.calibration.path if self.calibration else None,
                                     reference=self.cfg.reference, fps=self.cfg.streams.fps)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Recording", f"Could not start the recording:\n{e}", parent=self.root)
            return
        self.rec_btn.configure(text="■  Stop (Space)", bg="#37474f", activebackground="#263238")
        self._lock_streams(True)
        self.flash(f"Recording → {folder}")

    def _recording_saved(self, rec: Recorder, summary: dict):
        self._lock_streams(False)
        self.rec_btn.configure(text="●  Record (Space)", bg="#c62828", activebackground="#8e0000", state="normal")
        self.last_rec = summary
        sync = summary.get("sync") or {}
        frames = sum(summary["frame_sets"].values())
        drop = sum(summary["dropped"].values())
        extra = (f", {drop} dropped" if drop else "") + (f", {summary['errors']} errors" if summary["errors"] else "")
        msg = (f"Saved {summary['elapsed_s']:.1f} s: {frames} frames from {len(summary['frame_sets'])} cameras "
               f"({summary['bytes'] / 1e6:.0f} MB{extra}).\n"
               f"sync.csv: {sync.get('complete_sets', 0)} of {sync.get('sets', 0)} frame sets complete")
        if sync.get("spread_ms_median") is not None:
            msg += (f", time spread between cameras median {sync['spread_ms_median']:.1f} ms, "
                    f"95% {sync['spread_ms_p95']:.1f} ms")
        msg += f".\n{rec.folder}"
        self.rec_info.configure(text=msg)
        self.flash(f"Recording saved: {rec.folder}")
        if rec.errors:
            messagebox.showerror("Recording", f"{rec.errors} frames could not be written:\n{rec.last_error}")

    def _lock_streams(self, locked: bool):
        for w in self.stream_widgets:
            w.configure(state="disabled" if locked else ("readonly" if isinstance(w, ttk.Combobox) else "normal"))
        for box in self.cam_boxes.values():
            box.configure(state="disabled" if locked or self.synthetic else "readonly")
        self.refresh_btn.configure(state="disabled" if locked else "normal")

    # ======================================================== calibration === #
    def _load_calibration_from_config(self):
        path = self.cfg.resolve(self.cfg.calibration_file) if self.cfg.calibration_file else \
            find_latest(self.cfg.resolve(self.cfg.calibration_dir))
        if path and Path(path).exists():
            try:
                self.calibration = Calibration.load(path)
            except Exception as e:  # noqa: BLE001
                print(f"could not load calibration {path}: {e}")

    def _set_calibration(self, cal: Calibration | None):
        self.calibration = cal
        if cal is not None and cal.path is not None:
            try:
                self.cfg.calibration_file = str(Path(cal.path).relative_to(self.cfg.resolve(".")))
            except ValueError:
                self.cfg.calibration_file = str(cal.path)
            self._save_config()
        self._show_calibration()

    def _show_calibration(self):
        cal = self.calibration
        if cal is None:
            self.cal_label.configure(text="No calibration loaded.", foreground="#8a4b00")
            text_ = ("1. Print the board (true scale) and glue it to something flat and rigid.\n"
                     "2. Hold it still where at least two cameras see it and press C. Capture 10-20 poses: tilted, at "
                     "different heights and places, so every pair of cameras shares several.\n"
                     "3. Solve calibration.\n"
                     "4. Lay the board flat on the table where the LEGO goes and press 'Set world frame'.")
        else:
            world = "board on table (Z up)" if cal.world_is_board else f"{cal.data['reference_camera']} camera frame"
            self.cal_label.configure(text=f"Active: {cal.path}\nWorld: {world}", foreground="#1b5e20")
            text_ = cal.summary()
        self.cal_text.configure(state="normal")
        self.cal_text.delete("1.0", "end")
        self.cal_text.insert("1.0", text_)
        self.cal_text.configure(state="disabled")

    def print_board(self):
        pdf, _ = self.board.save_printable(self.cfg.resolve("data/board"))
        self.flash(f"Board written: {pdf}")
        os.startfile(str(pdf))

    def new_session(self):
        self.session = None
        self.cap_tree.delete(*self.cap_tree.get_children())
        self.cap_count.configure(text="")
        self.flash("New calibration session: the next capture starts a new folder.")

    def _ensure_session(self, cams: list[CameraWorker]) -> CaptureSession:
        models = {c.key: CameraModel.from_info(c.info) for c in cams}
        s = self.session
        if s is not None:
            same = set(models) == set(s.cameras) and all(
                models[k].serial == s.cameras[k].serial and tuple(models[k].image_size) == tuple(s.cameras[k].image_size)
                for k in models)
            if same:
                return s
            self.flash("Cameras or color resolution changed: starting a new calibration session.")
            self.new_session()
        ref = self.cfg.reference if self.cfg.reference in models else next(iter(models))
        self.session = CaptureSession.create(self.cfg.resolve(self.cfg.calibration_dir), self.cfg.board, models, ref)
        return self.session

    def _still(self, key: str, det: Detection) -> bool:
        """Board did not move in this camera over the last ~0.4 s (from the live detections)."""
        hist = self.det_hist.get(key)
        if not hist:
            return True
        now_ms = hist[-1][1]
        for old, ts in list(hist):
            if not 250 <= now_ms - ts <= 700:
                continue
            common, ia, ib = np.intersect1d(old.ids, det.ids, return_indices=True)
            if len(common) >= 4 and np.median(np.linalg.norm(old.points[ia] - det.points[ib], axis=1)) > 2.5:
                return False
        return True

    def capture_pose(self):
        if self._busy or self.recorder is not None:
            return
        cams = [c for c in self.manager.list() if c.status == "streaming" and "color" in c.info.get("intrinsics", {})]
        if not cams:
            self.flash("Calibration needs the color stream of the cameras.")
            return
        sets, spread = match_latest(cams, "color")
        self._busy = True
        self.cap_btn.configure(state="disabled")

        def bg():
            try:
                full = {}
                for k, fs in sets.items():
                    cam = next(c for c in cams if c.key == k)
                    dfs = fs if fs.depth is not None else nearest_with(cam, "depth", fs.timestamp_ms)
                    full[k] = FrameSet(k, fs.seq, fs.t_host, fs.timestamp_ms, color=fs.color,
                                       depth=None if dfs is None else dfs.depth)
                dets = {k: self.board.detect(fs.color) for k, fs in full.items()}
                seen = {k: d for k, d in dets.items() if d is not None}
                moving = [k for k, d in seen.items() if not self._still(k, d)]
                if not seen:
                    self._later(lambda: self.flash("Board not found in any camera."))
                    return
                if moving:
                    self._later(lambda: self.flash(f"Board moving in {', '.join(moving)}: hold it still and press C again."))
                    return
                session = self._ensure_session(cams)
                cap = session.add(full, dets, spread)
                self._later(lambda: self._add_capture_row(cap))
                if len(seen) < 2:
                    self._later(lambda: self.flash(f"Capture {cap.id}: only {', '.join(seen)} saw the board "
                                                   "(fine for that camera's coverage, but links need two)."))
                else:
                    self._later(lambda: self.flash(f"Capture {cap.id}: board seen by {', '.join(seen)}."))
            except Exception as e:  # noqa: BLE001
                err = str(e)
                self._later(lambda: self.flash(f"Capture failed: {err}"))
            finally:
                self._busy = False
                self._later(lambda: self.cap_btn.configure(state="normal"))
        threading.Thread(target=bg, daemon=True).start()

    def _add_capture_row(self, cap):
        vals = [cap.id] + [len(cap.detections[k]) if k in cap.detections else "—" for k in self.cfg.keys] + \
               [f"{cap.spread_ms:.0f}"]
        self.cap_tree.insert("", "end", iid=str(cap.id), values=vals)
        self.cap_tree.see(str(cap.id))
        self._update_cap_count()

    def _update_cap_count(self):
        s = self.session
        if s is None:
            self.cap_count.configure(text="")
            return
        n2 = sum(1 for c in s.captures if len(c.detections) >= 2)
        per = {k: sum(1 for c in s.captures if k in c.detections) for k in s.cameras}
        self.cap_count.configure(text=f"{len(s.captures)} poses, {n2} shared;  " +
                                 "  ".join(f"{k}: {n}" for k, n in per.items()))

    def delete_captures(self):
        if self.session is None:
            return
        for iid in self.cap_tree.selection():
            self.session.remove(int(iid))
            self.cap_tree.delete(iid)
        self._update_cap_count()

    def solve(self):
        if self._busy:
            return
        s = self.session
        if s is None or not s.captures:
            self.flash("Capture board poses first (C).")
            return
        self._busy = True
        self.solve_btn.configure(state="disabled", text="Solving…")
        refine = self.v_refine.get()

        def bg():
            try:
                cal = calibrate_session(s, refine, progress=lambda m: self._later(lambda: self.flash(m)))
                self._later(lambda: (self._set_calibration(cal), self.flash(f"Calibration saved: {cal.path}")))
            except Exception as e:  # noqa: BLE001
                err = str(e)
                self._later(lambda: messagebox.showerror("Calibration", err))
            finally:
                self._busy = False
                self._later(lambda: self.solve_btn.configure(state="normal", text="Solve calibration"))
        threading.Thread(target=bg, daemon=True).start()

    def set_world(self):
        cal = self.calibration
        if cal is None:
            self.flash("Solve or load a calibration first.")
            return
        if self._busy:
            return
        cams = [c for c in self.manager.list() if c.status == "streaming" and "color" in c.info.get("intrinsics", {})]
        sets, _ = match_latest(cams, "color")
        self._busy = True

        def bg():
            try:
                dets = {k: self.board.detect(fs.color) for k, fs in sets.items()}
                dets = {k: d for k, d in dets.items() if d is not None}
                if not dets:
                    raise RuntimeError("no camera sees the board")
                moving = [k for k, d in dets.items() if not self._still(k, d)]
                if moving:
                    raise RuntimeError(f"board moving in {', '.join(moving)}")
                data = set_world_from_board(cal.data, dets, self.board)
                folder = Path(cal.path).parent if cal.path else self.cfg.resolve(self.cfg.calibration_dir) / "world"
                backup = folder / "calibration_rig.json"
                if cal.path and Path(cal.path).exists() and not backup.exists() and not cal.world_is_board:
                    backup.write_bytes(Path(cal.path).read_bytes())
                new = Calibration(data)
                new.save(folder)
                self._later(lambda: (self._set_calibration(new), self.flash(
                    f"World frame set from the board (seen by {', '.join(data['world']['seen_by'])}, "
                    f"{data['world']['board_rms_px']:.2f} px).")))
            except Exception as e:  # noqa: BLE001
                err = str(e)
                self._later(lambda: messagebox.showerror("World frame", f"Could not set the world frame: {err}"))
            finally:
                self._busy = False
        threading.Thread(target=bg, daemon=True).start()

    def load_calibration(self):
        path = filedialog.askopenfilename(initialdir=self.cfg.resolve(self.cfg.calibration_dir),
                                          filetypes=[("Calibration", "calibration*.json"), ("JSON", "*.json")])
        if not path:
            return
        try:
            cal = Calibration.load(path)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Calibration", f"Could not load {path}:\n{e}")
            return
        self._set_calibration(cal)

    # ========================================================== 3D viewer === #
    def _on_color_format(self, *_):
        """Video selected: find a working encoder now (in the background), not when the recording starts."""
        if self.v_cfmt.get() != "video":
            return
        sizes = {(ci["width"], ci["height"]) for c in self.manager.list()
                 if (ci := c.info.get("intrinsics", {}).get("color"))}
        fps = self.cfg.streams.fps

        def warm_up():
            from .video import pick_encoder
            for w, h in sizes:
                try:
                    pick_encoder(w, h, fps)
                except Exception:  # noqa: BLE001  (reported when the recording starts)
                    pass
        threading.Thread(target=warm_up, daemon=True, name="video-warm-up").start()

    def _on_detail(self, *_):
        self.cfg.preview.cloud_decimate = CLOUD_DETAIL.get(self.detail_box.get(), 1)
        try:
            self.cfg.preview.point_size = float(np.clip(float(self.v_psize.get()), 0.2, 10.0))
        except ValueError:
            pass
        self._save_config()                                 # the 3D view reads it at its next update

    def toggle_3d(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        try:
            from .viewer3d import CloudViewer
            self.viewer = CloudViewer(lambda: {"cameras": [c for c in self.manager.list() if c.status == "streaming"],
                                               "calibration": self.calibration, "preview": self.cfg.preview})
            self.flash("3D view opened in the Rerun viewer.")
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("3D view", f"Could not start the Rerun viewer:\n{e}")

    # ============================================== background: detection === #
    def _detect_loop(self):
        last = {}
        while not self.stop_event.wait(0.12):
            if not self.flag_detect:
                self.dets.clear()
                continue
            for cam in self.manager.list():
                fs = cam.latest_with("color")
                if fs is None or last.get(cam.key) == fs.seq:
                    continue
                last[cam.key] = fs.seq
                img = fs.color
                s = min(1.0, 960 / img.shape[1])
                small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
                det = self.board.detect(small, min_corners=4)
                det = det.scaled(1 / s) if det is not None else None
                self.dets[cam.key] = (det, fs.timestamp_ms)
                h = self.det_hist.setdefault(cam.key, deque(maxlen=8))
                if det is None:
                    h.clear()
                else:
                    h.append((det, fs.timestamp_ms))

    def _calibrate_tab_active(self) -> bool:
        try:
            return self.tabs.index(self.tabs.select()) == 1
        except tk.TclError:
            return False

    # ============================================= background: top view === #
    def _top_loop(self):
        while not self.stop_event.wait(1.0 / max(0.5, self.cfg.preview.rate_hz)):
            cal, pv = self.calibration, self.cfg.preview
            if not self.flag_top or cal is None or not cal.world_is_board:
                self.top_img = None
                continue
            try:
                cams = [c for c in self.manager.list() if c.status == "streaming"
                        and "depth" in c.info.get("intrinsics", {})]
                sets, _ = match_latest(cams, "depth")
                clouds = []
                for cam in cams:
                    fs = sets.get(cam.key)
                    T = cal.T_world_from_color(cam.key)
                    if fs is None or T is None:
                        continue
                    cfs = fs if fs.color is not None else nearest_with(cam, "color", fs.timestamp_ms)
                    pts, rgb = self.builder.camera_cloud(cam.info, fs.depth, T, None if cfs is None else cfs.color,
                                                         fs.ir_left, pv.decimate, pv.depth_min_m, pv.depth_max_m,
                                                         cal.refined_intrinsics(cam.key))
                    clouds.append(crop(pts, rgb, pv.crop_min_m, pv.crop_max_m))
                poses = {k: cal.T_world_from_color(k) for k in cal.keys}
                self.top_img = top_view(clouds, pv.crop_min_m, pv.crop_max_m, 640, 480, poses)
            except Exception as e:  # noqa: BLE001
                self.top_img = None
                print("top view:", e)

    # =============================================================== loop === #
    def _tick(self):
        try:
            while True:
                try:
                    fn = self.events.get_nowait()
                except queue.Empty:
                    break
                fn()
            self.flag_detect = self.v_board.get() or self._calibrate_tab_active()
            self.flag_top = self.v_top.get()
            if self._save_due and time.time() > self._save_due:
                self._save_due = 0.0
                save_config(self.cfg)
            self._show()
            now = time.time()
            if now - getattr(self, "_last_status", 0) > 0.3:
                self._last_status = now
                self._update_status()
        except Exception as e:  # noqa: BLE001
            print("ui:", repr(e))
        finally:
            self.root.after(40, self._tick)

    def _show(self):
        vw, vh = self.viewf.winfo_width(), self.viewf.winfo_height()
        cams = self.manager.list()
        if vw < 50 or vh < 50 or not cams:
            return
        stream = VIEWS[self.v_view.get()]
        n = len(cams) + (1 if self.v_top.get() else 0)
        cols = 2 if n > 1 else 1
        rows = (n + cols - 1) // cols
        tw, th = vw // cols, vh // rows
        grid = np.zeros((rows * th, cols * tw, 3), np.uint8)
        pv = self.cfg.preview
        tiles = []
        for cam in cams:
            fs = cam.latest_with(stream)
            if fs is None:
                tile = np.zeros((th, tw, 3), np.uint8)
                msg = cam.error or (f"{cam.status}" if cam.status != "streaming" else f"no {stream} stream")
                text(tile, msg[:90], (10, th // 2), 0.5, (200, 200, 255) if cam.error else (200, 200, 200))
            else:
                img = fs.get(stream)
                if stream == "depth":
                    img = colorize_depth(img, cam.info.get("depth_scale", 0.001), pv.depth_min_m, pv.depth_max_m)
                tile, k, x0, y0 = fit(img, tw, th)
                if stream == "color":
                    d = self.dets.get(cam.key)
                    if d is not None and d[0] is not None:
                        Board.draw(tile, d[0], k, (x0, y0))
                        text(tile, f"board: {len(d[0])} corners", (10, th - 12), 0.55, (120, 255, 120))
                    elif d is not None and self._calibrate_tab_active():
                        text(tile, "board: not found", (10, th - 12), 0.55, (120, 120, 255))
            cv2.rectangle(tile, (0, 0), (tw, 24), (0, 0, 0), -1)
            usb = cam.info.get("usb", "")
            hdr = f"{cam.key}  {cam.label if cam.label != cam.key else ''}  ...{cam.serial[-6:]}  {cam.fps:4.1f} fps" + \
                  (f"  USB {usb}" if usb else "")
            text(tile, hdr, (8, 17), 0.5)
            tiles.append(tile)
        if self.v_top.get():
            tile = np.zeros((th, tw, 3), np.uint8)
            if self.top_img is not None:
                tile, *_ = fit(self.top_img, tw, th)
                text(tile, "point cloud from above (world frame, 32 mm grid)", (8, 17), 0.5)
            else:
                msg = ("Top view: calibrate and set the world frame (Calibrate tab)"
                       if self.calibration is None or not self.calibration.world_is_board else "Top view: no depth yet")
                text(tile, msg, (10, th // 2), 0.5, (200, 200, 200))
            tiles.append(tile)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            grid[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
        if self.recorder is not None:
            el = int(self.recorder.elapsed)
            if int(time.time() * 2) % 2 == 0:
                cv2.circle(grid, (grid.shape[1] - 120, 40), 9, (40, 40, 220), -1)
            text(grid, f"REC {el // 60:02d}:{el % 60:02d}", (grid.shape[1] - 104, 47), 0.7, (80, 80, 255), 2)
        rgb = cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.photo = tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes(), format="PPM")
        self.view.configure(image=self.photo, text="")

    def _update_status(self):
        cams = self.manager.list()
        parts, warns = [], []
        if cams:
            _, spread = match_latest(cams)
            if len(cams) > 1 and np.isfinite(spread):
                parts.append(f"camera time spread {spread:.0f} ms")
        for c in cams:
            if c.error:
                warns.append(f"{c.key} ({c.serial}): {c.error}")
            for note in c.info.get("notes", []):
                if "USB" in note or "metadata" in note:
                    warns.append(f"{c.key}: {note}")
        if self.calibration is not None:
            serials = {c.key: c.serial for c in cams}
            warns += [f"calibration: {m}" for m in self.calibration.mismatches(serials)] if not self.synthetic else []
        if self.recorder is not None:
            st = self.recorder.stats()
            parts.append(f"● REC {st['elapsed_s']:.0f} s, {sum(st['frame_sets'].values())} frames, "
                         f"{st['bytes'] / 1e6:.0f} MB" + (f", {sum(st['dropped'].values())} dropped"
                                                         if sum(st['dropped'].values()) else ""))
            self.rec_tree.delete(*self.rec_tree.get_children())
            for c in cams:
                self.rec_tree.insert("", "end", values=(c.key, f"{c.fps:.1f}", st["frame_sets"].get(c.key, 0),
                                                        st["written"].get(c.key, 0), st["dropped"].get(c.key, 0)))
        else:                                              # idle: live fps, counts of the last recording
            last = self.last_rec or {}
            self.rec_tree.delete(*self.rec_tree.get_children())
            for c in cams:
                self.rec_tree.insert("", "end", values=(c.key, f"{c.fps:.1f}",
                                                        *(last.get(n, {}).get(c.key, "") for n in
                                                          ("frame_sets", "written", "dropped"))))
        if self.viewer is not None:
            how = f" ({self.viewer.builder.name})" if self.viewer.builder is not None else ""
            parts.append(f"3D view{how}: {self.viewer.points / 1e6:.2f}M points, {self.viewer.rate_hz:.0f} updates/s" +
                         (f" ({self.viewer.error})" if self.viewer.error else ""))
        self._update_ros(parts)
        if self.message and time.time() - self.message_t < 10:
            parts.append(self.message)
        self.status.configure(text="   |   ".join(parts))
        # de-duplicate the metadata note
        seen, uniq = set(), []
        for w in warns:
            key = w.split(":", 1)[-1] if "metadata" in w else w
            if key not in seen:
                seen.add(key)
                uniq.append(w if "metadata" not in w else "all cameras:" + key)
        if uniq:
            self.warn.configure(text="⚠ " + "\n⚠ ".join(uniq[:4]))
            if not self.warn.winfo_ismapped():
                self.warn.pack(side="bottom", fill="x", before=self.status)
        elif self.warn.winfo_ismapped():
            self.warn.pack_forget()

    # ============================================================== close === #
    def _on_close(self):
        self.status.configure(text="Closing…")
        self.root.update_idletasks()
        if self.recorder is not None:
            rec, self.recorder = self.recorder, None
            rec.stop()
        if self.viewer is not None:
            self.viewer.close()
        if self.ros is not None:
            pub, self.ros = self.ros, None
            pub.close()
        self.stop_event.set()
        self.gen += 1
        save_config(self.cfg)
        self.manager.stop()
        self.root.destroy()


ICON = Path(__file__).with_name("icon.ico")


def _log_to_file(path: Path):
    """Started without a console (pythonw, the desktop shortcut): send output and errors to a log file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 5_000_000:
            path.replace(path.with_suffix(".log.1"))
        f = open(path, "a", encoding="utf-8", errors="backslashreplace", buffering=1)
        f.write(f"\n===== legocam started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        sys.stdout = sys.stderr = f
    except OSError:
        pass


def run(cfg: Config, synthetic: bool = False):
    if sys.stdout is None or sys.stderr is None:
        _log_to_file(cfg.resolve("data/legocam.log"))
    for stream in (sys.stdout, sys.stderr):          # never crash on a character the console can't show
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:  # noqa: BLE001
            pass
    try:  # quiet OpenCV warnings, crisp UI on high-DPI displays
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("legocam.app")
    except Exception:  # noqa: BLE001
        pass
    root = tk.Tk()
    try:
        root.iconbitmap(default=str(ICON))
    except tk.TclError:
        pass
    try:
        App(root, cfg, synthetic)
    except Exception as e:  # noqa: BLE001 -- without a console, an error box is the only way to see it
        import traceback
        traceback.print_exc()
        where = getattr(sys.stderr, "name", "")
        where = where if str(where).endswith(".log") else "the console window"
        messagebox.showerror("LEGO cameras", f"The app could not start:\n\n{e}\n\nDetails: {where}")
        root.destroy()
        raise
    root.mainloop()
