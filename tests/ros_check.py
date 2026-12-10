#!/usr/bin/env python3
"""Runs INSIDE WSL (ROS 2's Python) for tests/test_ros.py: subscribes to legocam's topics and prints, as one JSON
line, what arrived on each (count, seconds to the first message, sizes, encodings, frame ids, CRC of the last image,
stamps, TF). Stops when every topic given in --expect (comma-separated) has 10 messages, or after the time limit.

    python3 ros_check.py /legocam_test 30 --expect cam1/color/image_raw,cam2/depth/image_rect_raw,points
"""
import json
import sys
import time
import zlib

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
from tf2_msgs.msg import TFMessage

ns, seconds = sys.argv[1].rstrip("/"), float(sys.argv[2])
expect = [f"{ns}/{t}" for t in sys.argv[sys.argv.index("--expect") + 1].split(",")] if "--expect" in sys.argv else []
t_start = time.time()
rclpy.init()
node = Node("legocam_check")
got = {}


def stamp_ns(m):
    return m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec


def on(topic):
    def cb(m):
        d = got.setdefault(topic, {"n": 0, "first_s": round(time.time() - t_start, 2)})
        d["n"] += 1
        d["frame"] = getattr(getattr(m, "header", None), "frame_id", None)
        if isinstance(m, Image):
            d.update(w=m.width, h=m.height, enc=m.encoding, step=m.step, crc=zlib.crc32(bytes(m.data)),
                     lag_ms=(time.time_ns() - stamp_ns(m)) / 1e6, stamp=stamp_ns(m))
        elif isinstance(m, CompressedImage):
            d.update(format=m.format, bytes=len(m.data), jpeg=bytes(m.data[:3]).hex(), stamp=stamp_ns(m))
        elif isinstance(m, CameraInfo):
            d.update(w=m.width, h=m.height, k=list(m.k), p=list(m.p), d=list(m.d), model=m.distortion_model,
                     stamp=stamp_ns(m))
        elif isinstance(m, PointCloud2):
            d.update(points=m.width * m.height, fields=[f.name for f in m.fields], point_step=m.point_step,
                     bytes=len(m.data), stamp=stamp_ns(m))
        elif isinstance(m, TFMessage):
            d.setdefault("transforms", {})
            for t in m.transforms:
                r, q = t.transform.translation, t.transform.rotation
                d["transforms"][f"{t.header.frame_id}->{t.child_frame_id}"] = [r.x, r.y, r.z, q.x, q.y, q.z, q.w]
    return cb


reliable = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
best_effort = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)     # must match a reliable publisher too
for cam in ("cam1", "cam2", "cam3"):
    base = f"{ns}/{cam}"
    node.create_subscription(Image, f"{base}/color/image_raw", on(f"{base}/color/image_raw"), reliable)
    node.create_subscription(CompressedImage, f"{base}/color/image_raw/compressed",
                             on(f"{base}/color/image_raw/compressed"), reliable)
    node.create_subscription(Image, f"{base}/depth/image_rect_raw", on(f"{base}/depth/image_rect_raw"), best_effort)
    for s in ("infra1", "infra2"):
        node.create_subscription(Image, f"{base}/{s}/image_rect_raw", on(f"{base}/{s}/image_rect_raw"), reliable)
    for s in ("color", "depth", "infra1", "infra2"):
        node.create_subscription(CameraInfo, f"{base}/{s}/camera_info", on(f"{base}/{s}/camera_info"), reliable)
node.create_subscription(PointCloud2, f"{ns}/points", on(f"{ns}/points"), reliable)
node.create_subscription(TFMessage, "/tf_static", on("/tf_static"),
                         QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                    reliability=ReliabilityPolicy.RELIABLE))
end = time.time() + seconds
while time.time() < end:
    rclpy.spin_once(node, timeout_sec=0.05)
    if expect and all(got.get(t, {}).get("n", 0) >= 10 for t in expect) and "/tf_static" in got:
        break
print(json.dumps({"now_ns": time.time_ns(), "topics": got}), flush=True)
node.destroy_node()
rclpy.shutdown()
