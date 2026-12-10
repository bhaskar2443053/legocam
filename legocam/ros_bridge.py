#!/usr/bin/env python3
"""ROS 2 publisher for legocam. Runs INSIDE WSL with ROS 2's own Python (rclpy): ROS 2 is installed there, not on
Windows. The app (legocam/ros.py) starts one of these per camera, and one for the fused point cloud, through wsl.exe
and writes to its stdin (a wsl.exe pipe moves ~1 GB/s on this PC; a TCP socket into WSL only ~0.2 GB/s):

    <uint32 little-endian header length> <header: UTF-8 JSON> <payload: header["n"] bytes>

    {"k": "setup", "streams": {name: stream}, "tf_static": [transform], "reliable": true, "depth": 2}
        stream    = {"topic", "type": "image" | "compressed" | "points", "frame": frame_id,
                     "info_topic": optional, "info": optional CameraInfo fields (width height distortion_model d k r p)}
        transform = {"parent", "child", "t": [x, y, z], "q": [x, y, z, w]}
        Sent again whenever something changes (resolution, calibration, settings): publishers are re-made as needed.
    {"k": "data", "s": stream name, "t": stamp (ns since 1970), "n": payload bytes, ...}
        image:      "w", "h", "enc" (bgr8, mono8, 16UC1), "step"; payload = the pixels, row after row
        compressed: "format" (e.g. "bgr8; jpeg compressed bgr8"); payload = the JPEG file
        points:     "points" N; payload = N x (x, y, z, rgb) float32 (rgb = the 0x00RRGGBB uint32's bits)
        The stream's CameraInfo (if any) is published with every image, with the same stamp.

Back on stdout, one JSON object per line:
    {"k": "hello", "pid", "distro", "domain", "rmw"}
    {"k": "stats", "streams": {name: {"topic", "hz", "mbps", "subs", "count"}}}     every second
    {"k": "err", "message"}

The bridge exits when its stdin closes (the app stopped publishing or quit). Images are read straight into each
topic's message buffer and published from there (rclpy copies them during publish), so a 1080p color stream costs
no Python-level copies. --dry-run: no ROS; read and check the stream, report what arrived (for tests on Windows).

WSL with networkingMode=mirrored (as on this PC): UDP sent to 127.0.0.1 from one of the PC's own addresses is routed
out to Windows (so WSL can reach Windows programs on localhost) and lost. Fast DDS, ROS 2's default middleware, sends
to nodes on the same machine exactly that way (it rewrites their address to 127.0.0.1), so with default settings ROS 2
nodes inside WSL do not find each other. The bridge therefore gives its own nodes a Fast DDS profile whose UDP
whitelist holds the LAN address(es) but not loopback: Fast DDS then uses the real address, other nodes on default
settings (rviz2, ...) find it, other PCs still can, and images between local nodes still go through shared memory.
Only when needed (Fast DDS, no profile of the user's own, the loopback detour present); "profile" in hello says.
"""
import argparse
import array
import json
import os
import subprocess
import struct
import sys
import threading
import time
import zlib

_out = sys.stdout
_out_lock = threading.Lock()


def emit(obj):
    line = json.dumps(obj, separators=(",", ":"))
    with _out_lock:
        _out.write(line + "\n")
        _out.flush()


FASTDDS_PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<!-- written by legocam/ros_bridge.py: Fast DDS in WSL mirrored networking, see that file -->
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>udp_lan</transport_id>
      <type>UDPv4</type>
      <interfaceWhiteList>{addresses}</interfaceWhiteList>
    </transport_descriptor>
    <transport_descriptor>
      <transport_id>shm</transport_id>
      <type>SHM</type>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="legocam_wsl" is_default_profile="true">
    <rtps>
      <userTransports><transport_id>udp_lan</transport_id><transport_id>shm</transport_id></userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
"""


def _run(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def wsl_fastdds_fix() -> str | None:
    """Write and select the Fast DDS profile described at the top, if this machine needs it. Returns a description
    for hello (None: not needed or not applicable)."""
    if os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE") or os.environ.get("FASTDDS_DEFAULT_PROFILES_FILE"):
        return None                                         # the user's own profile
    if os.environ.get("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp") not in ("rmw_fastrtps_cpp", "rmw_fastrtps_dynamic_cpp"):
        return None
    if os.environ.get("FASTDDS_BUILTIN_TRANSPORTS"):
        return None
    addresses = []
    for line in _run("ip", "-4", "-o", "addr", "show", "scope", "global").splitlines():
        parts = line.split()
        if len(parts) > 3 and parts[1] != "lo" and parts[2] == "inet":
            addresses.append(parts[3].split("/")[0])
    detour = [a for a in addresses if " dev lo " not in f" {_run('ip', 'route', 'get', '127.0.0.1', 'from', a)} "]
    if not addresses or not detour:
        return None
    path = f"/tmp/legocam_fastdds_{os.getuid()}_{os.getpid()}.xml"
    with open(path, "w") as f:
        f.write(FASTDDS_PROFILE.format(addresses="".join(f"<address>{a}</address>" for a in addresses)))
    os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = path
    os.environ["FASTDDS_DEFAULT_PROFILES_FILE"] = path
    return "UDP on " + ", ".join(addresses) + " + shared memory (WSL mirrored-networking fix)"


def read_into(f, mv) -> None:
    got, n = 0, len(mv)
    while got < n:
        k = f.readinto(mv[got:])
        if not k:
            raise EOFError
        got += k


def read_header(f) -> dict | None:
    head = bytearray(4)
    try:
        read_into(f, memoryview(head))
    except EOFError:
        return None
    (n,) = struct.unpack("<I", head)
    if n > 1 << 24:
        raise ValueError(f"header of {n} bytes: not a legocam stream")
    body = bytearray(n)
    read_into(f, memoryview(body))
    return json.loads(body.decode("utf-8"))


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.count: dict[str, int] = {}
        self.bytes: dict[str, int] = {}
        self.lag: dict[str, float] = {}                     # sum of (publish time - stamp) in ms
        self._last = (time.monotonic(), {}, {}, {})

    def add(self, stream: str, nbytes: int, lag_ms: float):
        with self.lock:
            self.count[stream] = self.count.get(stream, 0) + 1
            self.bytes[stream] = self.bytes.get(stream, 0) + nbytes
            self.lag[stream] = self.lag.get(stream, 0.0) + lag_ms

    def rates(self) -> dict:
        now = time.monotonic()
        with self.lock:
            t0, c0, b0, l0 = self._last
            dt = max(1e-3, now - t0)
            out = {}
            for s, n in self.count.items():
                k = n - c0.get(s, 0)
                out[s] = {"count": n, "hz": round(k / dt, 2), "mbps": round((self.bytes[s] - b0.get(s, 0)) / dt / 1e6, 2),
                          "lag_ms": round((self.lag[s] - l0.get(s, 0.0)) / k, 1) if k else None}
            self._last = (now, dict(self.count), dict(self.bytes), dict(self.lag))
        return out


# --------------------------------------------------------------------------- #
class DryRun:
    """No ROS: accept the stream, remember what arrived (CRC of the last payload per stream)."""

    def __init__(self, name):
        self.setup_msg = None
        self.last = {}
        self.scratch = bytearray()

    def hello(self):
        return {"distro": None, "domain": os.environ.get("ROS_DOMAIN_ID"), "rmw": "dry-run"}

    def setup(self, h):
        self.setup_msg = h

    def buffer(self, h):
        if len(self.scratch) < h["n"]:
            self.scratch = bytearray(h["n"])
        return memoryview(self.scratch)[:h["n"]]

    def publish(self, h, mv):
        self.last[h["s"]] = {**h, "crc": zlib.crc32(mv)}

    def extra(self, streams):
        return {"setup": self.setup_msg, "last": self.last}

    def close(self):
        pass


class Ros:
    """Publishers for the streams of one setup message, with reusable messages and buffers."""

    def __init__(self, name):
        self.profile = wsl_fastdds_fix()                    # before the first ROS 2 node of this process
        import rclpy
        from rclpy.node import Node
        rclpy.init()
        self.rclpy = rclpy
        self.node = Node(name)
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from tf2_msgs.msg import TFMessage
        self.tf_pub = self.node.create_publisher(
            TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                                reliability=ReliabilityPolicy.RELIABLE))
        self.streams: dict[str, dict] = {}
        self.qos_key = None

    def hello(self):
        from rclpy.utilities import get_rmw_implementation_identifier
        return {"distro": os.environ.get("ROS_DISTRO"), "domain": os.environ.get("ROS_DOMAIN_ID", "0"),
                "rmw": get_rmw_implementation_identifier(), "profile": self.profile}

    def _qos(self, h):
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        return QoSProfile(depth=int(h.get("depth", 2)), history=HistoryPolicy.KEEP_LAST,
                          reliability=ReliabilityPolicy.RELIABLE if h.get("reliable", True)
                          else ReliabilityPolicy.BEST_EFFORT)

    def setup(self, h):
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import TransformStamped
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
        from tf2_msgs.msg import TFMessage
        types = {"image": Image, "compressed": CompressedImage, "points": PointCloud2}
        qos_key = (bool(h.get("reliable", True)), int(h.get("depth", 2)))
        qos = self._qos(h)
        wanted = h.get("streams", {})
        for name in list(self.streams):                      # gone, or now on another topic / type / QoS
            old, new = self.streams[name], wanted.get(name)
            if new is None or (old["topic"], old["type"], old.get("info_topic")) != \
                    (new["topic"], new["type"], new.get("info_topic")) or qos_key != self.qos_key:
                self.node.destroy_publisher(old["pub"])
                if old.get("info_pub") is not None:
                    self.node.destroy_publisher(old["info_pub"])
                del self.streams[name]
        self.qos_key = qos_key
        for name, s in wanted.items():
            st = self.streams.get(name)
            if st is None:
                st = dict(s)
                st["pub"] = self.node.create_publisher(types[s["type"]], s["topic"], qos)
                st["info_pub"] = self.node.create_publisher(CameraInfo, s["info_topic"], qos) \
                    if s.get("info_topic") else None
                st["msg"] = types[s["type"]]()
                if s["type"] == "points":
                    m = st["msg"]
                    m.fields = [PointField(name=c, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                                for i, c in enumerate(("x", "y", "z", "rgb"))]
                    m.height, m.point_step, m.is_bigendian, m.is_dense = 1, 16, False, True
                self.streams[name] = st
            st["frame"] = s["frame"]
            st["msg"].header.frame_id = s["frame"]
            st["info_msg"] = None
            if s.get("info") and st["info_pub"] is not None:
                i = s["info"]
                ci = CameraInfo()
                ci.header.frame_id = s["frame"]
                ci.width, ci.height = int(i["width"]), int(i["height"])
                ci.distortion_model = i.get("distortion_model", "plumb_bob")
                ci.d = [float(v) for v in i["d"]]
                ci.k = [float(v) for v in i["k"]]
                ci.r = [float(v) for v in i["r"]]
                ci.p = [float(v) for v in i["p"]]
                st["info_msg"] = ci
        tfs = []
        now = time.time_ns()
        for tr in h.get("tf_static", []):
            ts = TransformStamped()
            ts.header.stamp = Time(sec=now // 1_000_000_000, nanosec=now % 1_000_000_000)
            ts.header.frame_id, ts.child_frame_id = tr["parent"], tr["child"]
            ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = \
                (float(v) for v in tr["t"])
            (ts.transform.rotation.x, ts.transform.rotation.y, ts.transform.rotation.z,
             ts.transform.rotation.w) = (float(v) for v in tr["q"])
            tfs.append(ts)
        if tfs:
            self.tf_pub.publish(TFMessage(transforms=tfs))

    def buffer(self, h):
        """The message's own data array, resized to the payload: the payload is read straight into it."""
        m = self.streams[h["s"]]["msg"]
        n = h["n"]
        if len(m.data) != n:
            m.data = array.array("B", bytes(n))            # the setter may copy (Jazzy does): use what it keeps
        return memoryview(m.data)

    def publish(self, h, mv):
        st = self.streams[h["s"]]
        m = st["msg"]
        t = int(h["t"])
        m.header.stamp.sec, m.header.stamp.nanosec = t // 1_000_000_000, t % 1_000_000_000
        kind = st["type"]
        if kind == "image":
            m.width, m.height, m.encoding, m.step, m.is_bigendian = int(h["w"]), int(h["h"]), h["enc"], \
                int(h["step"]), 0
        elif kind == "compressed":
            m.format = h["format"]
        else:
            m.width = int(h["points"])
            m.row_step = 16 * m.width
        st["pub"].publish(m)
        ci = st.get("info_msg")
        if ci is not None:
            ci.header.stamp.sec, ci.header.stamp.nanosec = m.header.stamp.sec, m.header.stamp.nanosec
            st["info_pub"].publish(ci)

    def extra(self, streams):
        for name, st in self.streams.items():                # every set-up topic, also those without data yet
            out = streams.setdefault(name, {"count": 0, "hz": 0.0, "mbps": 0.0})
            out.update(topic=st["topic"], type=st["type"], info_topic=st.get("info_topic"),
                       subs=st["pub"].get_subscription_count())
        return {}

    def close(self):
        try:
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass
        path = os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE", "")
        if path.startswith("/tmp/legocam_fastdds_"):
            try:
                os.remove(path)
            except OSError:
                pass


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="legocam", help="ROS node name")
    ap.add_argument("--dry-run", action="store_true", help="no ROS: check the stream only")
    args = ap.parse_args()
    inp = sys.stdin.buffer.raw if hasattr(sys.stdin.buffer, "raw") else sys.stdin.buffer
    try:
        sink = DryRun(args.name) if args.dry_run else Ros(args.name)
    except Exception as e:  # noqa: BLE001
        emit({"k": "err", "message": f"could not start ROS 2: {e!r}"})
        return 1
    stats = Stats()
    emit({"k": "hello", "pid": os.getpid(), "name": args.name, **sink.hello()})
    stop = threading.Event()
    lock = threading.Lock()                                 # setup vs. stats (publisher list)

    def report():
        while not stop.wait(1.0):
            streams = stats.rates()
            with lock:
                extra = sink.extra(streams)
            emit({"k": "stats", "streams": streams, "now_ns": time.time_ns(), **extra})
    threading.Thread(target=report, daemon=True).start()
    errors = 0
    try:
        while True:
            h = read_header(inp)
            if h is None:
                break
            n = int(h.get("n", 0))
            if h.get("k") == "setup":
                if n:
                    read_into(inp, memoryview(bytearray(n)))
                with lock:
                    sink.setup(h)
                continue
            try:
                mv = sink.buffer(h)
            except KeyError:                                 # a stream that was never set up: skip its payload
                mv = memoryview(bytearray(n))
            read_into(inp, mv)
            try:
                sink.publish(h, mv)
                stats.add(h["s"], n, (time.time_ns() - int(h.get("t", 0))) / 1e6)
            except Exception as e:  # noqa: BLE001
                errors += 1
                if errors <= 5 or errors % 100 == 0:
                    emit({"k": "err", "message": f"{h.get('s')}: {e!r} ({errors} errors)"})
    except EOFError:
        pass
    except Exception as e:  # noqa: BLE001
        emit({"k": "err", "message": f"stream broken: {e!r}"})
    finally:
        stop.set()
        streams = stats.rates()
        with lock:
            extra = sink.extra(streams)
        emit({"k": "bye", "streams": streams, **extra})
        sink.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
