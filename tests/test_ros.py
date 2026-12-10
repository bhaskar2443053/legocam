"""ROS 2 publishing on simulated cameras: the Windows side against the bridge's dry run (no ROS needed), and, where
WSL has ROS 2, a real round trip (publisher -> ROS 2 -> a subscriber in WSL)."""
import json
import shutil
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from legocam.calibration import Calibration
from legocam.config import Config, PreviewConfig, RosConfig, StreamConfig
from legocam.ros import RosPublisher, dry_run_command, frame_id, wsl_command, wsl_path
from legocam.synthetic import Scene, SyntheticCamera, default_rig_poses

STREAMS = StreamConfig(color_size=(848, 480), depth_size=(640, 360), ir_left=True, ir_right=True, fps=15)
KEYS = ["cam1", "cam2", "cam3"]


@pytest.fixture
def rig():
    cfg = Config()
    scene = Scene(cfg.board)
    gt = default_rig_poses()
    cams = [SyntheticCamera(k, f"SIM{i}", "", scene, T, STREAMS, seed=i, phase_s=0.02 * i)
            for i, (k, T) in enumerate(zip(KEYS, gt))]
    for c in cams:
        c.frameset()
        c.start()
    calib = Calibration({"cameras": {k: {"T_world_from_color": T.tolist()} for k, T in zip(KEYS, gt)},
                         "world": {"frame": "board", "description": "test"}})
    t = time.time()
    while time.time() - t < 10 and not all(c.status == "streaming" for c in cams):
        time.sleep(0.05)
    yield {"cams": cams, "calib": calib, "gt": gt}
    for c in cams:
        c.stop()


def wait_for(cond, timeout=15.0):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_publisher_dry_run(rig):
    ros = RosConfig(enabled=True, namespace="/legocam_test", streams=("color", "depth", "ir_left", "ir_right", "points"))
    state = {"cameras": rig["cams"], "calibration": rig["calib"], "preview": PreviewConfig(), "ros": ros}
    pub = RosPublisher(lambda: state, KEYS, command=lambda r, name: dry_run_command(name))
    try:
        bridges = lambda: [c.bridge for c in pub.channels]                                     # noqa: E731
        assert wait_for(lambda: all(b is not None and b.stats.get("last") and len(b.stats["last"]) >= (1 if
                                    b.name.endswith("points") else 4) for b in bridges())), pub.status()
        cam1 = pub.channels[0].bridge.stats
        setup, last = cam1["setup"], cam1["last"]
        s = setup["streams"]
        assert s["color"]["topic"] == "/legocam_test/cam1/color/image_raw" and s["color"]["type"] == "image"
        assert s["depth"]["topic"] == "/legocam_test/cam1/depth/image_rect_raw"
        assert s["ir_right"]["info_topic"] == "/legocam_test/cam1/infra2/camera_info"
        ci = rig["cams"][0].info["intrinsics"]["color"]
        assert s["color"]["info"]["k"] == pytest.approx([ci["fx"], 0, ci["ppx"], 0, ci["fy"], ci["ppy"], 0, 0, 1])
        assert s["ir_right"]["info"]["p"][3] < 0                                 # -fx * baseline
        tf = {(t["parent"], t["child"]): t for t in setup["tf_static"]}
        color = frame_id("/legocam_test", "cam1", "color")
        assert color == "legocam_test_cam1_color_optical_frame"
        assert ("legocam_world", color) in tf and (color, frame_id("/legocam_test", "cam1", "depth")) in tf
        assert np.allclose(tf[("legocam_world", color)]["t"], rig["gt"][0][:3, 3])
        truth = rig["cams"][0].frameset()
        assert last["color"]["enc"] == "bgr8" and (last["color"]["w"], last["color"]["h"]) == (848, 480)
        assert last["depth"]["enc"] == "16UC1" and last["depth"]["crc"] == zlib.crc32(truth.depth.tobytes())
        assert last["ir_left"]["enc"] == "mono8" and last["ir_left"]["n"] == 640 * 360
        assert last["color"]["t"] == pytest.approx(time.time_ns(), abs=5e9)       # ns since 1970
        pts = pub.channels[-1].bridge.stats["last"]["points"]
        assert pts["points"] > 1000 and pts["n"] == 16 * pts["points"]

        ros.color_jpeg, ros.rate_hz = True, 5.0                                  # applied live
        b1 = pub.channels[0].bridge
        assert wait_for(lambda: b1.stats["setup"]["streams"]["color"]["type"] == "compressed"
                        and "format" in b1.stats["last"]["color"])
        assert b1.stats["setup"]["streams"]["color"]["topic"].endswith("/color/image_raw/compressed")
        time.sleep(2.5)
        assert 3 <= b1.stats["streams"]["depth"]["hz"] <= 6, b1.stats["streams"]
        st = pub.status()
        assert not st["problems"], st
    finally:
        pub.close()
    assert all(c.bridge.proc.poll() is not None for c in pub.channels)


def _wsl_ros(distro="Ubuntu-24.04", setup="/opt/ros/jazzy/setup.bash") -> bool:
    if not shutil.which("wsl.exe"):
        return False
    try:
        r = subprocess.run(["wsl.exe", "-d", distro, "-e", "test", "-f", setup], timeout=60, capture_output=True)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


@pytest.mark.skipif(not _wsl_ros(), reason="needs WSL with ROS 2 Jazzy")
def test_publisher_through_ros2(rig):
    ros = RosConfig(enabled=True, domain_id=87, namespace="/legocam_test",
                    streams=("color", "depth", "ir_left", "ir_right", "points"))
    state = {"cameras": rig["cams"], "calibration": rig["calib"], "preview": PreviewConfig(), "ros": ros}
    pub = RosPublisher(lambda: state, KEYS)
    try:
        assert wait_for(lambda: all(c.bridge is not None and c.bridge.hello for c in pub.channels), 60), pub.status()
        assert pub.channels[0].bridge.hello["distro"] == "jazzy" and pub.channels[0].bridge.hello["domain"] == "87"
        check = Path(__file__).with_name("ros_check.py")
        inner = (f"source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=87 && "
                 f"exec python3 -u {wsl_path(check)} /legocam_test 8")
        r = subprocess.run(["wsl.exe", "-d", ros.distro, "-e", "bash", "-lc", inner], capture_output=True,
                           timeout=90)
        line = [x for x in r.stdout.decode("utf-8", "replace").splitlines() if x.startswith("{")]
        assert line, r.stderr.decode("utf-8", "replace")[-2000:]
        got = json.loads(line[-1])["topics"]
        status = pub.status()
    finally:
        pub.close()
    base = "/legocam_test/cam1"
    truth = rig["cams"][0].frameset()
    color, depth = got[f"{base}/color/image_raw"], got[f"{base}/depth/image_rect_raw"]
    assert color["n"] >= 10 and color["enc"] == "bgr8" and (color["w"], color["h"]) == (848, 480)
    assert color["frame"] == "legocam_test_cam1_color_optical_frame"
    assert color["crc"] == zlib.crc32(truth.color.tobytes())                       # every byte arrived
    assert depth["n"] >= 10 and depth["enc"] == "16UC1" and depth["crc"] == zlib.crc32(truth.depth.tobytes())
    assert abs(depth["lag_ms"]) < 2000                                              # stamps in the host clock
    for s in ("infra1", "infra2"):
        assert got[f"{base}/{s}/image_rect_raw"]["enc"] == "mono8"
    info = got[f"{base}/color/camera_info"]
    ci = rig["cams"][0].info["intrinsics"]["color"]
    assert info["k"] == pytest.approx([ci["fx"], 0, ci["ppx"], 0, ci["fy"], ci["ppy"], 0, 0, 1])
    assert info["n"] >= 10 and info["stamp"] > 0
    pts = got["/legocam_test/points"]
    assert pts["points"] > 1000 and pts["fields"] == ["x", "y", "z", "rgb"] and pts["frame"] == "legocam_world"
    tf = got["/tf_static"]["transforms"]
    for cam, T in zip(KEYS, rig["gt"]):
        xyzq = tf[f"legocam_world->legocam_test_{cam}_color_optical_frame"]
        assert np.allclose(xyzq[:3], T[:3, 3], atol=1e-6)
        assert f"legocam_test_{cam}_color_optical_frame->legocam_test_{cam}_depth_optical_frame" in tf
    for cam in KEYS:
        assert got[f"/legocam_test/{cam}/depth/image_rect_raw"]["n"] >= 10
    rows = {t["topic"]: t for t in status["topics"]}
    assert rows[f"{base}/color/image_raw"]["subs"] >= 1 and not status["problems"], status


def test_wsl_command_quotes_paths():
    ros = RosConfig(domain_id=42, env={"RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"})
    cmd = wsl_command(ros, "legocam_cam1")
    assert cmd[:5] == ["wsl.exe", "-d", "Ubuntu-24.04", "-e", "bash"]
    assert "export ROS_DOMAIN_ID=42" in cmd[-1] and "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" in cmd[-1]
    assert "exec python3 -u /mnt/c/" in cmd[-1] and cmd[-1].endswith("ros_bridge.py --name legocam_cam1")
    assert wsl_path("C:/Users/x/a b.py") == "/mnt/c/Users/x/a b.py"
    import legocam.ros as lr
    old, lr.BRIDGE_SCRIPT = lr.BRIDGE_SCRIPT, Path("C:/Program Files/x/ros_bridge.py")
    try:
        assert "'/mnt/c/Program Files/x/ros_bridge.py'" in wsl_command(ros, "n")[-1]      # quoted for bash
    finally:
        lr.BRIDGE_SCRIPT = old
