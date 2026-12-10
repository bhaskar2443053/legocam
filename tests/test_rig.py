"""End-to-end tests on the simulated rig: calibration against the known camera poses, point-cloud fusion, recording."""
import time

import numpy as np
import pytest

from legocam.calibration import (Calibration, CameraModel, CaptureSession, calibrate_session, depth_check,
                                 set_world_from_board)
from legocam.config import Config, StreamConfig
from legocam.files import imread, read_json
from legocam.geometry import inv_T, rotation_angle_deg
from legocam.pointcloud import CloudBuilder, crop, write_ply
from legocam.recorder import Recorder
from legocam.synthetic import (Scene, SyntheticCamera, board_flat_pose, calibration_poses, default_rig_poses)

STREAMS = StreamConfig(color_size=(848, 480), depth_size=(640, 360), ir_left=True, fps=15)


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    cfg = Config()
    cfg.board.thickness_m = 0.001                 # the simulated board lies 1 mm above the table
    scene = Scene(cfg.board)
    gt = default_rig_poses()
    cams = [SyntheticCamera(f"cam{i + 1}", f"SIM{i}", "", scene, T, STREAMS, seed=i) for i, T in enumerate(gt)]
    models = {c.key: CameraModel.from_info(c.info) for c in cams}
    session = CaptureSession.create(tmp_path_factory.mktemp("cal"), cfg.board, models, "cam1")
    for P in calibration_poses(scene.board, gt, 12, seed=3):
        scene.set_board(P)
        fss = {c.key: c.frameset() for c in cams}
        session.add(fss, {k: scene.board.detect(fs.color) for k, fs in fss.items()})
    cal = calibrate_session(session, progress=lambda m: None)
    scene.set_board(board_flat_pose(scene.board))
    fss = {c.key: c.frameset() for c in cams}
    world = Calibration(set_world_from_board(cal.data, {k: scene.board.detect(fs.color) for k, fs in fss.items()},
                                             scene.board))
    return {"cfg": cfg, "scene": scene, "gt": gt, "cams": cams, "session": session, "cal": cal, "world": world}


def pose_error(T_est, T_gt):
    D = inv_T(T_gt) @ T_est
    return np.linalg.norm(D[:3, 3]) * 1000, rotation_angle_deg(D[:3, :3])


def test_rig_relative_to_reference(rig):
    cal, gt = rig["cal"], rig["gt"]
    assert cal.data["rms_px"] < 0.6
    for i, key in enumerate(cal.keys):
        mm, deg = pose_error(cal.T_world_from_color(key), inv_T(gt[0]) @ gt[i])
        assert mm < 3.0 and deg < 0.3, (key, mm, deg)
    assert not cal.data["warnings"], cal.data["warnings"]


def test_world_frame_from_board(rig):
    world, gt = rig["world"], rig["gt"]
    assert world.world_is_board
    for i, key in enumerate(world.keys):
        mm, deg = pose_error(world.T_world_from_color(key), gt[i])
        assert mm < 3.0 and deg < 0.3, (key, mm, deg)


def test_depth_agrees_with_rgb(rig):
    dc = rig["cal"].data["depth_check"]
    assert set(dc) == {"cam1", "cam2", "cam3"}
    for k, v in dc.items():
        assert abs(v["offset_mm"]) < 1.5, (k, v)


def test_session_reload_and_resolve(rig, tmp_path):
    s = CaptureSession.load(rig["session"].folder)
    assert len(s.captures) == 12
    again = calibrate_session(s, progress=lambda m: None)
    assert abs(again.data["rms_px"] - rig["cal"].data["rms_px"]) < 1e-3     # corners are stored to 1e-4 px
    assert (s.folder / "calibration.json").exists() and (s.folder / "summary.txt").exists()


def test_fused_point_cloud_matches_scene(rig, tmp_path):
    """Table points of all cameras at z = 0, the stacked bricks' top at 19.2 mm: in world coordinates."""
    world, scene, cams = rig["world"], rig["scene"], rig["cams"]
    scene.set_board(None)
    builder = CloudBuilder()
    clouds = {}
    for cam in cams:
        fs = cam.frameset()
        pts, rgb = builder.camera_cloud(cam.info, fs.depth, world.T_world_from_color(cam.key), fs.color, None, 1,
                                        0.1, 2.0)
        clouds[cam.key] = crop(pts, rgb, (-0.2, -0.2, -0.05), (0.35, 0.4, 0.1))
    for key, (pts, rgb) in clouds.items():
        table = pts[(pts[:, 0] > 0.0) & (pts[:, 0] < 0.15) & (pts[:, 1] > 0.0) & (pts[:, 1] < 0.2)]
        assert len(table) > 1000
        assert abs(np.median(table[:, 2])) < 0.0015, (key, np.median(table[:, 2]))
        top = pts[(pts[:, 0] > 0.184) & (pts[:, 0] < 0.208) & (pts[:, 1] > 0.043) & (pts[:, 1] < 0.053)
                  & (pts[:, 2] > 0.015)]
        if len(top) > 20:                     # the red+white stack, seen from above
            assert abs(np.median(top[:, 2]) - 0.0192) < 0.002, (key, np.median(top[:, 2]))
    allp = np.concatenate([c[0] for c in clouds.values()])
    allc = np.concatenate([c[1] for c in clouds.values()])
    path = write_ply(tmp_path / "cloud.ply", allp, allc)
    head = path.read_bytes()[:300].decode("ascii", "ignore")
    assert f"element vertex {len(allp)}" in head and "property uchar red" in head
    scene.set_board(board_flat_pose(scene.board))


def test_recorder_with_simulated_cameras(rig, tmp_path):
    scene = rig["scene"]
    cams = [SyntheticCamera(f"cam{i + 1}", f"SIM{i}", "", scene, T, STREAMS, seed=i, phase_s=0.02 * i)
            for i, T in enumerate(rig["gt"])]
    for c in cams:
        c.frameset()                          # render once up front (the thread then only copies)
        c.start()
    try:
        time.sleep(0.5)
        rec = Recorder(tmp_path / "rec", cams, reference="cam1", fps=15)
        time.sleep(1.5)
        summary = rec.stop()
    finally:
        for c in cams:
            c.stop()
    assert summary["errors"] == 0 and sum(summary["dropped"].values()) == 0
    for c in cams:
        n = summary["frame_sets"][c.key]
        assert n >= 10, summary
        assert len(list((rec.folder / c.key / "depth").glob("*.png"))) == n
        assert len(list((rec.folder / c.key / "color").glob("*.jpg"))) == n
        assert len(list((rec.folder / c.key / "ir_left").glob("*.png"))) == n
    d = imread(rec.folder / "cam1" / "depth" / "000000.png")
    assert d.dtype == np.uint16 and np.array_equal(d, cams[0].frameset().depth)    # lossless
    sync = summary["sync"]
    # each camera is matched within half a frame period of cam1, so two others can be up to one period apart
    assert sync["complete_sets"] >= 10 and sync["spread_ms_median"] < 1000 / 15
    meta = read_json(rec.folder / "session.json")
    assert meta["finished"] and meta["cameras"]["cam2"]["depth_scale"] == 0.001
    assert (rec.folder / "sync.csv").read_text().count("\n") == sync["sets"] + 1


def test_recorder_color_video_and_export(rig, tmp_path):
    pytest.importorskip("av")
    from legocam.recording import Recording
    from legocam.video import export_preview
    scene = rig["scene"]
    cams = [SyntheticCamera(f"cam{i + 1}", f"SIM{i}", "", scene, T, STREAMS, seed=i, phase_s=0.02 * i)
            for i, T in enumerate(rig["gt"])]
    for c in cams:
        c.frameset()
        c.start()
    try:
        time.sleep(0.5)
        rec = Recorder(tmp_path / "rec", cams, reference="cam1", fps=15, color_format="video")
        time.sleep(1.5)
        summary = rec.stop()
    finally:
        for c in cams:
            c.stop()
    assert summary["errors"] == 0 and sum(summary["dropped"].values()) == 0
    meta = read_json(rec.folder / "session.json")
    assert meta["color_format"] == "video"
    with Recording(rec.folder) as r:
        for c in cams:
            n = summary["frame_sets"][c.key]
            assert n >= 10 and meta["color_video"][c.key]["frames"] == n
            assert not (rec.folder / c.key / "color").exists() and (rec.folder / c.key / "color.mkv").exists()
            truth = c.frameset().color                                       # static scene: every frame alike
            for i in (0, n // 2, n - 1, 1):
                img = r.color(c.key, i)
                assert img is not None and img.shape == truth.shape
                assert np.abs(img.astype(int) - truth.astype(int)).mean() < 3
            assert np.array_equal(r.depth(c.key, 0), truth_depth := c.frameset().depth) and truth_depth.dtype == np.uint16
        sets = r.sets()
    out = export_preview(rec.folder, progress=None)
    import av
    with av.open(str(out)) as v:
        assert sum(1 for _ in v.decode(video=0)) == len(sets)


def test_recorder_counts_skipped_frames(tmp_path):
    """Frames a camera numbered but never delivered while recording are counted per stream; gaps before the
    recording started are not."""
    from legocam.camera import FrameSet

    class Stub:
        key, info, listeners = "cam1", {}, []

    cam = Stub()
    rec = Recorder(tmp_path / "rec", [cam], save_streams=("depth",), fps=30)
    depth = np.zeros((4, 6), np.uint16)
    for seq, (nc, nd) in enumerate([(10, 10), (11, 11), (14, 12), (15, 16), (16, 17)]):   # 10 -> 14, 12 -> 16
        fs = FrameSet("cam1", seq, 1000.0 + seq / 30, 1e6 + seq * 33.3, depth=depth,
                      meta={"color": {"frame": nc}, "depth": {"frame": nd}})
        for listener in list(cam.listeners):
            listener(fs)
    summary = rec.stop()
    assert rec.skipped() == {"cam1": {"color": 2, "depth": 3}}
    assert summary["skipped"] == {"cam1": 3} and summary["frame_sets"] == {"cam1": 5}
    assert read_json(rec.folder / "session.json")["cameras"]["cam1"]["skipped_frames"] == {"color": 2, "depth": 3}
