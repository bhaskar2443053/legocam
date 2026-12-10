"""legocam command line.

    python -m legocam                          the app (preview, record, calibrate, 3D view)
    python -m legocam --synthetic              the app with three simulated cameras (no hardware needed)
    python -m legocam cameras                  connected RealSense cameras, USB link, stream modes
    python -m legocam board                    printable calibration board (PDF + PNG) in data/board
    python -m legocam calibrate <session>      solve a calibration session folder again
    python -m legocam sync <recording>         pair a recording's frames again (sync.csv)
    python -m legocam cloud <recording>        fused point cloud of one frame set as PLY
    python -m legocam export-video <recording> an MP4 to watch: all cameras side by side, color + depth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def cmd_cameras(args, cfg):
    from .realsense import device_modes, list_devices
    devs = list_devices()
    if not devs:
        print("No RealSense camera found (close other programs using them, e.g. RealSense Viewer).")
        return 1
    assigned = {s.serial: s.key for s in cfg.cameras}
    for d in devs:
        slot = assigned.get(d["serial"], "")
        print(f"{d['serial']:>14}  {d['name']:<24} fw {d['firmware']:<10} USB {d['usb']:<4} {slot}")
        if args.modes:
            m = device_modes(d["serial"])
            for k, v in m.items():
                sizes = sorted({(w, h) for w, h, _ in v}, key=lambda x: -x[0] * x[1])
                print(f"{'':16}{k:<6}" + ", ".join(
                    f"{w}x{h}@{'/'.join(str(f) for f in sorted({f for ww, hh, f in v if (ww, hh) == (w, h)}))}"
                    for w, h in sizes))
    return 0


def cmd_board(args, cfg):
    from .board import Board
    pdf, png = Board(cfg.board).save_printable(cfg.resolve(args.out))
    print(f"{pdf}\n{png}\nPrint the PDF at 100 % (actual size) and check the 100 mm bar.")
    return 0


def cmd_calibrate(args, cfg):
    from .board import Board
    from .calibration import CaptureSession, calibrate_session
    session = CaptureSession.load(args.session)
    if args.redetect:
        session.board_cfg = cfg.board
        session.redetect(Board(cfg.board))
    cal = calibrate_session(session, args.refine_intrinsics)
    print()
    print(cal.summary())
    print(f"\n{cal.path}")
    return 0


def cmd_sync(args, cfg):
    from .files import read_json
    from .sync import write_sync_csv
    folder = Path(args.recording)
    meta = read_json(folder / "session.json")
    keys = list(meta["cameras"])
    fps = min(float(c.get("fps") or 30) for c in meta["cameras"].values())
    stats = write_sync_csv(folder, keys, meta.get("reference_camera", keys[0]), fps, args.tolerance_ms)
    print(stats)
    return 0


def cmd_cloud(args, cfg):
    import csv

    from .calibration import Calibration
    from .pointcloud import CloudBuilder, crop, write_ply
    from .recording import Recording
    folder = Path(args.recording)
    recording = Recording(folder)
    meta = recording.meta
    cal_path = Path(args.calibration) if args.calibration else folder / "calibration.json"
    if not cal_path.exists():
        print("No calibration: pass --calibration <calibration.json>.")
        return 1
    cal = Calibration.load(cal_path)
    with open(folder / "sync.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("sync.csv is empty")
        return 1
    if args.set is None:
        row = next((r for r in rows if r["complete"] == "1"), rows[0])
    else:
        row = rows[args.set]
    builder, clouds = CloudBuilder(), []
    for key, info in meta["cameras"].items():
        idx = int(row.get(f"{key}_index", -1))
        T = cal.T_world_from_color(key)
        if idx < 0 or T is None:
            print(f"{key}: no frame in this set" if idx < 0 else f"{key}: not in the calibration")
            continue
        depth = recording.depth(key, idx)
        if depth is None:
            print(f"{key}: no depth image {idx}")
            continue
        color = recording.color(key, idx)
        pts, rgb = builder.camera_cloud(info, depth, T, color, None, args.decimate, cfg.preview.depth_min_m,
                                        cfg.preview.depth_max_m, cal.refined_intrinsics(key))
        if cal.world_is_board and not args.no_crop:
            pts, rgb = crop(pts, rgb, cfg.preview.crop_min_m, cfg.preview.crop_max_m)
        clouds.append((pts, rgb))
        print(f"{key}: {len(pts)} points")
    if not clouds:
        return 1
    pts = np.concatenate([c[0] for c in clouds])
    rgb = np.concatenate([c[1] for c in clouds])
    out = Path(args.out or folder / f"cloud_set{row['set']}.ply")
    write_ply(out, pts, rgb)
    print(f"{len(pts)} points -> {out}")
    return 0


def cmd_export_video(args, cfg):
    from .video import export_preview
    export_preview(args.recording, args.out, args.tile_width, depth=not args.no_depth)
    return 0


def main(argv=None):
    from .config import load_config
    ap = argparse.ArgumentParser(prog="legocam", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="rig config (default config/rig.json)")
    ap.add_argument("--synthetic", action="store_true", help="simulated cameras instead of RealSense")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("cameras", help="list connected RealSense cameras")
    p.add_argument("--modes", action="store_true", help="also list stream modes")
    p = sub.add_parser("board", help="write the printable board")
    p.add_argument("--out", default="data/board")
    p = sub.add_parser("calibrate", help="solve a calibration session folder")
    p.add_argument("session")
    p.add_argument("--refine-intrinsics", action="store_true")
    p.add_argument("--redetect", action="store_true", help="detect the board again (uses the board in the config)")
    p = sub.add_parser("sync", help="pair a recording's frames again (sync.csv)")
    p.add_argument("recording")
    p.add_argument("--tolerance-ms", type=float, default=None, help="default: half a frame period")
    p = sub.add_parser("cloud", help="fused point cloud of one frame set of a recording, as PLY")
    p.add_argument("recording")
    p.add_argument("--set", type=int, default=None, help="row of sync.csv (default: first complete set)")
    p.add_argument("--calibration", default=None, help="default: the recording's calibration.json")
    p.add_argument("--decimate", type=int, default=1)
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--out", default=None)
    p = sub.add_parser("export-video", help="an MP4 to watch a recording: all cameras side by side, color + depth")
    p.add_argument("recording")
    p.add_argument("--out", default=None, help="default: <recording>/preview.mp4")
    p.add_argument("--tile-width", type=int, default=640, help="width of each camera's picture (pixels)")
    p.add_argument("--no-depth", action="store_true", help="color only")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd is None:
        from .app import run
        from .config import save_config
        if not cfg.path.exists():
            save_config(cfg)
        run(cfg, synthetic=args.synthetic)
        return 0
    return {"cameras": cmd_cameras, "board": cmd_board, "calibrate": cmd_calibrate, "sync": cmd_sync,
            "cloud": cmd_cloud, "export-video": cmd_export_video}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
