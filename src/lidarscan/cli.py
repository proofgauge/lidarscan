"""Command-line interface for lidarscan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lidarscan.lidar import COLOR_MODES, Overrides, export_cloud, simulate
from lidarscan.presets import PRESET_ORDER, list_presets
from lidarscan.renderer import render_demo_gif, render_frame, render_proof_sheet
from lidarscan.studio import serve_studio


def _add_override_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="urban-intersection", choices=PRESET_ORDER, help="Preset ID")
    p.add_argument("--beams", type=int, default=None, help="Vertical beam count (16-128)")
    p.add_argument("--range", type=float, default=None, dest="max_range", help="Max range (m)")
    p.add_argument("--noise", type=float, default=None, help="Range noise sigma (cm)")
    p.add_argument("--yaw", type=float, default=None, help="Sensor yaw offset (deg)")
    p.add_argument("--color", default="height", choices=COLOR_MODES, help="Point colour mode")


def _overrides_from_args(args: argparse.Namespace) -> Overrides:
    return Overrides(
        beams=args.beams,
        max_range_m=args.max_range,
        noise_cm=args.noise,
        yaw_deg=args.yaw,
        color_mode=args.color,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lidarscan",
        description="Multi-beam 3D LiDAR ray-casting, point-cloud and occupancy-grid SLAM simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List all available presets")

    p_ren = sub.add_parser("render", help="Render a single preset frame to PNG")
    _add_override_args(p_ren)
    p_ren.add_argument("--out", default="lidarscan.png", help="Output PNG path")
    p_ren.add_argument("--width", type=int, default=960, help="Image width in pixels")
    p_ren.add_argument("--height", type=int, default=540, help="Image height in pixels")
    p_ren.add_argument("--phase", type=float, default=0.0, help="Sweep phase in [0, 1]")
    p_ren.add_argument("--json", default=None, help="Optional path to write telemetry JSON")

    p_ex = sub.add_parser("export", help="Export the accumulated point cloud (.ply / .xyz) + JSON")
    _add_override_args(p_ex)
    p_ex.add_argument("--format", default="ply", choices=("ply", "xyz"), help="Point cloud format")
    p_ex.add_argument("--out", default=None, help="Output point cloud path")
    p_ex.add_argument("--json", default=None, help="Optional path to write telemetry JSON")

    p_sh = sub.add_parser("sheet", help="Render the 3x2 6-preset proof sheet")
    p_sh.add_argument("--out", default="docs/proof-sheet.png", help="Output PNG path")
    p_sh.add_argument("--width", type=int, default=1920, help="Sheet width")
    p_sh.add_argument("--height", type=int, default=1140, help="Sheet height")

    p_dm = sub.add_parser("demo", help="Render animated SLAM showcase GIF")
    p_dm.add_argument("--out", default="docs/demo.gif", help="Output GIF path")
    p_dm.add_argument("--width", type=int, default=480, help="GIF width")
    p_dm.add_argument("--height", type=int, default=270, help="GIF height")
    p_dm.add_argument("--fps", type=int, default=10, help="Frames per second")
    p_dm.add_argument("--seconds", type=float, default=6.0, help="GIF duration in seconds")
    p_dm.add_argument("--preset", default="indoor-office-slam", choices=PRESET_ORDER)

    p_st = sub.add_parser("studio", help="Launch dark-mode local interactive web studio")
    p_st.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_st.add_argument("--port", type=int, default=8765, help="Bind port")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        for spec in list_presets():
            print(f"{spec.preset_id:20s}  {spec.title:22s}  {spec.subtitle}")
        return 0

    if args.command == "render":
        ov = _overrides_from_args(args)
        img = render_frame(
            args.preset, phase=args.phase, width=args.width, height=args.height, overrides=ov
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print(f"wrote {out}")
        if args.json:
            jp = Path(args.json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(simulate(args.preset, ov).telemetry, indent=2))
            print(f"wrote {jp}")
        return 0

    if args.command == "export":
        ov = _overrides_from_args(args)
        res = simulate(args.preset, ov)
        out = Path(args.out or f"{args.preset}.{args.format}")
        export_cloud(res, out, args.format)
        print(f"wrote {out} ({len(res.points)} points)")
        if args.json:
            export_cloud(res, Path(args.json), "json")
            print(f"wrote {args.json}")
        return 0

    if args.command == "sheet":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        render_proof_sheet(args.width, args.height).save(out)
        print(f"wrote {out}")
        return 0

    if args.command == "demo":
        out = render_demo_gif(
            args.out,
            width=args.width,
            height=args.height,
            fps=args.fps,
            seconds=args.seconds,
            preset_id=args.preset,
        )
        print(f"wrote {out}")
        return 0

    if args.command == "studio":
        serve_studio(args.host, args.port)
        return 0

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
