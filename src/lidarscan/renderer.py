"""Dark autonomy sensor visualization for lidarscan."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from lidarscan.lidar import (
    Overrides,
    ScanResult,
    point_colors,
    simulate,
    terrain_height,
)
from lidarscan.presets import PRESET_ORDER, get_preset

BG = (4, 6, 10)
PANEL = (9, 12, 19)
BORDER = (36, 48, 70)
TEXT = (230, 238, 250)
MUTED = (124, 140, 168)

_FONT_PATHS = {
    "bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
    "regular": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ],
    "monobold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ],
}


@lru_cache(maxsize=128)
def _font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_PATHS[kind]:
        if Path(path).exists():
            return ImageFont.truetype(path, max(6, size))
    return ImageFont.load_default()


@lru_cache(maxsize=48)
def cached_sim(
    preset_id: str,
    beams: int | None = None,
    max_range: float | None = None,
    noise_cm: float | None = None,
    yaw: float | None = None,
    color_mode: str = "height",
    max_poses: int | None = None,
    sweep: float = 1.0,
) -> ScanResult:
    ov = Overrides(
        beams=beams, max_range_m=max_range, noise_cm=noise_cm, yaw_deg=yaw, color_mode=color_mode
    )
    return simulate(preset_id, ov, max_poses=max_poses, sweep=round(sweep, 3))


def _sim(preset_id: str, ov: Overrides | None, max_poses: int | None = None, sweep: float = 1.0):
    ov = ov or Overrides()
    return cached_sim(
        preset_id, ov.beams, ov.max_range_m, ov.noise_cm, ov.yaw_deg, ov.color_mode, max_poses, sweep
    )


# ------------------------------------------------------------------ projection
class Camera:
    def __init__(
        self,
        target: np.ndarray,
        azimuth_deg: float,
        elevation_deg: float,
        box: tuple[int, int, int, int],
        extent: float,
    ) -> None:
        self.target = target
        a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
        self.right = np.array([-math.sin(a), math.cos(a), 0.0])
        self.up = np.array([-math.cos(a) * math.sin(e), -math.sin(a) * math.sin(e), math.cos(e)])
        self.fwd = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        x0, y0, x1, y1 = box
        self.cx = (x0 + x1) / 2
        self.cy = (y0 + y1) / 2
        self.scale = min(x1 - x0, (y1 - y0) * 1.35) / (2.0 * extent)
        self.box = box

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - self.target
        u = self.cx + rel @ self.right * self.scale
        v = self.cy - rel @ self.up * self.scale
        depth = rel @ self.fwd
        return u, v, depth


def _splat(buf: np.ndarray, u: np.ndarray, v: np.ndarray, cols: np.ndarray, size: int, box) -> None:
    h, w = buf.shape[:2]
    x0, y0, x1, y1 = box
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    for dx in range(size):
        for dy in range(size):
            x = ui + dx
            y = vi + dy
            ok = (x >= max(0, x0)) & (x < min(w, x1)) & (y >= max(0, y0)) & (y < min(h, y1))
            np.maximum.at(buf, (y[ok], x[ok]), cols[ok])


def _polyline(draw: ImageDraw.ImageDraw, cam: Camera, pts: np.ndarray, fill, width: int = 1) -> None:
    u, v, _ = cam.project(pts)
    xy = list(zip(u.tolist(), v.tolist(), strict=True))
    if len(xy) >= 2:
        draw.line(xy, fill=fill, width=width)


def _circle3d(cx: float, cy: float, z: float, r: float, n: int = 120) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t), np.full(n, z)], 1)


def _draw_ego(draw, cam: Camera, pose, kind: str, accent) -> None:
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)

    def tf(local):
        arr = np.asarray(local, dtype=float)
        x = c * arr[:, 0] - s * arr[:, 1] + pose.x
        y = s * arr[:, 0] + c * arr[:, 1] + pose.y
        return np.stack([x, y, arr[:, 2] + pose.z], 1)

    if kind == "drone":
        body = tf([[0.4, 0, 2.6], [0, 0.4, 2.6], [-0.4, 0, 2.6], [0, -0.4, 2.6], [0.4, 0, 2.6]])
        _polyline(draw, cam, body, (*accent, 255), 2)
        for dx, dy in ((0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)):
            _polyline(draw, cam, tf([[0, 0, 2.6], [dx, dy, 2.6]]), (*accent, 220), 1)
            _polyline(draw, cam, _circle3d(0, 0, 0, 0.35) * [1, 1, 0] + tf([[dx, dy, 2.65]])[0], (*accent, 200), 1)
        return
    if kind == "amr":
        L, W, H = 0.9, 0.6, 0.45
    elif kind == "rover":
        L, W, H = 3.0, 2.4, 1.2
    else:
        L, W, H = 4.6, 1.9, 1.5
    corners = []
    for z in (0.05, H):
        ring = [[L / 2, W / 2, z], [L / 2, -W / 2, z], [-L / 2, -W / 2, z], [-L / 2, W / 2, z], [L / 2, W / 2, z]]
        corners.append(tf(ring))
    for ring in corners:
        _polyline(draw, cam, ring, (235, 245, 255, 255), 2)
    for k in range(4):
        _polyline(draw, cam, np.stack([corners[0][k], corners[1][k]]), (235, 245, 255, 220), 1)


def _ground_z(scene, x, y) -> float:
    return float(terrain_height(scene, np.array(x), np.array(y)))


# ------------------------------------------------------------------ panels
def render_panel(
    preset_id: str,
    phase: float = 0.0,
    width: int = 960,
    height: int = 540,
    overrides: Overrides | None = None,
    animate: bool = False,
    result: ScanResult | None = None,
) -> Image.Image:
    spec = get_preset(preset_id)
    ov = overrides or Overrides()
    mode = ov.color_mode
    if animate:
        full = _sim(preset_id, ov)
        n_total = len(full.poses_true)
        k = max(1, math.ceil(phase * n_total))
        res = full
        pose_limit = k
    else:
        res = result if result is not None else _sim(preset_id, ov)
        pose_limit = len(res.poses_true)
        sweep = (phase % 1.0) if phase > 0 else 1.0
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img, "RGBA")
    fs = max(9, int(height * 0.024))

    # header
    head_h = int(height * 0.085)
    d.text((int(width * 0.018), int(head_h * 0.2)), spec.title, font=_font("bold", int(fs * 1.4)), fill=TEXT)
    tw = d.textlength(spec.title, font=_font("bold", int(fs * 1.4)))
    badge_font = _font("monobold", int(fs * 0.85))
    bw = d.textlength(spec.badge, font=badge_font)
    bx1 = width - int(width * 0.018)
    bx0 = bx1 - bw - 14
    sub_x = int(width * 0.018) + tw + int(width * 0.02)
    sub_size = int(fs * 0.9)
    while sub_size > 6 and d.textlength(spec.subtitle, font=_font("regular", sub_size)) > bx0 - sub_x - 10:
        sub_size -= 1
    d.text((sub_x, int(head_h * 0.36)), spec.subtitle, font=_font("regular", sub_size), fill=MUTED)
    d.rounded_rectangle((bx0, head_h * 0.2, bx1, head_h * 0.8), radius=4, outline=(*spec.accent_rgb, 255))
    d.text((bx0 + 7, head_h * 0.3), spec.badge, font=badge_font, fill=spec.accent_rgb)
    d.line([(0, head_h), (width, head_h)], fill=(*BORDER, 255))

    tele = res.telemetry
    # HUD
    hud_top = head_h + int(height * 0.012)
    hud_h = int(height * 0.085)
    vals = [
        ("BEAMS", f"{res.beams}"),
        ("POINTS", f"{tele['total_points']:,}"),
        ("HIT RATE", f"{tele['hit_rate_pct']:.1f}%"),
        ("MAX RANGE", f"{res.max_range_m:.0f} m"),
        ("NOISE", f"{tele['noise_sigma_cm']:.1f} cm"),
        ("COVERAGE", f"{tele['map_coverage_pct']:.1f}%"),
    ]
    gap = int(width * 0.008)
    cw = (width - gap * (len(vals) + 1)) / len(vals)
    for i, (kk, v) in enumerate(vals):
        x0 = gap + i * (cw + gap)
        d.rounded_rectangle((x0, hud_top, x0 + cw, hud_top + hud_h), radius=4, fill=(*PANEL, 255), outline=(*BORDER, 255))
        d.text((x0 + 6, hud_top + hud_h * 0.08), kk, font=_font("regular", int(fs * 0.72)), fill=MUTED)
        d.text((x0 + 6, hud_top + hud_h * 0.42), v, font=_font("monobold", int(fs * 1.0)), fill=spec.accent_rgb)

    body_top = hud_top + hud_h + int(height * 0.012)
    body_bot = height - int(height * 0.012)
    split = int(width * 0.66)
    view_box = (int(width * 0.01), body_top, split - int(width * 0.008), body_bot)

    # ---- 3D view
    pts = res.points
    idx = res.pose_index
    sel = idx < pose_limit
    sweep = 1.0
    if sweep < 1.0 and not animate:
        last = idx == pose_limit - 1
        ref = res.poses_true[pose_limit - 1]
        ang = np.arctan2(pts[:, 1] - ref.y, pts[:, 0] - ref.x) - ref.yaw
        ang = np.mod(ang, 2 * np.pi)
        sel = sel & (~last | (ang <= sweep * 2 * np.pi))
    p = pts[sel]
    cols = point_colors(res, mode)[sel].astype(np.float32)
    traj = np.array([[q.x, q.y, q.z] for q in res.poses_true])
    center = traj[:pose_limit].mean(axis=0)
    center[2] = _ground_z(spec, center[0], center[1]) + 1.0
    span = np.percentile(np.linalg.norm(p[:, :2] - center[:2], axis=1), 88) if len(p) else 20.0
    extent = float(np.clip(span * 1.15, 8.0, 70.0))
    cam = Camera(center, spec.view_azimuth_deg, spec.view_elevation_deg, view_box, extent)

    # ground rings
    ego = res.poses_true[pose_limit - 1]
    gz = ego.z
    ring_step = _nice_step(res.max_range_m / 4)
    for rr in np.arange(ring_step, res.max_range_m + 1e-6, ring_step):
        circ = _circle3d(ego.x, ego.y, 0.0, rr, 160)
        circ[:, 2] = terrain_height(spec, circ[:, 0], circ[:, 1]) + 0.03
        u, v, _ = cam.project(circ)
        xy = list(zip(u.tolist(), v.tolist(), strict=True))
        d.line(xy, fill=(40, 120, 150, 150), width=1)
    # ring labels
    lab_font = _font("mono", int(fs * 0.7))
    for rr in np.arange(ring_step, res.max_range_m + 1e-6, ring_step):
        lp = np.array([[ego.x, ego.y - rr, gz + 0.03]])
        u, v, _ = cam.project(lp)
        if view_box[0] < u[0] < view_box[2] - 30 and view_box[1] < v[0] < view_box[3] - 10:
            d.text((u[0] + 3, v[0] - 2), f"{rr:.0f}m", font=lab_font, fill=(70, 150, 180))

    # points with glow
    buf = np.zeros((height, width, 3), dtype=np.float32)
    if len(p):
        u, v, depth = cam.project(p)
        order = np.argsort(-depth)
        u, v, cols = u[order], v[order], cols[order]
        size = 2 if width >= 900 else 1
        if len(p) > 250000:
            size = 1
        _splat(buf, u, v, np.clip(cols * 1.15, 0, 255), size, view_box)
    layer = Image.fromarray(buf.astype(np.uint8), "RGB")
    glow = layer.filter(ImageFilter.GaussianBlur(radius=max(1.0, width / 480)))
    base = np.asarray(img).astype(np.float32)
    add = np.asarray(layer).astype(np.float32) + np.asarray(glow).astype(np.float32) * 0.9
    out = 255 - (255 - base) * (255 - np.clip(add, 0, 255)) / 255
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img, "RGBA")

    # trajectory & ego
    tpts = traj[:pose_limit].copy()
    tpts[:, 2] += 0.05
    _polyline(d, cam, tpts, (255, 255, 255, 170), 1)
    _draw_ego(d, cam, ego, spec.ego_kind, spec.accent_rgb)
    # sensor frustum: sweep wedge
    top = np.array([[ego.x, ego.y, ego.z + spec.sensor_height_m]])
    sweep_ang = ego.yaw + (phase % 1.0) * 2 * np.pi * (3.0 if animate else 1.0)
    for da in (-0.12, 0.12):
        a = sweep_ang + da
        rr = min(res.max_range_m, extent * 1.1)
        endp = np.array([[ego.x + rr * math.cos(a), ego.y + rr * math.sin(a), gz]])
        _polyline(d, cam, np.vstack([top, endp]), (*spec.accent_rgb, 150), 1)
    a0 = sweep_ang - 0.12
    arc = np.linspace(a0, sweep_ang + 0.12, 12)
    rr = min(res.max_range_m, extent * 1.1)
    arcpts = np.stack([ego.x + rr * np.cos(arc), ego.y + rr * np.sin(arc), np.full(12, gz)], 1)
    _polyline(d, cam, arcpts, (*spec.accent_rgb, 200), 2)
    d.text((view_box[0] + 6, view_box[1] + 4), f"3D POINT CLOUD  |  color: {mode}", font=_font("mono", int(fs * 0.75)), fill=(150, 170, 200))

    # ---- right column: occupancy map + histogram
    rx0 = split + int(width * 0.004)
    rx1 = width - int(width * 0.012)
    map_bot = body_top + int((body_bot - body_top) * 0.70)
    _draw_map(img, (rx0, body_top, rx1, map_bot), res, pose_limit, fs, spec.accent_rgb)
    _draw_hist(img, (rx0, map_bot + int(height * 0.012), rx1, body_bot), res, sel, fs, spec.accent_rgb)
    return img


def _nice_step(x: float) -> float:
    for s in (1, 2, 5, 10, 20, 25, 50):
        if s >= x:
            return float(s)
    return 50.0


def _grid_masks(res: ScanResult, pose_limit: int) -> tuple[np.ndarray, np.ndarray]:
    if pose_limit >= len(res.poses_true):
        occ = (res.grid_hits >= 2) & (res.grid_logodds > -2.5)
        return occ, (res.grid_logodds < -0.3) & ~occ
    return _partial_cache(
        res.preset_id, res.beams, res.max_range_m, round(res.noise_sigma_m * 100, 3), pose_limit
    )


@lru_cache(maxsize=128)
def _partial_cache(preset_id, beams, max_range, noise, pose_limit):
    from lidarscan.lidar import OccupancyGrid

    res = cached_sim(preset_id, beams, max_range, noise)
    grid = OccupancyGrid(res.grid_bounds, res.grid_res)
    spec = res.scene
    n_poses = max(1, len(res.poses_true))
    stride_pts = max(1, len(res.points) // (2500 * n_poses))
    for i in range(pose_limit):
        pc = res.poses_corrected[i]
        pt = res.poses_true[i]
        p = res.points[res.pose_index == i][::stride_pts]
        if len(p) == 0:
            continue
        gz = terrain_height(spec, p[:, 0], p[:, 1])
        occ = p[:, 2] > gz + 0.3
        grid.insert_scan(pc.x, pc.y, p[:, 0] + pc.x - pt.x, p[:, 1] + pc.y - pt.y, occ)
    occ = grid.occupied_mask
    return occ, grid.free_mask & ~occ


def _draw_map(img, box, res: ScanResult, pose_limit: int, fs: int, accent) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=4, fill=(6, 8, 14, 255), outline=(*BORDER, 255))
    title_h = int(fs * 1.6)
    d.text((x0 + 6, y0 + 3), "LOG-ODDS OCCUPANCY SLAM", font=_font("mono", int(fs * 0.75)), fill=(150, 170, 200))
    occ, free = _grid_masks(res, pose_limit)
    ny, nx = occ.shape
    rgb = np.zeros((ny, nx, 3), dtype=np.uint8)
    rgb[...] = (10, 13, 22)
    rgb[free] = (26, 48, 70)
    thick = occ.copy()
    thick[1:, :] |= occ[:-1, :]
    thick[:-1, :] |= occ[1:, :]
    thick[:, 1:] |= occ[:, :-1]
    thick[:, :-1] |= occ[:, 1:]
    rgb[thick] = (90, 220, 255)
    rgb[occ] = (225, 252, 255)
    mimg = Image.fromarray(rgb[::-1], "RGB")
    bx0, by0, by1 = x0 + 5, y0 + title_h, y1 - 5
    aw, ah = x1 - 5 - bx0, by1 - by0
    scale = min(aw / nx, ah / ny)
    mw, mh = max(1, int(nx * scale)), max(1, int(ny * scale))
    mimg = mimg.resize((mw, mh), Image.NEAREST)
    ox = bx0 + (aw - mw) // 2
    oy = by0 + (ah - mh) // 2
    img.paste(mimg, (ox, oy))
    d = ImageDraw.Draw(img, "RGBA")
    gx0, _, gy0, _ = res.grid_bounds

    def to_px(x, y):
        return ox + (x - gx0) / res.grid_res * scale, oy + mh - (y - gy0) / res.grid_res * scale

    tr = [to_px(q.x, q.y) for q in res.poses_corrected[:pose_limit]]
    if len(tr) > 1:
        d.line(tr, fill=(255, 190, 70, 255), width=2)
    od = [to_px(q.x, q.y) for q in res.poses_odom[:pose_limit]]
    if len(od) > 1:
        d.line(od, fill=(255, 90, 120, 170), width=1)
    if tr:
        ex, ey = tr[-1]
        r = max(3, int(fs * 0.35))
        d.ellipse((ex - r, ey - r, ex + r, ey + r), fill=(255, 255, 255, 255), outline=(*accent, 255))
    d.rectangle((ox, oy, ox + mw - 1, oy + mh - 1), outline=(50, 66, 96, 255))


def _draw_hist(img, box, res: ScanResult, sel: np.ndarray, fs: int, accent) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=4, fill=(*PANEL, 255), outline=(*BORDER, 255))
    d.text((x0 + 6, y0 + 3), "RANGE HISTOGRAM (m)", font=_font("mono", int(fs * 0.72)), fill=(150, 170, 200))
    rng = res.ranges[sel] if sel is not None and len(sel) == len(res.ranges) else res.ranges
    px0, py0, px1, py1 = x0 + 8, y0 + int(fs * 1.7), x1 - 8, y1 - int(fs * 1.3)
    if len(rng) and py1 > py0:
        hist, _edges = np.histogram(rng, bins=36, range=(0, res.max_range_m))
        hm = max(1, hist.max())
        bw = (px1 - px0) / len(hist)
        from lidarscan.lidar import turbo

        for i, h in enumerate(hist):
            bh = (py1 - py0) * h / hm
            col = tuple(int(c * 255) for c in turbo(np.array(i / len(hist))))
            d.rectangle((px0 + i * bw, py1 - bh, px0 + (i + 1) * bw - 1, py1), fill=(*col, 230))
    d.line((px0, py1, px1, py1), fill=(*BORDER, 255))
    lf = _font("mono", int(fs * 0.65))
    d.text((px0, py1 + 2), "0", font=lf, fill=MUTED)
    lab = f"{res.max_range_m:.0f}"
    d.text((px1 - d.textlength(lab, font=lf), py1 + 2), lab, font=lf, fill=MUTED)


def render_frame(
    preset_id: str,
    phase: float = 0.0,
    width: int = 960,
    height: int = 540,
    overrides: Overrides | None = None,
) -> Image.Image:
    big = render_panel(preset_id, phase, width * 2, height * 2, overrides)
    return big.resize((width, height), Image.LANCZOS)


SHEET_MODE = {
    "urban-intersection": "height",
    "warehouse-aisles": "intensity",
    "mars-crater-rover": "height",
    "highway-multi-lane": "range",
    "indoor-office-slam": "height",
    "tunnel-inspection": "range",
}


def render_proof_sheet(width: int = 1920, height: int = 1140) -> Image.Image:
    sheet = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(sheet, "RGBA")
    head = int(height * 0.058)
    d.text((24, int(head * 0.2)), "LIDARSCAN", font=_font("bold", int(head * 0.48)), fill=TEXT)
    sub = (
        "Multi-Beam 3D LiDAR Ray-Casting  |  Point Clouds  |  Log-Odds Occupancy Grid SLAM  |  "
        "Odometry Drift & Loop Closure  |  6 Autonomy Scenes"
    )
    d.text((int(width * 0.15), int(head * 0.36)), sub, font=_font("mono", int(head * 0.25)), fill=MUTED)
    d.line((16, head, width - 16, head), fill=BORDER)
    cols, rows = 3, 2
    gap = 14
    tw = (width - gap * (cols + 1)) // cols
    th = (height - head - gap * (rows + 1)) // rows
    for i, pid in enumerate(PRESET_ORDER):
        r, c = divmod(i, cols)
        x = gap + c * (tw + gap)
        y = head + gap + r * (th + gap)
        panel = render_panel(pid, 0.0, tw * 2, th * 2, Overrides(color_mode=SHEET_MODE[pid]))
        panel = panel.resize((tw, th), Image.LANCZOS)
        sheet.paste(panel, (x, y))
        d.rectangle((x, y, x + tw - 1, y + th - 1), outline=(50, 70, 110))
    return sheet


def render_demo_gif(
    out: str | Path,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    seconds: float = 6.0,
    preset_id: str = "indoor-office-slam",
) -> Path:
    """Animated SLAM demo: spinning sweep while the ego trajectory builds the occupancy grid."""
    n_frames = max(2, round(seconds * fps))
    frames: list[Image.Image] = []
    _sim(preset_id, Overrides())
    for i in range(n_frames):
        phase = (i + 1) / n_frames
        frame = render_panel(preset_id, phase, width * 2, height * 2, Overrides(), animate=True)
        frame = frame.resize((width, height), Image.LANCZOS)
        frames.append(frame.convert("P", palette=Image.ADAPTIVE, colors=128))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
    return out
