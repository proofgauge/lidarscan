"""Vectorized multi-beam 3D LiDAR ray-caster, point clouds and log-odds occupancy SLAM."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lidarscan.presets import Bore, Box, Cylinder, Scene, get_preset

COLOR_MODES = ("height", "intensity", "range")
BEAM_CHOICES = (16, 32, 64, 128)
L_OCC = 0.85
L_FREE = -0.4
L_CLIP = 5.0


@dataclass
class Overrides:
    beams: int | None = None
    max_range_m: float | None = None
    noise_cm: float | None = None
    yaw_deg: float | None = None
    color_mode: str = "height"
    azimuth_steps: int | None = None


@dataclass
class Pose:
    x: float
    y: float
    z: float
    yaw: float


@dataclass
class ScanResult:
    preset_id: str
    scene: Scene
    beams: int
    max_range_m: float
    noise_sigma_m: float
    color_mode: str
    points: np.ndarray  # (N, 3) world frame, noise applied
    intensity: np.ndarray  # (N,)
    ranges: np.ndarray  # (N,) true-ish measured range
    pose_index: np.ndarray  # (N,)
    rays_total: int
    poses_true: list[Pose]
    poses_odom: list[Pose]
    poses_corrected: list[Pose]
    grid_logodds: np.ndarray
    grid_hits: np.ndarray
    grid_bounds: tuple[float, float, float, float]
    grid_res: float
    telemetry: dict = field(default_factory=dict)


# ------------------------------------------------------------------ batched intersections
def ray_boxes_batch(
    origin: np.ndarray, dirs: np.ndarray, boxes: list[Box], z_bases: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized slab test of all rays against all boxes. Returns (t, normal, box index)."""
    n = len(dirs)
    if not boxes:
        return np.full(n, np.inf), np.zeros((n, 3)), np.zeros(n, dtype=int)
    yaw = np.radians([b.yaw_deg for b in boxes])
    c, s = np.cos(yaw), np.sin(yaw)
    cx = np.array([(b.x0 + b.x1) / 2 for b in boxes])
    cy = np.array([(b.y0 + b.y1) / 2 for b in boxes])
    hx = np.array([(b.x1 - b.x0) / 2 for b in boxes])
    hy = np.array([(b.y1 - b.y0) / 2 for b in boxes])
    lo = np.stack([-hx, -hy, np.array([b.z0 for b in boxes]) + z_bases], 1)
    hi = np.stack([hx, hy, np.array([b.z1 for b in boxes]) + z_bases], 1)
    rx, ry = origin[0] - cx, origin[1] - cy
    o = np.stack([c * rx + s * ry, -s * rx + c * ry, np.full(len(boxes), origin[2])], 1)  # (B,3)
    dx, dy, dz = dirs[:, 0][:, None], dirs[:, 1][:, None], dirs[:, 2][:, None]
    dl = np.stack([c * dx + s * dy, -s * dx + c * dy, np.broadcast_to(dz, (len(dirs), len(boxes)))], 2)  # (N,B,3)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(np.abs(dl) > 1e-12, dl, 1.0)
        inv = np.where(np.abs(dl) > 1e-12, 1.0 / safe, np.inf)
        t1 = (lo - o) * inv
        t2 = (hi - o) * inv
    tn = np.minimum(t1, t2)
    tf = np.maximum(t1, t2)
    t_enter = tn.max(axis=2)
    t_exit = tf.min(axis=2)
    hit = (t_enter <= t_exit) & (t_exit > 1e-6)
    use_enter = t_enter > 1e-6
    t = np.where(hit, np.where(use_enter, t_enter, t_exit), np.inf)
    axis = np.where(use_enter, tn.argmax(axis=2), tf.argmin(axis=2))
    k = t.argmin(axis=1)
    rows = np.arange(n)
    tk = t[rows, k]
    ax = axis[rows, k]
    ue = use_enter[rows, k]
    dlk = dl[rows, k]
    sgn = np.where(ue, -np.sign(dlk[rows, ax]), np.sign(dlk[rows, ax]))
    n_local = np.zeros((n, 3))
    n_local[rows, ax] = sgn
    ck, sk = c[k], s[k]
    normal = np.stack(
        [ck * n_local[:, 0] - sk * n_local[:, 1], sk * n_local[:, 0] + ck * n_local[:, 1], n_local[:, 2]],
        1,
    )
    return tk, normal, k


def ray_cylinders_batch(
    origin: np.ndarray, dirs: np.ndarray, cyls: list[Cylinder], z_bases: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ray test of all rays against all vertical cylinders."""
    n = len(dirs)
    if not cyls:
        return np.full(n, np.inf), np.zeros((n, 3)), np.zeros(n, dtype=int)
    cx = np.array([c.cx for c in cyls])
    cy = np.array([c.cy for c in cyls])
    rad = np.array([c.radius for c in cyls])
    z0 = np.array([c.z0 for c in cyls]) + z_bases
    z1 = np.array([c.z1 for c in cyls]) + z_bases
    ox, oy = (origin[0] - cx)[None, :], (origin[1] - cy)[None, :]
    dx, dy, dz = dirs[:, 0][:, None], dirs[:, 1][:, None], dirs[:, 2][:, None]
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    cc = ox * ox + oy * oy - rad**2
    disc = b * b - 4.0 * a * cc
    ok = (disc >= 0) & (a > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    aa = np.where(a > 1e-12, a, 1.0)
    best = np.full(disc.shape, np.inf)
    nx_ = np.zeros(disc.shape)
    ny_ = np.zeros(disc.shape)
    for root, sign in (((-b - sq) / (2 * aa), 1.0), ((-b + sq) / (2 * aa), -1.0)):
        z = origin[2] + root * dz
        valid = ok & (root > 1e-6) & (z >= z0) & (z <= z1) & (root < best)
        px = ox + root * dx
        py = oy + root * dy
        nx_ = np.where(valid, px / rad * sign, nx_)
        ny_ = np.where(valid, py / rad * sign, ny_)
        best = np.where(valid, root, best)
    nz_ = np.zeros(disc.shape)
    for zc, nzv in ((z0, -1.0), (z1, 1.0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            ddz = np.where(np.abs(dz) > 1e-12, dz, 1.0)
            tc = np.where(np.abs(dz) > 1e-12, (zc - origin[2]) / ddz, np.inf)
        px = ox + tc * dx
        py = oy + tc * dy
        valid = (tc > 1e-6) & (px * px + py * py <= rad**2) & (tc < best)
        nx_ = np.where(valid, 0.0, nx_)
        ny_ = np.where(valid, 0.0, ny_)
        nz_ = np.where(valid, nzv, nz_)
        best = np.where(valid, tc, best)
    k = best.argmin(axis=1)
    rows = np.arange(n)
    normal = np.stack([nx_[rows, k], ny_[rows, k], nz_[rows, k]], 1)
    return best[rows, k], normal, k

def cx_of(box: Box) -> float:
    return (box.x0 + box.x1) / 2


def cy_of(box: Box) -> float:
    return (box.y0 + box.y1) / 2


# ------------------------------------------------------------------ terrain
def terrain_height(scene: Scene, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ground height (m) at world (x, y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if scene.ground != "mars":
        return np.zeros(np.broadcast(x, y).shape)
    p = scene.terrain_params
    r = np.hypot(x - p["cx"], y - p["cy"])
    rr = p["rim_r"]
    inside = np.clip(1.0 - (r / rr) ** 2, 0.0, 1.0)
    bowl = -p["depth"] * inside**1.3
    rim = p["rim_h"] * np.exp(-0.5 * ((r - rr) / (0.14 * rr)) ** 2)
    dunes = p["rough"] * (np.sin(0.21 * x + 0.7) * np.cos(0.17 * y) + 0.5 * np.sin(0.43 * y + 1.3))
    return bowl + rim + dunes


# ------------------------------------------------------------------ intersections
def ray_box(
    origin: np.ndarray, dirs: np.ndarray, box: Box, z_base: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic ray-box (slab) intersection. Returns (t, normal) with t=inf on miss."""
    c, s = math.cos(math.radians(box.yaw_deg)), math.sin(math.radians(box.yaw_deg))
    cx, cy = (box.x0 + box.x1) / 2.0, (box.y0 + box.y1) / 2.0
    hx, hy = (box.x1 - box.x0) / 2.0, (box.y1 - box.y0) / 2.0
    rx, ry = origin[0] - cx, origin[1] - cy
    ox, oy, oz = c * rx + s * ry, -s * rx + c * ry, origin[2]
    os_ = (ox, oy, oz)
    dl = (c * dirs[:, 0] + s * dirs[:, 1], -s * dirs[:, 0] + c * dirs[:, 1], dirs[:, 2])
    lo = (-hx, -hy, box.z0 + z_base)
    hi = (hx, hy, box.z1 + z_base)
    tn, tf, iv = [], [], []
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(3):
            dk = dl[k]
            near0 = np.abs(dk) <= 1e-12
            i_k = np.where(near0, np.inf, 1.0 / np.where(near0, 1.0, dk))
            a1 = (lo[k] - os_[k]) * i_k
            a2 = (hi[k] - os_[k]) * i_k
            # parallel rays: inside slab -> unbounded, outside -> no hit
            outside = near0 & ((os_[k] < lo[k]) | (os_[k] > hi[k]))
            a_lo, a_hi = np.minimum(a1, a2), np.maximum(a1, a2)
            tn.append(np.where(near0, np.where(outside, np.inf, -np.inf), a_lo))
            tf.append(np.where(near0, np.where(outside, -np.inf, np.inf), a_hi))
            iv.append(i_k)
    t_enter = np.maximum(np.maximum(tn[0], tn[1]), tn[2])
    t_exit = np.minimum(np.minimum(tf[0], tf[1]), tf[2])
    axis_enter = np.where(tn[0] >= tn[1], np.where(tn[0] >= tn[2], 0, 2), np.where(tn[1] >= tn[2], 1, 2))
    axis_exit = np.where(tf[0] <= tf[1], np.where(tf[0] <= tf[2], 0, 2), np.where(tf[1] <= tf[2], 1, 2))
    hit = (t_enter <= t_exit) & (t_exit > 1e-6)
    use_enter = t_enter > 1e-6
    t = np.where(hit, np.where(use_enter, t_enter, t_exit), np.inf)
    axis = np.where(use_enter, axis_enter, axis_exit)
    rows = np.arange(len(dirs))
    dl_arr = np.stack(dl, 1)
    dax = dl_arr[rows, axis]
    sgn = np.where(use_enter, -np.sign(dax), np.sign(dax))
    nl = [np.where(axis == k, sgn, 0.0) for k in range(3)]
    normal = np.stack([c * nl[0] - s * nl[1], s * nl[0] + c * nl[1], nl[2]], 1)
    return t, normal


def ray_cylinder(
    origin: np.ndarray, dirs: np.ndarray, cyl: Cylinder, z_base: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic ray-vertical-cylinder intersection (side + caps)."""
    ox, oy = origin[0] - cyl.cx, origin[1] - cyl.cy
    dx, dy, dz = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    cc = ox * ox + oy * oy - cyl.radius**2
    disc = b * b - 4.0 * a * cc
    ok = (disc >= 0) & (a > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    aa = np.where(a > 1e-12, a, 1.0)
    z0, z1 = cyl.z0 + z_base, cyl.z1 + z_base
    best = np.full(len(dirs), np.inf)
    normal = np.zeros_like(dirs)
    for root, sign in (((-b - sq) / (2 * aa), 1.0), ((-b + sq) / (2 * aa), -1.0)):
        z = origin[2] + root * dz
        valid = ok & (root > 1e-6) & (z >= z0) & (z <= z1) & (root < best)
        px = ox + root * dx
        py = oy + root * dy
        n = np.stack([px, py, np.zeros_like(px)], 1) / cyl.radius * sign
        normal = np.where(valid[:, None], n, normal)
        best = np.where(valid, root, best)
    for zc, nz in ((z0, -1.0), (z1, 1.0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            tc = np.where(np.abs(dz) > 1e-12, (zc - origin[2]) / np.where(np.abs(dz) > 1e-12, dz, 1.0), np.inf)
        px = ox + tc * dx
        py = oy + tc * dy
        valid = (tc > 1e-6) & (px * px + py * py <= cyl.radius**2) & (tc < best)
        n = np.zeros_like(dirs)
        n[:, 2] = nz
        normal = np.where(valid[:, None], n, normal)
        best = np.where(valid, tc, best)
    return best, normal


def ray_bore(origin: np.ndarray, dirs: np.ndarray, bore: Bore) -> tuple[np.ndarray, np.ndarray]:
    """Ray intersection with the inside wall of a horizontal cylindrical bore along x."""
    oy, oz = origin[1] - bore.cy, origin[2] - bore.cz
    dy, dz = dirs[:, 1], dirs[:, 2]
    a = dy * dy + dz * dz
    b = 2.0 * (oy * dy + oz * dz)
    cc = oy * oy + oz * oz - bore.radius**2
    disc = b * b - 4.0 * a * cc
    ok = (disc >= 0) & (a > 1e-12)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    aa = np.where(a > 1e-12, a, 1.0)
    t_far = (-b + sq) / (2 * aa)
    t_near = (-b - sq) / (2 * aa)
    inside = cc < 0
    t = np.where(inside, t_far, t_near)
    x = origin[0] + t * dirs[:, 0]
    valid = ok & (t > 1e-6) & (x >= bore.x0) & (x <= bore.x1)
    t = np.where(valid, t, np.inf)
    py = oy + t * dy
    pz = oz + t * dz
    sign = np.where(inside, -1.0, 1.0)
    normal = np.stack([np.zeros_like(py), py, pz], 1) / bore.radius * np.reshape(sign, (-1, 1))
    return t, normal


def ray_ground(
    origin: np.ndarray, dirs: np.ndarray, scene: Scene, max_range: float
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-ground intersection: analytic for flat ground, marched + bisected for terrain."""
    dz = dirs[:, 2]
    if scene.ground != "mars":
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dz < -1e-9, -origin[2] / np.where(dz < -1e-9, dz, -1.0), np.inf)
        t = np.where((t > 1e-6) & (t <= max_range), t, np.inf)
        normal = np.tile(np.array([0.0, 0.0, 1.0]), (len(dirs), 1))
        return t, normal
    steps = 160
    ts = np.linspace(0.2, max_range, steps)
    px = origin[0] + np.outer(ts, dirs[:, 0])
    py = origin[1] + np.outer(ts, dirs[:, 1])
    pz = origin[2] + np.outer(ts, dirs[:, 2])
    f = pz - terrain_height(scene, px, py)
    below = f <= 0
    any_hit = below.any(axis=0)
    k = below.argmax(axis=0)
    k0 = np.maximum(k - 1, 0)
    idx = np.arange(len(dirs))
    ta = ts[k0]
    tb = ts[k]
    ta = np.where(k == 0, 0.0, ta)
    for _ in range(14):
        tm = 0.5 * (ta + tb)
        fm = origin[2] + tm * dz - terrain_height(scene, origin[0] + tm * dirs[:, 0], origin[1] + tm * dirs[:, 1])
        above = fm > 0
        ta = np.where(above, tm, ta)
        tb = np.where(above, tb, tm)
    t = np.where(any_hit, 0.5 * (ta + tb), np.inf)
    hx = origin[0] + t * dirs[:, 0]
    hy = origin[1] + t * dirs[:, 1]
    e = 0.05
    gx = (terrain_height(scene, hx + e, hy) - terrain_height(scene, hx - e, hy)) / (2 * e)
    gy = (terrain_height(scene, hx, hy + e) - terrain_height(scene, hx, hy - e)) / (2 * e)
    normal = np.stack([-gx, -gy, np.ones_like(gx)], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    _ = idx
    return t, normal


# ------------------------------------------------------------------ scene dynamics
def _moving_shapes(scene: Scene, t_s: float) -> tuple[list[Box], list[Cylinder]]:
    boxes: list[Box] = []
    cyls: list[Cylinder] = []
    for i, m in enumerate(scene.moving):
        yaw = float(m["yaw"])
        dist = float(m["speed"]) * t_s
        x = float(m["x"]) + dist * math.cos(math.radians(yaw))
        y = float(m["y"]) + dist * math.sin(math.radians(yaw))
        kind = str(m["kind"])
        if kind == "ped" or kind == "worker":
            cyls.append(Cylinder(x, y, 0.28, 0.0, 1.75, 0.3))
        elif kind == "bus":
            boxes.append(Box(x - 6.0, y - 1.25, x + 6.0, y + 1.25, 0.3, 3.2, 0.6, yaw, "bus"))
        elif kind == "truck":
            boxes.append(Box(x - 4.5, y - 1.25, x + 4.5, y + 1.25, 0.4, 3.8, 0.6, yaw, "truck"))
        elif kind == "forklift":
            boxes.append(Box(x - 1.3, y - 0.8, x + 1.3, y + 0.8, 0.1, 2.3, 0.7, yaw, "forklift"))
        else:
            boxes.append(Box(x - 2.25, y - 0.95, x + 2.25, y + 0.95, 0.25, 1.5, 0.65, yaw, "car"))
            boxes.append(
                Box(x - 1.1, y - 0.85, x + 0.9, y + 0.85, 1.5, 1.95, 0.35, yaw, "cabin")
            )
        _ = i
    return boxes, cyls


def beam_elevations(scene: Scene, beams: int) -> np.ndarray:
    return np.radians(np.linspace(scene.fov_down_deg, scene.fov_up_deg, beams))


def ray_directions(scene: Scene, beams: int, az_steps: int, yaw: float, sweep: float = 1.0) -> np.ndarray:
    el = beam_elevations(scene, beams)
    n_az = max(1, round(az_steps * sweep))
    az = yaw + np.linspace(0.0, 2.0 * np.pi, az_steps, endpoint=False)[:n_az]
    ee, aa = np.meshgrid(el, az, indexing="ij")
    ee, aa = ee.ravel(), aa.ravel()
    return np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], 1)


def cast_rays(
    scene: Scene, origin: np.ndarray, dirs: np.ndarray, t_s: float, max_range: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast rays against all scene primitives. Returns (t, cos_incidence, reflectivity)."""
    n = len(dirs)
    best = np.full(n, np.inf)
    cos_inc = np.zeros(n)
    refl = np.zeros(n)

    def consider(t: np.ndarray, nrm: np.ndarray, r: float) -> None:
        upd = t < best
        if not upd.any():
            return
        ci = np.abs(np.einsum("ij,ij->i", dirs, nrm))
        best[upd] = t[upd]
        cos_inc[upd] = ci[upd]
        refl[upd] = r

    def consider_arr(t: np.ndarray, nrm: np.ndarray, r: np.ndarray) -> None:
        upd = t < best
        if not upd.any():
            return
        ci = np.abs(np.einsum("ij,ij->i", dirs, nrm))
        best[upd] = t[upd]
        cos_inc[upd] = ci[upd]
        refl[upd] = r[upd]

    tg, ng = ray_ground(origin, dirs, scene, max_range)
    consider(tg, ng, scene.ground_reflectivity)
    mboxes, mcyls = _moving_shapes(scene, t_s)
    mars = scene.ground == "mars"
    for box in [*scene.boxes, *mboxes]:
        zb = float(terrain_height(scene, np.array(cx_of(box)), np.array(cy_of(box)))) if mars else 0.0
        t, nrm = ray_box(origin, dirs, box, zb)
        consider(t, nrm, box.reflectivity)
    for cyl in [*scene.cylinders, *mcyls]:
        zb = float(terrain_height(scene, np.array(cyl.cx), np.array(cyl.cy))) if mars else 0.0
        t, nrm = ray_cylinder(origin, dirs, cyl, zb)
        consider(t, nrm, cyl.reflectivity)
    for bore in scene.bores:
        t, nrm = ray_bore(origin, dirs, bore)
        consider(t, nrm, bore.reflectivity)
    valid = (best >= scene.min_range_m) & (best <= max_range)
    best = np.where(valid, best, np.inf)
    return best, cos_inc, refl


# ------------------------------------------------------------------ occupancy grid
class OccupancyGrid:
    """2D log-odds occupancy grid with Bresenham ray tracing."""

    def __init__(self, bounds: tuple[float, float, float, float], res: float) -> None:
        self.bounds = bounds
        self.res = res
        x0, x1, y0, y1 = bounds
        self.nx = max(1, math.ceil((x1 - x0) / res))
        self.ny = max(1, math.ceil((y1 - y0) / res))
        self.logodds = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.hits = np.zeros((self.ny, self.nx), dtype=np.int32)

    def to_cell(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, _, y0, _ = self.bounds
        cx = np.floor((np.asarray(x) - x0) / self.res).astype(int)
        cy = np.floor((np.asarray(y) - y0) / self.res).astype(int)
        cx, cy = np.clip(cx, 0, self.nx - 1), np.clip(cy, 0, self.ny - 1)
        return cx, cy

    def insert_scan(
        self,
        ox: float,
        oy: float,
        hx: np.ndarray,
        hy: np.ndarray,
        occupied: np.ndarray,
    ) -> None:
        """Trace rays from (ox, oy) to endpoints; free along the ray, occupied at obstacle hits."""
        sx, sy = self.to_cell(np.array(ox), np.array(oy))
        ex, ey = self.to_cell(hx, hy)
        free_dx: list[np.ndarray] = []
        free_dy: list[np.ndarray] = []
        for x1, y1 in zip(ex.tolist(), ey.tolist(), strict=True):
            cells = bresenham(int(sx), int(sy), x1, y1)
            if len(cells) > 1:
                arr = np.asarray(cells[:-1])
                free_dx.append(arr[:, 0])
                free_dy.append(arr[:, 1])
        if free_dx:
            fx = np.concatenate(free_dx)
            fy = np.concatenate(free_dy)
            ok = (fx >= 0) & (fx < self.nx) & (fy >= 0) & (fy < self.ny)
            np.add.at(self.logodds, (fy[ok], fx[ok]), L_FREE)
        ok = (ex >= 0) & (ex < self.nx) & (ey >= 0) & (ey < self.ny)
        occ = ok & occupied
        np.add.at(self.logodds, (ey[occ], ex[occ]), L_OCC)
        np.add.at(self.hits, (ey[occ], ex[occ]), 1)
        fre = ok & ~occupied
        np.add.at(self.logodds, (ey[fre], ex[fre]), L_FREE)
        np.clip(self.logodds, -L_CLIP, L_CLIP, out=self.logodds)

    @property
    def occupied_mask(self) -> np.ndarray:
        return (self.hits >= 2) & (self.logodds > -2.5)

    @property
    def free_mask(self) -> np.ndarray:
        return self.logodds < -0.3

    def coverage(self) -> float:
        known = self.occupied_mask | self.free_mask
        return float(known.mean() * 100.0)


def bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Integer Bresenham line from (x0, y0) to (x1, y1), inclusive."""
    cells = []
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
    return cells


# ------------------------------------------------------------------ ICP & drift
def icp_2d(
    src: np.ndarray, dst: np.ndarray, iters: int = 12
) -> tuple[np.ndarray, np.ndarray, float]:
    """Point-to-point ICP in 2D. Returns (R, t, rmse)."""
    r_acc = np.eye(2)
    t_acc = np.zeros(2)
    cur = src.copy()
    rmse = float("inf")
    if len(src) == 0 or len(dst) == 0:
        return r_acc, t_acc, 0.0
    for _ in range(iters):
        d2 = ((cur[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        nn = d2.argmin(axis=1)
        keep = d2[np.arange(len(cur)), nn] < 1.0
        if keep.sum() < 3:
            keep = np.ones(len(cur), dtype=bool)
        a, b = cur[keep], dst[nn[keep]]
        ca, cb = a.mean(0), b.mean(0)
        h = (a - ca).T @ (b - cb)
        u, _, vt = np.linalg.svd(h)
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = vt.T @ u.T
        t = cb - r @ ca
        cur = cur @ r.T + t
        r_acc = r @ r_acc
        t_acc = r @ t_acc + t
        rmse = float(np.sqrt(np.mean(((cur[keep] - b) ** 2).sum(-1))))
    return r_acc, t_acc, rmse


def _apply_pose(pts: np.ndarray, pose: Pose) -> np.ndarray:
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    out = pts.copy()
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1] + pose.x
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1] + pose.y
    out[:, 2] = pts[:, 2] + pose.z
    return out


# ------------------------------------------------------------------ simulation
def _resolve(scene: Scene, ov: Overrides | None) -> tuple[int, float, float, float, int, str]:
    ov = ov or Overrides()
    beams = scene.beams if ov.beams is None else int(np.clip(ov.beams, 4, 256))
    max_range = scene.max_range_m if ov.max_range_m is None else float(np.clip(ov.max_range_m, 3.0, 300.0))
    noise = scene.noise_sigma_m if ov.noise_cm is None else max(0.0, ov.noise_cm / 100.0)
    yaw = 0.0 if ov.yaw_deg is None else math.radians(ov.yaw_deg)
    steps = scene.azimuth_steps if ov.azimuth_steps is None else int(ov.azimuth_steps)
    mode = ov.color_mode if ov.color_mode in COLOR_MODES else "height"
    return beams, max_range, noise, yaw, steps, mode


def simulate(
    preset_id: str,
    overrides: Overrides | None = None,
    seed: int = 11,
    max_poses: int | None = None,
    sweep: float = 1.0,
    pose_stride: int = 1,
) -> ScanResult:
    """Simulate a multi-pose LiDAR survey and build the log-odds occupancy map."""
    scene = get_preset(preset_id)
    beams, max_range, noise, yaw_off, steps, mode = _resolve(scene, overrides)
    rng = np.random.default_rng(seed)
    traj = scene.trajectory[::pose_stride]
    if max_poses is not None:
        traj = traj[:max_poses]
    dt = 1.0 / scene.scan_rate_hz * pose_stride

    poses_true = [
        Pose(x, y, float(terrain_height(scene, np.array(x), np.array(y))), math.radians(h) + yaw_off)
        for x, y, h in traj
    ]
    # odometry with accumulating drift
    poses_odom: list[Pose] = []
    drift_xy = np.zeros(2)
    drift_yaw = 0.0
    prev = poses_true[0]
    for i, p in enumerate(poses_true):
        if i > 0:
            step = math.hypot(p.x - prev.x, p.y - prev.y)
            drift_xy += rng.normal(0, scene.drift_per_m, 2) * step + np.array(
                [scene.drift_per_m * 0.35 * step, -scene.drift_per_m * 0.2 * step]
            )
            drift_yaw += math.radians(scene.yaw_drift_deg_per_m) * step * (1.0 + rng.normal(0, 0.3))
        poses_odom.append(Pose(p.x + drift_xy[0], p.y + drift_xy[1], p.z, p.yaw + drift_yaw))
        prev = p
    # loop closure: if the trajectory returns near its start, distribute the correction
    closed = len(traj) > 3 and math.hypot(traj[-1][0] - traj[0][0], traj[-1][1] - traj[0][1]) < 6.0
    n = len(poses_true)
    poses_corr: list[Pose] = []
    end_err = np.array([poses_odom[-1].x - poses_true[-1].x, poses_odom[-1].y - poses_true[-1].y])
    end_yaw_err = poses_odom[-1].yaw - poses_true[-1].yaw
    for i, po in enumerate(poses_odom):
        if closed:
            f = i / max(1, n - 1)
            poses_corr.append(
                Pose(po.x - f * end_err[0], po.y - f * end_err[1], po.z, po.yaw - f * end_yaw_err)
            )
        else:
            poses_corr.append(po)

    grid = OccupancyGrid(scene.map_bounds, scene.map_resolution_m)
    all_pts, all_int, all_rng, all_idx = [], [], [], []
    rays_total = 0
    scans_local: list[np.ndarray] = []
    for i, (pt, pc) in enumerate(zip(poses_true, poses_corr, strict=True)):
        origin = np.array([pt.x, pt.y, pt.z + scene.sensor_height_m])
        dirs = ray_directions(scene, beams, steps, pt.yaw, sweep)
        rays_total += len(dirs)
        t, ci, refl = cast_rays(scene, origin, dirs, i * dt, max_range)
        hit = np.isfinite(t)
        drop = rng.random(len(dirs)) < scene.dropout
        gauss = rng.normal(0.0, 1.0, len(dirs))
        meas = t + noise * gauss if noise > 0 else t.copy()
        keep = hit & ~drop
        local = dirs[keep] * meas[keep, None]
        inten = np.clip(refl[keep] * (0.25 + 0.75 * ci[keep]), 0.0, 1.0)
        world = _apply_pose(local, pt)
        all_pts.append(world)
        all_int.append(inten)
        all_rng.append(meas[keep])
        all_idx.append(np.full(keep.sum(), i))
        scans_local.append(local)

        # occupancy insertion using the SLAM-estimated pose
        # subsample for speed on dense scans; only returning rays are traced
        stride = max(1, len(dirs) // 2500)
        sel = np.nonzero(hit)[0][::stride]
        ends_local = dirs[sel] * t[sel][:, None]
        ends_world = _apply_pose(ends_local, pc)
        ground_z = terrain_height(scene, ends_world[:, 0], ends_world[:, 1])
        # returns clearly above the local ground are obstacle hits; ground returns are free
        occ_end = ends_world[:, 2] > ground_z + 0.3
        grid.insert_scan(pc.x, pc.y, ends_world[:, 0], ends_world[:, 1], occ_end)

    points = np.concatenate(all_pts) if all_pts else np.zeros((0, 3))
    intensity = np.concatenate(all_int) if all_int else np.zeros(0)
    ranges = np.concatenate(all_rng) if all_rng else np.zeros(0)
    pose_index = np.concatenate(all_idx) if all_idx else np.zeros(0, dtype=int)

    # ICP between consecutive scans (in odometry frame) -> alignment rmse
    icp_rmse = []
    for a, b in itertools.pairwise(scans_local):
        sa = a[:: max(1, len(a) // 250), :2]
        sb = b[:: max(1, len(b) // 250), :2]
        if len(sa) and len(sb):
            icp_rmse.append(icp_2d(sa, sb, iters=6)[2])
    drift = [
        math.hypot(po.x - pt.x, po.y - pt.y) for po, pt in zip(poses_odom, poses_true, strict=True)
    ]
    loop_before = float(drift[-1]) if closed else 0.0
    loop_after = (
        float(math.hypot(poses_corr[-1].x - poses_true[-1].x, poses_corr[-1].y - poses_true[-1].y))
        if closed
        else 0.0
    )
    hits = len(points)
    tele = {
        "preset": preset_id,
        "title": scene.title,
        "beams": beams,
        "azimuth_steps": steps,
        "poses": n,
        "rays_total": int(rays_total),
        "total_points": int(hits),
        "hit_rate_pct": round(100.0 * hits / max(1, rays_total), 2),
        "mean_range_m": round(float(ranges.mean()) if hits else 0.0, 3),
        "max_range_m": max_range,
        "noise_sigma_cm": round(noise * 100.0, 3),
        "occupied_cells": int(grid.occupied_mask.sum()),
        "free_cells": int(grid.free_mask.sum()),
        "map_coverage_pct": round(grid.coverage(), 2),
        "scan_rate_hz": scene.scan_rate_hz,
        "odometry_drift_final_m": round(float(drift[-1]), 4),
        "odometry_drift_max_m": round(float(max(drift)), 4),
        "loop_closed": bool(closed),
        "loop_closure_error_before_m": round(loop_before, 4),
        "loop_closure_error_after_m": round(loop_after, 4),
        "icp_mean_rmse_m": round(float(np.mean(icp_rmse)) if icp_rmse else 0.0, 4),
        "color_mode": mode,
    }
    return ScanResult(
        preset_id=preset_id,
        scene=scene,
        beams=beams,
        max_range_m=max_range,
        noise_sigma_m=noise,
        color_mode=mode,
        points=points,
        intensity=intensity,
        ranges=ranges,
        pose_index=pose_index,
        rays_total=rays_total,
        poses_true=poses_true,
        poses_odom=poses_odom,
        poses_corrected=poses_corr,
        grid_logodds=grid.logodds,
        grid_hits=grid.hits,
        grid_bounds=scene.map_bounds,
        grid_res=scene.map_resolution_m,
        telemetry=tele,
    )


def single_scan(preset_id: str, overrides: Overrides | None = None, seed: int = 11) -> ScanResult:
    """Simulate only the first pose (used for fast interactive previews)."""
    return simulate(preset_id, overrides, seed=seed, max_poses=1)


def telemetry(preset_id: str, overrides: Overrides | None = None) -> dict:
    return simulate(preset_id, overrides).telemetry


# ------------------------------------------------------------------ export
def point_colors(result: ScanResult, mode: str | None = None) -> np.ndarray:
    """Map points to RGB (0-255) with a turbo-like rainbow by height, intensity or range."""
    mode = mode or result.color_mode
    p = result.points
    if len(p) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    if mode == "intensity":
        v = result.intensity
        v = (v - v.min()) / max(1e-9, v.max() - v.min())
    elif mode == "range":
        v = result.ranges / max(1e-9, result.max_range_m)
    else:
        z = p[:, 2]
        lo, hi = np.percentile(z, 1), np.percentile(z, 99.5)
        v = (z - lo) / max(1e-9, hi - lo)
    return (turbo(np.clip(v, 0, 1)) * 255).astype(np.uint8)


_TURBO = np.array(
    [
        [0.19, 0.07, 0.23],
        [0.27, 0.24, 0.76],
        [0.16, 0.50, 0.98],
        [0.10, 0.75, 0.81],
        [0.25, 0.91, 0.49],
        [0.64, 0.99, 0.24],
        [0.93, 0.85, 0.20],
        [0.99, 0.56, 0.15],
        [0.91, 0.25, 0.09],
        [0.48, 0.02, 0.01],
    ]
)


def turbo(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(v, dtype=float), 0, 1) * (len(_TURBO) - 1)
    i = np.minimum(v.astype(int), len(_TURBO) - 2)
    f = (v - i)[..., None]
    return _TURBO[i] * (1 - f) + _TURBO[i + 1] * f


def ply_text(result: ScanResult, mode: str | None = None) -> str:
    cols = point_colors(result, mode)
    lines = [
        "ply",
        "format ascii 1.0",
        f"comment lidarscan {result.preset_id} point cloud",
        f"element vertex {len(result.points)}",
        "property float x",
        "property float y",
        "property float z",
        "property float intensity",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    for (x, y, z), it, (r, g, b) in zip(result.points, result.intensity, cols, strict=True):
        lines.append(f"{x:.4f} {y:.4f} {z:.4f} {it:.4f} {r} {g} {b}")
    return "\n".join(lines) + "\n"


def xyz_text(result: ScanResult) -> str:
    return "".join(
        f"{x:.4f} {y:.4f} {z:.4f} {it:.4f}\n"
        for (x, y, z), it in zip(result.points, result.intensity, strict=True)
    )


def export_cloud(result: ScanResult, path: str | Path, fmt: str | None = None) -> Path:
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".") or "ply").lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "xyz":
        path.write_text(xyz_text(result))
    elif fmt == "json":
        path.write_text(json.dumps(result.telemetry, indent=2))
    else:
        path.write_text(ply_text(result))
    return path


def with_color(ov: Overrides | None, mode: str) -> Overrides:
    ov = ov or Overrides()
    return replace(ov, color_mode=mode)
