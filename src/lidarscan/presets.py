"""Declarative table of six iconic robotics & autonomy LiDAR scenes."""

from __future__ import annotations

from dataclasses import dataclass, field

MAT_BUILDING = 0.45
MAT_VEHICLE = 0.65
MAT_PEDESTRIAN = 0.3
MAT_GROUND = 0.22
MAT_METAL = 0.8
MAT_WOOD = 0.5
MAT_ROCK = 0.35
MAT_CONCRETE = 0.4


@dataclass(frozen=True)
class Box:
    """Axis-aligned (optionally yaw-rotated about its centre) box, base at z0."""

    x0: float
    y0: float
    x1: float
    y1: float
    z0: float
    z1: float
    reflectivity: float = 0.5
    yaw_deg: float = 0.0
    kind: str = "box"


@dataclass(frozen=True)
class Cylinder:
    """Vertical cylinder."""

    cx: float
    cy: float
    radius: float
    z0: float
    z1: float
    reflectivity: float = 0.5
    kind: str = "cylinder"


@dataclass(frozen=True)
class Bore:
    """Horizontal cylindrical bore along +x with axis at (y=cy, z=cz)."""

    cy: float
    cz: float
    radius: float
    x0: float
    x1: float
    reflectivity: float = MAT_CONCRETE
    kind: str = "bore"


@dataclass
class Scene:
    preset_id: str
    title: str
    subtitle: str
    badge: str
    beams: int
    azimuth_steps: int
    max_range_m: float
    min_range_m: float
    fov_up_deg: float
    fov_down_deg: float
    sensor_height_m: float
    noise_sigma_m: float
    dropout: float
    scan_rate_hz: float
    ground: str
    ground_reflectivity: float
    map_bounds: tuple[float, float, float, float]
    map_resolution_m: float
    view_azimuth_deg: float
    view_elevation_deg: float
    terrain_params: dict[str, float] = field(default_factory=dict)
    boxes: list[Box] = field(default_factory=list)
    cylinders: list[Cylinder] = field(default_factory=list)
    bores: list[Bore] = field(default_factory=list)
    trajectory: list[tuple[float, float, float]] = field(default_factory=list)
    moving: list[dict[str, float | str]] = field(default_factory=list)
    drift_per_m: float = 0.012
    yaw_drift_deg_per_m: float = 0.08
    accent_rgb: tuple[int, int, int] = (80, 225, 255)
    ego_kind: str = "car"


def _car(cx: float, cy: float, yaw: float, refl: float = MAT_VEHICLE, length: float = 4.5) -> Box:
    return Box(cx - length / 2, cy - 0.95, cx + length / 2, cy + 0.95, 0.25, 1.55, refl, yaw, "car")


def _urban() -> Scene:
    s = Scene(
        preset_id="urban-intersection",
        title="Urban Intersection",
        subtitle="64-beam roof LiDAR at a 4-way city crossing",
        badge="64-BEAM ROOF",
        beams=64,
        azimuth_steps=720,
        max_range_m=70.0,
        min_range_m=0.9,
        fov_up_deg=6.0,
        fov_down_deg=-24.8,
        sensor_height_m=2.0,
        noise_sigma_m=0.02,
        dropout=0.01,
        scan_rate_hz=10.0,
        ground="flat",
        ground_reflectivity=MAT_GROUND,
        map_bounds=(-45.0, 45.0, -45.0, 45.0),
        map_resolution_m=0.35,
        view_azimuth_deg=-55.0,
        view_elevation_deg=32.0,
        accent_rgb=(80, 225, 255),
    )
    # corner buildings
    s.boxes += [
        Box(11, 11, 42, 30, 0, 24, MAT_BUILDING),
        Box(11, 32, 26, 44, 0, 15, MAT_BUILDING),
        Box(-42, 11, -11, 36, 0, 31, MAT_BUILDING),
        Box(-34, 37, -11, 44, 0, 18, MAT_BUILDING),
        Box(11, -40, 40, -11, 0, 20, MAT_BUILDING),
        Box(-42, -36, -11, -11, 0, 27, MAT_BUILDING),
        Box(-24, -44, -11, -36, 0, 12, MAT_BUILDING),
        # parked cars along curbs
        _car(20, 9.2, 0, 0.55),
        _car(27, 9.2, 0, 0.55),
        _car(34, 9.2, 0, 0.55),
        _car(-22, -9.2, 180, 0.55),
        _car(-29, -9.2, 180, 0.55),
        _car(9.2, -20, 90, 0.55),
        _car(9.2, -27, 90, 0.55),
        _car(-9.2, 22, 90, 0.55),
        _car(-9.2, 29, 90, 0.55),
    ]
    s.moving += [
        {"kind": "car", "x": -30.0, "y": -3.3, "yaw": 0.0, "speed": 9.0},
        {"kind": "car", "x": 34.0, "y": 3.3, "yaw": 180.0, "speed": 8.0},
        {"kind": "car", "x": 3.3, "y": -34.0, "yaw": 90.0, "speed": 7.0},
        {"kind": "bus", "x": -3.3, "y": 40.0, "yaw": -90.0, "speed": 6.0},
        {"kind": "ped", "x": -12.0, "y": 10.8, "yaw": 0.0, "speed": 1.3},
        {"kind": "ped", "x": 10.8, "y": -6.0, "yaw": 90.0, "speed": 1.2},
        {"kind": "ped", "x": 12.0, "y": -10.8, "yaw": 180.0, "speed": 1.4},
        {"kind": "ped", "x": -10.8, "y": 4.0, "yaw": -90.0, "speed": 1.1},
        {"kind": "ped", "x": 6.0, "y": 10.8, "yaw": 0.0, "speed": 1.0},
    ]
    # lamp posts + traffic lights at corners
    for px, py in ((10.2, 10.2), (-10.2, 10.2), (10.2, -10.2), (-10.2, -10.2)):
        s.cylinders.append(Cylinder(px, py, 0.12, 0.0, 6.0, MAT_METAL))
    for px, py in ((24.0, -10.3), (-38.0, 10.3), (10.3, 26.0), (-10.3, -30.0)):
        s.cylinders.append(Cylinder(px, py, 0.12, 0.0, 7.5, MAT_METAL))
    s.trajectory = [(-36.0 + 4.0 * i, -3.3, 0.0) for i in range(19)]
    return s


def _warehouse() -> Scene:
    s = Scene(
        preset_id="warehouse-aisles",
        title="Warehouse Aisles",
        subtitle="32-beam AMR robot in pallet-rack corridors",
        badge="32-BEAM AMR",
        beams=32,
        azimuth_steps=720,
        max_range_m=30.0,
        min_range_m=0.3,
        fov_up_deg=10.7,
        fov_down_deg=-30.7,
        sensor_height_m=0.55,
        noise_sigma_m=0.015,
        dropout=0.015,
        scan_rate_hz=15.0,
        ground="flat",
        ground_reflectivity=0.3,
        map_bounds=(-24.0, 24.0, -17.0, 17.0),
        map_resolution_m=0.15,
        view_azimuth_deg=-60.0,
        view_elevation_deg=38.0,
        accent_rgb=(255, 186, 80),
        ego_kind="amr",
    )
    # outer walls
    s.boxes += [
        Box(-24, 16.4, 24, 17, 0, 8, MAT_CONCRETE),
        Box(-24, -17, 24, -16.4, 0, 8, MAT_CONCRETE),
        Box(-24, -17, -23.4, 17, 0, 8, MAT_CONCRETE),
        Box(23.4, -17, 24, 17, 0, 8, MAT_CONCRETE),
    ]
    # pallet racks: double rows separated by narrow aisles
    for yc in (-12.0, -7.5, 7.5, 12.0):
        for x0 in range(-20, 20, 10):
            s.boxes.append(Box(x0, yc - 1.1, x0 + 8.6, yc + 1.1, 0.0, 6.5, 0.42))
            # pallets / boxes on rack faces
            for k in range(4):
                px = x0 + 0.4 + k * 2.1
                s.boxes.append(Box(px, yc - 1.25, px + 1.6, yc + 1.25, 0.1, 1.4, MAT_WOOD))
    # pillars
    for px in (-18.0, -6.0, 6.0, 18.0):
        for py in (-3.0, 3.0):
            s.cylinders.append(Cylinder(px, py, 0.3, 0.0, 8.0, MAT_CONCRETE))
    # forklifts
    s.boxes += [
        Box(2.0, -11.2, 4.6, -9.6, 0.1, 2.3, 0.7, 0.0, "forklift"),
        Box(-11.0, 9.6, -8.4, 11.2, 0.1, 2.3, 0.7, 0.0, "forklift"),
    ]
    s.moving += [
        {"kind": "forklift", "x": 12.0, "y": 0.0, "yaw": 180.0, "speed": 1.5},
    ]
    s.trajectory = [(-21.0 + 2.0 * i, -3.0, 0.0) for i in range(11)]
    s.trajectory += [(-1.0, -3.0 + 1.0 * i, 90.0) for i in range(1, 7)]
    s.trajectory += [(-1.0 + 2.0 * i, 3.0, 0.0) for i in range(1, 11)]
    return s


def _mars() -> Scene:
    s = Scene(
        preset_id="mars-crater-rover",
        title="Mars Crater Rover",
        subtitle="64-beam planetary rover scanning a crater rim & boulder field",
        badge="64-BEAM ROVER",
        beams=64,
        azimuth_steps=600,
        max_range_m=90.0,
        min_range_m=1.0,
        fov_up_deg=12.0,
        fov_down_deg=-28.0,
        sensor_height_m=1.9,
        noise_sigma_m=0.03,
        dropout=0.03,
        scan_rate_hz=10.0,
        ground="mars",
        ground_reflectivity=MAT_ROCK,
        map_bounds=(-45.0, 45.0, -45.0, 45.0),
        map_resolution_m=0.5,
        view_azimuth_deg=-50.0,
        view_elevation_deg=30.0,
        terrain_params={
            "cx": 12.0,
            "cy": 14.0,
            "rim_r": 24.0,
            "depth": 7.0,
            "rim_h": 2.4,
            "rough": 0.35,
        },
        accent_rgb=(255, 140, 90),
        ego_kind="rover",
    )
    rng_pts = [
        (-30, -20, 1.6),
        (-22, -30, 1.1),
        (-34, -6, 2.2),
        (-18, -12, 0.8),
        (-8, -30, 1.4),
        (4, -34, 1.9),
        (20, -30, 1.2),
        (32, -22, 2.4),
        (36, -8, 1.3),
        (-36, 12, 1.7),
        (-28, 26, 1.0),
        (-14, 36, 2.0),
        (34, 12, 1.5),
        (30, 34, 1.8),
        (10, 38, 1.1),
        (-4, -18, 0.7),
        (22, -14, 0.9),
        (-26, 2, 1.3),
        (38, 24, 1.0),
        (-38, -30, 0.9),
    ]
    for bx, by, br in rng_pts:
        s.cylinders.append(Cylinder(bx, by, br, -3.0, br * 0.9, MAT_ROCK))
        if br > 1.5:
            s.boxes.append(Box(bx - br * 0.5, by + br * 0.3, bx + br * 0.6, by + br * 1.1, -3, br * 0.5, MAT_ROCK, 30))
    # lander: deck + body + legs
    lx, ly = -16.0, 14.0
    s.boxes.append(Box(lx - 2.2, ly - 2.2, lx + 2.2, ly + 2.2, 1.2, 1.6, 0.75, 15, "lander"))
    s.boxes.append(Box(lx - 1.3, ly - 1.3, lx + 1.3, ly + 1.3, 1.6, 3.4, 0.8, 15, "lander"))
    s.cylinders.append(Cylinder(lx + 0.9, ly - 0.6, 0.35, 3.4, 4.6, 0.8))
    for dx, dy in ((-2.6, -2.6), (2.6, -2.6), (-2.6, 2.6), (2.6, 2.6)):
        s.cylinders.append(Cylinder(lx + dx, ly + dy, 0.18, 0.0, 1.4, 0.7))
    s.trajectory = [
        (-38.0 + 2.0 * i, -34.0 + 1.3 * i, 33.0) for i in range(20)
    ]
    return s


def _highway() -> Scene:
    s = Scene(
        preset_id="highway-multi-lane",
        title="Highway Multi-Lane",
        subtitle="128-beam long-range (120 m) highway LiDAR with gantry",
        badge="128-BEAM 120 m",
        beams=128,
        azimuth_steps=720,
        max_range_m=120.0,
        min_range_m=1.0,
        fov_up_deg=4.0,
        fov_down_deg=-18.0,
        sensor_height_m=1.8,
        noise_sigma_m=0.025,
        dropout=0.02,
        scan_rate_hz=10.0,
        ground="flat",
        ground_reflectivity=0.2,
        map_bounds=(-20.0, 120.0, -30.0, 30.0),
        map_resolution_m=0.5,
        view_azimuth_deg=-70.0,
        view_elevation_deg=26.0,
        accent_rgb=(120, 255, 170),
    )
    # guardrails left/right + median barrier
    for y0, y1 in ((-14.6, -14.2), (14.2, 14.6)):
        s.boxes.append(Box(-20, y0, 120, y1, 0.4, 0.85, MAT_METAL, 0, "guardrail"))
        for px in range(-18, 120, 4):
            s.cylinders.append(Cylinder(px, (y0 + y1) / 2, 0.08, 0.0, 0.8, MAT_METAL))
    # overhead gantry at x = 55
    s.boxes.append(Box(54.4, -15.5, 55.6, 15.5, 6.2, 7.0, MAT_METAL, 0, "gantry"))
    s.boxes += [
        Box(54.2, -15.8, 55.8, -14.8, 0, 7.0, MAT_METAL),
        Box(54.2, 14.8, 55.8, 15.8, 0, 7.0, MAT_METAL),
    ]
    for yc in (-9.0, -3.0, 3.0, 9.0):
        s.boxes.append(Box(54.0, yc - 1.6, 54.4, yc + 1.6, 4.6, 6.2, 0.7, 0, "sign"))
    # distant treeline / embankment blocks
    for px in range(-16, 120, 9):
        s.cylinders.append(Cylinder(px, -19.5, 1.8, 0.0, 7.0 + (px % 3), 0.3))
        s.cylinders.append(Cylinder(px + 4, 19.5, 1.6, 0.0, 6.0 + (px % 4) * 0.5, 0.3))
    lanes = (-10.5, -7.0, -3.5, 0.0, 3.5, 7.0, 10.5)
    traffic = [
        (18, 0), (30, 2), (26, 5), (44, 1), (48, 3), (62, 6), (70, 0), (76, 4),
        (88, 2), (95, 5), (104, 1), (110, 3), (-12, 6),
    ]
    for i, (x, li) in enumerate(traffic):
        kind = "truck" if i % 5 == 3 else "car"
        s.moving.append(
            {"kind": kind, "x": float(x), "y": lanes[li], "yaw": 0.0, "speed": 22.0 + li}
        )
    s.trajectory = [(-6.0 + 4.5 * i, -3.5, 0.0) for i in range(11)]
    return s


def _office() -> Scene:
    s = Scene(
        preset_id="indoor-office-slam",
        title="Indoor Office SLAM",
        subtitle="16-beam multi-pose trajectory building a log-odds floorplan",
        badge="16-BEAM SLAM",
        beams=16,
        azimuth_steps=720,
        max_range_m=20.0,
        min_range_m=0.2,
        fov_up_deg=15.0,
        fov_down_deg=-15.0,
        sensor_height_m=0.6,
        noise_sigma_m=0.012,
        dropout=0.01,
        scan_rate_hz=20.0,
        ground="flat",
        ground_reflectivity=0.35,
        map_bounds=(-1.5, 25.5, -1.5, 17.5),
        map_resolution_m=0.1,
        view_azimuth_deg=-60.0,
        view_elevation_deg=48.0,
        accent_rgb=(190, 140, 255),
        ego_kind="amr",
        drift_per_m=0.02,
        yaw_drift_deg_per_m=0.25,
    )
    w = 0.2
    h = 3.0
    # outer walls
    s.boxes += [
        Box(0, 0, 24, w, 0, h, 0.6),
        Box(0, 16 - w, 24, 16, 0, h, 0.6),
        Box(0, 0, w, 16, 0, h, 0.6),
        Box(24 - w, 0, 24, 16, 0, h, 0.6),
    ]
    # horizontal corridor walls y=6 and y=10 with doorways
    for yw in (6.0, 10.0):
        doors = [(3.0, 4.4), (10.5, 11.9), (18.0, 19.4)]
        xs = 0.0
        for a, b in doors:
            s.boxes.append(Box(xs, yw - w / 2, a, yw + w / 2, 0, h, 0.6))
            xs = b
        s.boxes.append(Box(xs, yw - w / 2, 24, yw + w / 2, 0, h, 0.6))
    # vertical partitions in lower and upper rooms
    for xw in (8.0, 16.0):
        s.boxes.append(Box(xw - w / 2, 0, xw + w / 2, 2.4, 0, h, 0.6))
        s.boxes.append(Box(xw - w / 2, 3.8, xw + w / 2, 6.0, 0, h, 0.6))
        s.boxes.append(Box(xw - w / 2, 10.0, xw + w / 2, 12.2, 0, h, 0.6))
        s.boxes.append(Box(xw - w / 2, 13.6, xw + w / 2, 16.0, 0, h, 0.6))
    # desks with monitors
    for rx0 in (1.0, 9.0, 17.0):
        for dy in (0.0, 10.6):
            for k in range(2):
                dx = rx0 + 0.6 + k * 3.0
                s.boxes.append(Box(dx, 1.0 + dy, dx + 1.8, 1.9 + dy, 0, 0.75, MAT_WOOD, 0, "desk"))
                s.boxes.append(Box(dx + 0.6, 1.35 + dy, dx + 1.2, 1.45 + dy, 0.75, 1.15, 0.4, 0, "monitor"))
                s.boxes.append(Box(dx, 3.6 + dy, dx + 1.8, 4.5 + dy, 0, 0.75, MAT_WOOD, 0, "desk"))
                s.boxes.append(Box(dx + 0.6, 4.05 + dy, dx + 1.2, 4.15 + dy, 0.75, 1.15, 0.4, 0, "monitor"))
    # corridor furniture: plant pots + bench
    for px in (6.5, 14.5, 21.5):
        s.cylinders.append(Cylinder(px, 6.6, 0.35, 0.0, 1.3, 0.3))
    s.boxes.append(Box(12.0, 9.2, 14.0, 9.7, 0, 0.5, MAT_WOOD))
    # loop trajectory through corridor and rooms
    traj: list[tuple[float, float, float]] = []
    traj += [(2.0 + 1.5 * i, 8.0, 0.0) for i in range(13)]
    traj += [(21.0, 8.0 + 0.8 * i, 90.0) for i in range(1, 6)]
    traj += [(21.0 - 1.5 * i, 12.0, 180.0) for i in range(1, 13)]
    traj += [(3.0, 12.0 - 0.8 * i, -90.0) for i in range(1, 6)]
    s.trajectory = traj
    return s


def _tunnel() -> Scene:
    s = Scene(
        preset_id="tunnel-inspection",
        title="Tunnel Inspection",
        subtitle="32-beam autonomous drone inside an arched underground bore",
        badge="32-BEAM DRONE",
        beams=32,
        azimuth_steps=720,
        max_range_m=60.0,
        min_range_m=0.4,
        fov_up_deg=30.0,
        fov_down_deg=-30.0,
        sensor_height_m=2.6,
        noise_sigma_m=0.018,
        dropout=0.02,
        scan_rate_hz=10.0,
        ground="flat",
        ground_reflectivity=0.25,
        map_bounds=(-4.0, 64.0, -9.0, 9.0),
        map_resolution_m=0.2,
        view_azimuth_deg=-62.0,
        view_elevation_deg=24.0,
        accent_rgb=(90, 200, 255),
        ego_kind="drone",
    )
    s.bores.append(Bore(0.0, 1.2, 4.6, -10.0, 90.0, MAT_CONCRETE))
    # ribs every 6 m: slightly smaller radius rings -> modelled as boxes on walls
    for px in range(0, 66, 6):
        s.boxes.append(Box(px, -4.6, px + 0.5, -4.25, 0.0, 4.4, 0.6, 0, "rib"))
        s.boxes.append(Box(px, 4.25, px + 0.5, 4.6, 0.0, 4.4, 0.6, 0, "rib"))
    # equipment boxes and pipes along the walls
    for px in (9.0, 27.0, 45.0):
        s.boxes.append(Box(px, -4.3, px + 1.4, -3.7, 0.9, 2.1, 0.7, 0, "equipment"))
    for px in (18.0, 36.0, 54.0):
        s.boxes.append(Box(px, 3.7, px + 1.2, 4.3, 0.3, 1.2, 0.7, 0, "equipment"))
    s.boxes.append(Box(-4, -4.3, 64, -4.05, 3.6, 3.85, MAT_METAL, 0, "pipe"))
    s.boxes.append(Box(-4, 4.05, 64, 4.3, 3.6, 3.85, MAT_METAL, 0, "pipe"))
    s.moving += [{"kind": "worker", "x": 30.0, "y": -2.8, "yaw": 0.0, "speed": 0.8}]
    s.trajectory = [(0.0 + 3.5 * i, 0.0, 0.0) for i in range(15)]
    return s


PRESET_ORDER = (
    "urban-intersection",
    "warehouse-aisles",
    "mars-crater-rover",
    "highway-multi-lane",
    "indoor-office-slam",
    "tunnel-inspection",
)

PRESETS: dict[str, Scene] = {
    s.preset_id: s for s in (_urban(), _warehouse(), _mars(), _highway(), _office(), _tunnel())
}


def get_preset(preset_id: str) -> Scene:
    """Return the scene for a preset ID (raises KeyError if unknown)."""
    if preset_id not in PRESETS:
        raise KeyError(f"unknown preset {preset_id!r}; choose from {', '.join(PRESET_ORDER)}")
    return PRESETS[preset_id]


def list_presets() -> list[Scene]:
    return [PRESETS[p] for p in PRESET_ORDER]
