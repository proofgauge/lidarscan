"""Tests for lidarscan."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from lidarscan import (
    OccupancyGrid,
    Overrides,
    __version__,
    bresenham,
    get_preset,
    ply_text,
    ray_bore,
    ray_box,
    ray_cylinder,
    ray_ground,
    simulate,
)
from lidarscan.cli import main
from lidarscan.presets import PRESET_ORDER, Bore, Box, Cylinder, list_presets
from lidarscan.renderer import render_demo_gif, render_frame, render_proof_sheet
from lidarscan.studio import build_studio_html, make_handler, parse_params


def test_version_and_presets():
    assert __version__ == "1.0.0"
    assert len(PRESET_ORDER) == 6
    assert [s.preset_id for s in list_presets()] == list(PRESET_ORDER)
    with pytest.raises(KeyError):
        get_preset("nope")


def test_ray_box_exact():
    box = Box(-1, -1, 1, 1, -1, 1)
    o = np.array([-5.0, 0.0, 0.0])
    d = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    t, n = ray_box(o, d, box)
    assert t[0] == pytest.approx(4.0)
    assert np.isinf(t[1])
    assert np.isinf(t[2])
    assert np.allclose(n[0], [-1, 0, 0])
    # from above
    t, n = ray_box(np.array([0.0, 0.0, 5.0]), np.array([[0.0, 0.0, -1.0]]), box)
    assert t[0] == pytest.approx(4.0)
    assert np.allclose(n[0], [0, 0, 1])


def test_ray_box_yaw_exact():
    box = Box(-1, -2, 1, 2, 0, 3, yaw_deg=90.0)
    # rotated 90 deg: x half-extent becomes 2
    t, _ = ray_box(np.array([-5.0, 0.0, 1.0]), np.array([[1.0, 0.0, 0.0]]), box)
    assert t[0] == pytest.approx(3.0)


def test_ray_cylinder_exact():
    cyl = Cylinder(0.0, 0.0, 2.0, 0.0, 5.0)
    t, n = ray_cylinder(np.array([-5.0, 0.0, 2.0]), np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])[:1], cyl)
    assert t[0] == pytest.approx(3.0)
    assert np.allclose(n[0], [-1, 0, 0])
    # top cap
    t, n = ray_cylinder(np.array([0.5, 0.0, 9.0]), np.array([[0.0, 0.0, -1.0]]), cyl)
    assert t[0] == pytest.approx(4.0)
    assert np.allclose(n[0], [0, 0, 1])
    # misses above the cylinder
    t, _ = ray_cylinder(np.array([-5.0, 0.0, 7.0]), np.array([[1.0, 0.0, 0.0]]), cyl)
    assert np.isinf(t[0])


def test_ray_ground_and_bore_exact():
    scene = get_preset("urban-intersection")
    t, n = ray_ground(np.array([0.0, 0.0, 2.0]), np.array([[0.0, 0.0, -1.0], [0.6, 0.0, -0.8]]), scene, 100)
    assert t[0] == pytest.approx(2.0)
    assert t[1] == pytest.approx(2.5)
    assert np.allclose(n[0], [0, 0, 1])
    bore = Bore(0.0, 0.0, 4.0, -10, 10)
    t, n = ray_bore(np.array([0.0, 0.0, 0.0]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), bore)
    assert np.allclose(t, [4.0, 4.0])
    assert np.allclose(n[0], [0, -1, 0])


def test_bresenham_and_occupancy():
    cells = bresenham(0, 0, 4, 2)
    assert cells[0] == (0, 0) and cells[-1] == (4, 2) and len(cells) == 5
    g = OccupancyGrid((-5, 5, -5, 5), 0.5)
    g.insert_scan(0.0, 0.0, np.array([3.0]), np.array([0.0]), np.array([True]))
    ex, ey = (int(v) for v in g.to_cell(np.array(3.0), np.array(0.0)))
    g.insert_scan(0.0, 0.0, np.array([3.0]), np.array([0.0]), np.array([True]))
    assert g.hits[ey, ex] >= 2
    assert g.occupied_mask[ey, ex]
    mx, my = (int(v) for v in g.to_cell(np.array(1.5), np.array(0.0)))
    assert g.free_mask[my, mx]
    assert not g.occupied_mask[my, mx]
    assert g.coverage() > 0


def test_more_beams_more_points():
    a = simulate("indoor-office-slam", Overrides(beams=16), max_poses=1)
    b = simulate("indoor-office-slam", Overrides(beams=64), max_poses=1)
    assert len(b.points) > len(a.points) * 2


def test_noise_increases_range_variance():
    clean = simulate("urban-intersection", Overrides(noise_cm=0.0), max_poses=1)
    noisy = simulate("urban-intersection", Overrides(noise_cm=15.0), max_poses=1)

    assert len(noisy.ranges) == len(clean.ranges)
    diff = noisy.ranges - clean.ranges
    assert np.std(clean.ranges) >= 0
    assert 0.12 < np.std(diff) < 0.18
    assert np.std(noisy.ranges - noisy.ranges.mean()) > 0


@pytest.mark.parametrize("preset", PRESET_ORDER)
def test_all_presets(preset):
    res = simulate(preset)
    tele = res.telemetry
    assert len(res.points) > 1000
    assert 0 < tele["hit_rate_pct"] <= 100
    assert tele["occupied_cells"] > 0
    assert tele["map_coverage_pct"] > 5
    assert res.points.shape[1] == 3
    for key in ("total_points", "mean_range_m", "scan_rate_hz", "odometry_drift_final_m"):
        assert key in tele


def test_loop_closure_office():
    tele = simulate("indoor-office-slam").telemetry
    assert tele["loop_closed"]
    assert tele["loop_closure_error_before_m"] > 0
    assert tele["loop_closure_error_after_m"] < tele["loop_closure_error_before_m"]


def test_ply_and_xyz_export(tmp_path):
    res = simulate("tunnel-inspection", max_poses=2)
    text = ply_text(res)
    lines = text.splitlines()
    assert lines[0] == "ply"
    assert f"element vertex {len(res.points)}" in lines
    start = lines.index("end_header") + 1
    assert len(lines) - start == len(res.points)
    assert main(["export", "--preset", "tunnel-inspection", "--format", "xyz", "--out", str(tmp_path / "a.xyz"), "--json", str(tmp_path / "a.json")]) == 0
    assert len((tmp_path / "a.xyz").read_text().splitlines()) > 100
    assert json.loads((tmp_path / "a.json").read_text())["preset"] == "tunnel-inspection"


def test_cli_list_render_sheet(tmp_path, capsys):
    assert main(["list"]) == 0
    assert "mars-crater-rover" in capsys.readouterr().out
    out = tmp_path / "r.png"
    assert main(["render", "--preset", "warehouse-aisles", "--beams", "16", "--color", "range", "--out", str(out), "--width", "320", "--height", "180"]) == 0
    assert out.exists() and out.stat().st_size > 1000


def test_renderer_frame_and_sheet():
    img = render_frame("mars-crater-rover", width=320, height=180)
    assert img.size == (320, 180)
    sheet = render_proof_sheet(480, 300)
    assert sheet.size == (480, 300)
    assert np.asarray(img).std() > 5


def test_demo_gif(tmp_path):
    out = render_demo_gif(tmp_path / "d.gif", width=160, height=90, fps=5, seconds=1.0)
    assert out.exists()


def test_studio_html_and_params():
    html = build_studio_html()
    for label in ("Beams", "Max Range", "Noise", "Color Mode", "Yaw Angle", "PLY"):
        assert label in html
    preset, phase, ov = parse_params({"preset": ["highway-multi-lane"], "beams": ["128"], "noise": ["3"]})
    assert preset == "highway-multi-lane" and phase == 0.0
    assert ov.beams == 128 and ov.noise_cm == 3.0
    assert parse_params({"preset": ["bad"]})[0] == "urban-intersection"


def test_studio_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"LIDARSCAN STUDIO" in urllib.request.urlopen(base + "/").read()
        data = json.loads(urllib.request.urlopen(base + "/api/analyze?preset=indoor-office-slam").read())
        assert data["beams"] == 16
        png = urllib.request.urlopen(base + "/api/render?preset=indoor-office-slam&color=intensity").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        ply = urllib.request.urlopen(base + "/api/export?preset=indoor-office-slam").read()
        assert ply.startswith(b"ply")
    finally:
        server.shutdown()
        server.server_close()
