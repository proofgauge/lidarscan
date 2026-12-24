# lidarscan

CPU-only, MIT-licensed **multi-beam 3D LiDAR ray-casting, point-cloud & occupancy-grid SLAM simulator** in pure Python + NumPy.

![demo](docs/demo.gif)

- Vectorized spinning LiDAR (16 / 32 / 64 / 128 beams, configurable azimuth resolution, range noise, dropout, incidence-angle & material reflectivity intensity).
- Analytic ray–box (yaw-rotated), ray–cylinder, ray–bore and ray–ground intersections (terrain marched for the Martian crater).
- Multi-pose trajectory accumulation with 2D log-odds **occupancy grid mapping** (Bresenham ray tracing), odometry drift, ICP alignment RMSE and loop-closure telemetry.
- Export of ASCII `.ply` / `.xyz` point clouds and JSON telemetry (total points, hit rate %, mean range, occupied cells, map coverage %, scan rate Hz).
- Dark autonomy dual-view renderer: rainbow point cloud with range rings + ego sensor frustum, log-odds SLAM mini-map and range histogram.

## Presets

| Preset | Scene |
| --- | --- |
| `urban-intersection` | 64-beam roof LiDAR at a 4-way city intersection with buildings, parked cars, moving vehicles and pedestrians |
| `warehouse-aisles` | 32-beam AMR robot in tight pallet-rack corridors with pillars and forklifts |
| `mars-crater-rover` | 64-beam planetary rover scanning a crater rim, boulder field and lander |
| `highway-multi-lane` | 128-beam long-range (120 m) highway LiDAR with multi-lane traffic, guardrails and overhead gantry |
| `indoor-office-slam` | 16-beam multi-pose indoor SLAM trajectory building a log-odds floorplan with rooms, doorways and desks |
| `tunnel-inspection` | 32-beam autonomous drone inside an arched underground bore with ribs and equipment boxes |

![proof sheet](docs/proof-sheet.png)

## Install

```bash
pip install git+https://github.com/proofgauge/lidarscan
```

## CLI

```bash
lidarscan list
lidarscan render --preset urban-intersection --out urban.png --json urban.json
lidarscan render --preset highway-multi-lane --beams 64 --range 80 --noise 5 --color range --yaw 30
lidarscan export --preset indoor-office-slam --format ply --out office.ply --json office.json
lidarscan export --preset mars-crater-rover --format xyz --out mars.xyz
lidarscan sheet --out docs/proof-sheet.png
lidarscan demo --out docs/demo.gif
lidarscan studio --port 8765
```

Overrides for `render` / `export`: `--beams` (16-128), `--range` (m), `--noise` (cm), `--yaw` (deg), `--color` (height / intensity / range), `--phase`.

## Studio

`lidarscan studio` serves a dark local console on `http://127.0.0.1:8765` with a preset selector, sliders for **Beams** (16-128), **Max Range (m)**, **Noise (cm)**, **Color Mode** (Height / Intensity / Range), **Yaw Angle** and sweep phase, live telemetry cards, and one-click **PNG**, **PLY** and **JSON** export.

## Python API

```python
from lidarscan import simulate, ply_text

res = simulate("indoor-office-slam")
print(res.telemetry)
open("office.ply", "w").write(ply_text(res))
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT
