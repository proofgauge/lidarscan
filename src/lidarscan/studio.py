"""Zero-dependency dark-mode local interactive web studio for lidarscan."""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from lidarscan.lidar import COLOR_MODES, Overrides, simulate
from lidarscan.presets import PRESET_ORDER, get_preset, list_presets
from lidarscan.renderer import cached_sim, render_frame

BEAM_STEPS = (16, 32, 64, 128)


def _defaults(preset_id: str) -> dict[str, float]:
    spec = get_preset(preset_id)
    return {
        "beams": BEAM_STEPS.index(spec.beams) if spec.beams in BEAM_STEPS else 2,
        "range": spec.max_range_m,
        "noise": round(spec.noise_sigma_m * 100, 1),
        "yaw": 0,
    }


def build_studio_html() -> str:
    options_html = "\n".join(
        f'<option value="{s.preset_id}">{s.title} ({s.preset_id})</option>' for s in list_presets()
    )
    defaults = {pid: _defaults(pid) for pid in PRESET_ORDER}
    return (
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>lidarscan studio</title>
<style>
  :root { --bg:#04060a; --panel:#090c13; --border:#243046; --text:#e6eefa; --muted:#7c8ca8; --accent:#50e1ff; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--bg); color: var(--text); }
  header { padding: 14px 22px; border-bottom: 1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:16px; letter-spacing:0.1em; }
  header span { color: var(--accent); font-size:12px; }
  main { display:grid; grid-template-columns: 300px 1fr; gap:16px; padding:16px 22px; max-width:1460px; margin:0 auto; }
  .panel { background: var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:flex; justify-content:space-between; font-size:12px; color: var(--muted); margin-top:14px; }
  label strong { color: var(--accent); }
  select, input[type=range] { width:100%; margin-top:6px; }
  select { background:#060914; color: var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
  input[type=range] { accent-color: var(--accent); }
  .row { display:flex; gap:8px; }
  button, a.btn { margin-top:14px; flex:1; text-align:center; padding:9px; background:#0e1830; color: var(--accent); border:1px solid var(--accent); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; text-decoration:none; font-size:12px; }
  button:hover, a.btn:hover { background:#16264a; }
  .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; background:#000; }
  .metrics { display:grid; grid-template-columns: repeat(6, 1fr); gap:10px; margin-top:12px; }
  .card { background:#060914; border:1px solid var(--border); border-radius:6px; padding:10px; }
  .card .k { font-size:10px; color: var(--muted); }
  .card .v { font-size:15px; font-weight:bold; margin-top:4px; }
  #status { font-size:11px; color: var(--muted); margin-top:10px; }
</style>
</head>
<body>
<header>
  <h1>LIDARSCAN STUDIO</h1>
  <span>Multi-Beam 3D LiDAR &middot; Point Clouds &middot; Log-Odds Occupancy SLAM</span>
</header>
<main>
  <section class="panel">
    <label for="preset">Preset</label>
    <select id="preset">"""
        + options_html
        + """</select>
    <label>Beams <strong id="v_beams"></strong></label>
    <input id="beams" type="range" min="0" max="3" step="1" />
    <label>Max Range (m) <strong id="v_range"></strong></label>
    <input id="range" type="range" min="5" max="150" step="1" />
    <label>Noise (cm) <strong id="v_noise"></strong></label>
    <input id="noise" type="range" min="0" max="15" step="0.1" />
    <label for="color">Color Mode</label>
    <select id="color"><option value="height">Height</option><option value="intensity">Intensity</option><option value="range">Range</option></select>
    <label>Yaw Angle (deg) <strong id="v_yaw"></strong></label>
    <input id="yaw" type="range" min="0" max="360" step="1" value="0" />
    <label>Sweep Phase <strong id="v_phase"></strong></label>
    <input id="phase" type="range" min="0" max="1" step="0.01" value="0" />
    <div class="row">
      <button id="playBtn">Spin</button>
      <button id="resetBtn">Reset</button>
    </div>
    <div class="row">
      <a class="btn" id="pngBtn" download="lidarscan.png">PNG</a>
      <a class="btn" id="plyBtn" download="lidarscan.ply">PLY</a>
      <a class="btn" id="jsonBtn" download="lidarscan.json">JSON</a>
    </div>
    <div id="status">ready</div>
  </section>
  <section>
    <div class="preview"><img id="view" alt="lidarscan render" /></div>
    <div class="metrics" id="metrics"></div>
  </section>
</main>
<script>
const DEFAULTS = """
        + json.dumps(defaults)
        + """;
const BEAMS = [16, 32, 64, 128];
const ids = ["beams", "range", "noise", "yaw"];
let timer = null, playing = null, seq = 0;
function query() {
  const q = new URLSearchParams();
  q.set("preset", document.getElementById("preset").value);
  q.set("phase", document.getElementById("phase").value);
  q.set("color", document.getElementById("color").value);
  q.set("beams", BEAMS[Number(document.getElementById("beams").value)]);
  for (const id of ["range", "noise", "yaw"]) q.set(id, document.getElementById(id).value);
  return q.toString();
}
function labels() {
  document.getElementById("v_beams").textContent = BEAMS[Number(document.getElementById("beams").value)];
  document.getElementById("v_range").textContent = Number(document.getElementById("range").value).toFixed(0);
  document.getElementById("v_noise").textContent = Number(document.getElementById("noise").value).toFixed(1);
  document.getElementById("v_yaw").textContent = Number(document.getElementById("yaw").value).toFixed(0);
  document.getElementById("v_phase").textContent = Number(document.getElementById("phase").value).toFixed(2);
}
function refresh() {
  labels();
  const my = ++seq;
  document.getElementById("status").textContent = "ray-casting...";
  const qs = query();
  const img = document.getElementById("view");
  const next = new Image();
  next.onload = function() { if (my === seq) { img.src = next.src; document.getElementById("status").textContent = "ready"; } };
  next.src = "/api/render?" + qs;
  document.getElementById("pngBtn").href = "/api/render?" + qs + "&download=1";
  document.getElementById("plyBtn").href = "/api/export?" + qs;
  document.getElementById("jsonBtn").href = "/api/telemetry?" + qs;
  fetch("/api/analyze?" + qs).then(r => r.json()).then(m => {
    if (my !== seq) return;
    const cards = [
      ["BEAMS", String(m.beams)],
      ["POINTS", m.total_points.toLocaleString()],
      ["HIT RATE", m.hit_rate_pct.toFixed(1) + "%"],
      ["MEAN RANGE", m.mean_range_m.toFixed(1) + " m"],
      ["OCCUPIED", String(m.occupied_cells)],
      ["COVERAGE", m.map_coverage_pct.toFixed(1) + "%"]
    ];
    document.getElementById("metrics").innerHTML = cards.map(c => '<div class="card"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + '</div></div>').join("");
  });
}
function applyPresetDefaults() {
  const d = DEFAULTS[document.getElementById("preset").value];
  for (const id of ids) document.getElementById(id).value = d[id];
  refresh();
}
document.getElementById("preset").addEventListener("change", applyPresetDefaults);
document.getElementById("color").addEventListener("change", refresh);
document.getElementById("resetBtn").addEventListener("click", applyPresetDefaults);
for (const id of ids) document.getElementById(id).addEventListener("input", function() { labels(); clearTimeout(timer); timer = setTimeout(refresh, 300); });
document.getElementById("phase").addEventListener("input", function() {
  labels();
  const qs = query();
  document.getElementById("view").src = "/api/render?" + qs;
  document.getElementById("pngBtn").href = "/api/render?" + qs + "&download=1";
});
document.getElementById("playBtn").addEventListener("click", function() {
  if (playing) { clearInterval(playing); playing = null; this.textContent = "Spin"; return; }
  this.textContent = "Pause";
  playing = setInterval(function() {
    const p = document.getElementById("phase");
    p.value = ((Number(p.value) + 0.05) % 1.0).toFixed(2);
    p.dispatchEvent(new Event("input"));
  }, 400);
});
applyPresetDefaults();
</script>
</body>
</html>
"""
    )


def _num(qs: dict[str, list[str]], key: str) -> float | None:
    if qs.get(key):
        try:
            return float(qs[key][0])
        except ValueError:
            return None
    return None


def parse_params(qs: dict[str, list[str]]) -> tuple[str, float, Overrides]:
    preset = qs.get("preset", ["urban-intersection"])[0]
    if preset not in PRESET_ORDER:
        preset = "urban-intersection"
    phase = _num(qs, "phase") or 0.0
    beams = _num(qs, "beams")
    color = qs.get("color", ["height"])[0]
    ov = Overrides(
        beams=None if beams is None else int(beams),
        max_range_m=_num(qs, "range"),
        noise_cm=_num(qs, "noise"),
        yaw_deg=_num(qs, "yaw"),
        color_mode=color if color in COLOR_MODES else "height",
    )
    return preset, phase, ov


def make_handler() -> type[BaseHTTPRequestHandler]:
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, body: bytes, ctype: str, filename: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/analyze":
                preset, _, ov = parse_params(qs)
                res = cached_sim(
                    preset, ov.beams, ov.max_range_m, ov.noise_cm, ov.yaw_deg, ov.color_mode
                )
                self._send(json.dumps(res.telemetry).encode("utf-8"), "application/json")
                return
            if parsed.path == "/api/render":
                preset, phase, ov = parse_params(qs)
                img = render_frame(preset, phase=phase, width=960, height=540, overrides=ov)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                name = f"lidarscan-{preset}.png" if "download" in qs else None
                self._send(buf.getvalue(), "image/png", name)
                return
            if parsed.path == "/api/export":
                preset, _, ov = parse_params(qs)
                res = cached_sim(
                    preset, ov.beams, ov.max_range_m, ov.noise_cm, ov.yaw_deg, ov.color_mode
                )
                self._send(
                    export_cloud_bytes(res), "application/octet-stream", f"lidarscan-{preset}.ply"
                )
                return
            if parsed.path == "/api/telemetry":
                preset, _, ov = parse_params(qs)
                res = simulate(preset, ov)
                body = json.dumps(res.telemetry, indent=2).encode("utf-8")
                self._send(body, "application/json", f"lidarscan-{preset}.json")
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def export_cloud_bytes(res) -> bytes:
    from lidarscan.lidar import ply_text

    return ply_text(res).encode("utf-8")


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"lidarscan studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
