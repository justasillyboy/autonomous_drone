# UAV monitor: 3D flight-log replay

Static web app for the NCKH 2027 pollution-survey UAV (proposal Content 5: "Web software showing the
3D pollution map, suspected source and warning zone"). It replays a flight log on a tilted 3D map and
shows, for any moment or any place the UAV passed, what it was doing and what it observed.

> The built-in log is **simulated** by `sim.js` (Gaussian plume, first-order sensor lag, battery and
> camera models). It exists to demonstrate the interface; none of its numbers are measurements. The
> UI labels it "DỮ LIỆU MÔ PHỎNG". Real logs opened from a file are labelled "LOG THỰC".

## Run

```bash
python3 -m http.server 8765        # from the repository root (see web/README.md)
# open http://localhost:8765/web/uav-monitor/
#   ?t=250 opens at 04:10; ?base=flat|sat3d|map picks the base map; ?live=<url> connects live
```

No build step. Libraries load from unpkg: MapLibre GL 4 and deck.gl 9. Base maps, all keyless:
"Vệ tinh 2D" (Esri World Imagery, top-down), "Vệ tinh 3D" (the same imagery with OpenStreetMap
building blocks extruded from OpenFreeMap vector tiles, tilted) and "Bản đồ" (OpenFreeMap street map).
Photorealistic Google 3D tiles need a Map Tiles API key and are not wired in yet.

### Google Maps (optional)

Open ⚙ and paste a Google Maps API key with **Maps JavaScript API** enabled; optionally a vector
Map ID for tilt/rotation (defaults to `DEMO_MAP_ID`). The key is stored only in the browser's
`localStorage` (`uavmon.gmKey`) and can also be passed once as `?gmapsKey=`. If loading fails the
app falls back to MapLibre. Never commit a key.

## Features

- 3D replay: quad-X UAV with sampling probe (orange), drop line and ground shadow, camera
  footprint, flown trail coloured by the selected metric, faint planned path.
- First-person camera: a second 3D map rendered from the UAV pose (position, height, heading,
  60° tilt, 48°×37° pinhole FOV) with the smoke-density grid (16×12 cells, levels Mạnh ≥ 65,
  Vừa ≥ 35, Nhẹ ≥ 15), the AI smoke box, a HUD and a thermal inset. The same grid is projected
  onto the ground on the main map.
- Timeline: play/pause (Space), 1-30× speed, ←/→ step (Shift = 10 s), scrubber; strip charts for
  altitude (with ceiling), battery and the selected metric, with event ticks. Click/drag to seek.
- Look up by position: click the trail to jump there, or click anywhere on the map to list every
  pass within 15 m (time, altitude, distance, metric, battery).
- One-screen layout: map + timeline on the left; camera, flight status and tabs (air quality vs.
  ground-station baseline, events, raw log record) on the right.
- Map layers: geofence and ceiling ring, ground IoT station, residential zone, suspected source
  with error radius, downwind warning sector, pollution slice at the current altitude (IDW
  interpolation of flown samples, a stand-in until the GPR mapper exists), simulated smoke.
- Open `.csv`, `.json` or `.jsonl` logs; export the current log as CSV.

## Live mode

"● Trực tiếp" connects to a telemetry stream from the ground station and draws the UAV as packets
arrive (the camera, grid, panels and charts all follow). The URL may be Server-Sent Events
(`http(s)://…`) or WebSocket (`ws(s)://…`); `?live=<url>` connects on page load. Each message is
one JSON sample in the schema below, an array of samples (backfill when joining mid-flight), or an
object with `"type": "meta"` / `"type": "event"` (an event's own kind, e.g. `"checkpoint"`, goes in
`"kind"`). `t` should be the sender's clock in seconds.
The view renders 0.5 s behind the newest sample for smooth motion; scrubbing back pauses following
and "● Về trực tiếp" returns to the newest sample. Disconnecting keeps the recorded session, which
can be saved with "Xuất log".

To try it without a UAV, replay any log as a stream:

```bash
python3 live_sender.py uav-log.json --speed 1 --loop   # "Xuất log -> JSON" produces such a file
# web: ● Trực tiếp -> http://localhost:8766/stream
```

A real bridge (e.g. on the ground-station laptop, reading LoRa/MAVLink) only needs to emit the
same JSON lines over SSE or WebSocket. For a future photorealistic 3D base map, log the GNSS
ellipsoidal height as well (`alt_ellipsoid`, m) so the UAV can be placed on Google 3D tiles.

## Simulated survey logic (demo of the NCKH behaviour)

The UAV follows its planned route. Two triggers make it leave the route, localise the source,
mark checkpoints and then resume:

- **Smoke seen by the camera:** climb to 22 m, fly a half circle of radius 32 m on the upwind side
  with the nose and gimbal locked on the estimate (`roi`, `cam_tilt` 5-75°), then fly 6 m upwind
  of the refined estimate and look almost straight down to mark the source. 95 % radius ≈ 0.9 m
  (GPS ±50 cm plus an assumed 0.25 m for pinning the smoke base); true error 0.45-0.49 m in the
  checked runs.
- **Gas above the ground-station baseline with no smoke** (score = max over PM2.5, CO, VOC, SO₂
  of excess / threshold > 1 for 2 s): descend to 6 m and trace the plume by cast-and-surge
  (surge upwind while inside, zigzag crosswind with growing width when lost, `track_mode`). The
  source is taken as the most upwind point still inside the plume. This is coarse: over 15
  simulated leak cases the error was 2.4-10 m in 10 of 14 marked cases, 28-31 m in 4 cases where
  the leak plume overlapped the smoke plume (which also carries VOC), and one case marked
  nothing; the reported 95 % radius (≈ 11 m) covers the first group only.
- **Affected zone** per source: convex hull of the anomalous samples nearest to it, padded 4 m,
  emitted when a source is marked and again at landing (`zone` events with `polygon`, `area_m2`).

The built-in log contains one smoke source with heat and one invisible VOC/SO₂ leak. All of it
is simulated.

## Log format

One sample per row/object. Only `t`, `lat`, `lon` are required; every other field is optional and
shows "-" when missing. `t` is seconds (any epoch; it is shifted to start at 0).

| Field | Unit | Meaning |
|---|---|---|
| `t` | s | sample time |
| `lat`, `lon` | deg | WGS84 position |
| `alt` | m | height above take-off (`alt_rel`/`altitude` accepted) |
| `heading`, `speed`, `vz` | deg, m/s, m/s | nose heading (clockwise from north), ground speed, climb rate |
| `cam_tilt`, `roi` | deg, bool | gimbal optical-axis angle from nadir; camera locked on a target |
| `mode`, `phase`, `armed` | | `MANUAL`/`SEMI`/`AUTO`, free-text mission phase, boolean |
| `cmd_alt` | m | commanded altitude (shown when clamped by the ceiling) |
| `battery_pct`, `voltage`, `current`, `mah` | %, V, A, mAh | battery state |
| `sats`, `hdop`, `rssi`, `dist_home` | -, -, dBm, m | GNSS, link, distance to home |
| `flow_lpm`, `ai_fps` | L/min, FPS | sample-chamber flow, Edge-AI throughput |
| `wind_dir`, `wind_spd` | deg (from), m/s | estimated wind |
| `pm25`, `pm10`, `co`, `no2`, `so2`, `voc` | µg/m³, µg/m³, ppm, ppb, ppb, ppb | lag-compensated readings |
| `pm25_raw`, `co_raw` | | readings before lag compensation |
| `base_pm25` … `base_voc` | | latest ground-station baseline |
| `temp`, `rh` | °C, % | air temperature and humidity |
| `anomaly` | bool | anomaly flag from the onboard detector |
| `smoke_conf`, `smoke_box`, `smoke_dist`, `smoke_bearing` | -, [x0,y0,x1,y1] in 0..1 image coords, m, deg | best smoke detection |
| `smoke_grid` | 0..100 per cell | row-major smoke density per camera-image cell (`meta.grid` cols×rows, default 16×12); in CSV a JSON array |
| `hot_max`, `hot_u`, `hot_v`, `hot_range` | °C, [-1,1], [-1,1], m | thermal hotspot |
| `src_lat`, `src_lon`, `src_r` | deg, deg, m | current source estimate and error radius |

JSON logs may be `{ "meta": {...}, "samples": [...], "events": [...] }`. JSONL logs may include rows
with `"type": "meta"` and `"type": "event"`. Events are `{ "t", "level": "info"|"warn"|"alert"|"mark", "text" }`.
A checkpoint is an event with type (or `kind`) `"checkpoint"` and `label`, `lat`, `lon`, `r` (95 % radius, m) and
optionally `alt`, `kind_src` (`smoke` | `gas`); a zone is type `"zone"` with `label`, `polygon` [[lon, lat], ...] and `area_m2`; the latest one per label is shown on the map, listed in the Checkpoint tab and
exported as CSV or a QGroundControl `.waypoints` file.
Useful `meta` keys: `name`, `home {lat,lon}`, `ceiling`, `geofence {lat,lon,radius}`,
`station {lat,lon,name}`, `residential {name, polygon: [[lon,lat],...]}`,
`camera`/`thermal {tilt,hfov,vfov}` (camera default 60°, 47.9°, 36.87°), `grid {cols,rows}`.
The camera view assumes a pinhole camera; keep `meta.camera` equal to the real lens so the grid lines up.

## Files

| File | Role |
|---|---|
| `index.html`, `styles.css` | layout and styling |
| `app.js` | map setup (MapLibre or Google), deck.gl layers, timeline, panels, log I/O |
| `sim.js` | deterministic simulated survey log (demo only) |
