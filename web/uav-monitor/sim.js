// Deterministic synthetic survey log for the UAV monitor.
// EVERY value produced here is simulated. Nothing in this file is a measurement;
// the UI labels any log built here as simulated data.
(function (global) {
  'use strict';

  const D2R = Math.PI / 180;

  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussFrom(r) {
    return function () {
      let u = 0;
      while (u === 0) u = r();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
    };
  }

  // Local east/north metres <-> lon/lat around an origin (flat-earth, fine for < 1 km).
  function makeGeo(origin) {
    const mLat = 111320;
    const mLon = 111320 * Math.cos(origin.lat * D2R);
    return {
      origin,
      toLL: (e, n) => [origin.lon + e / mLon, origin.lat + n / mLat],
      toEN: (lon, lat) => [(lon - origin.lon) * mLon, (lat - origin.lat) * mLat],
    };
  }

  // Camera projection. tilt = optical axis angle from nadir towards the nose.
  // f/r/h: forward, right, down distance from the camera to the point (metres).
  function project(f, r, h, tiltDeg, hfovDeg, vfovDeg) {
    const t = tiltDeg * D2R;
    const zc = f * Math.sin(t) + h * Math.cos(t);
    if (zc <= 0.1) return null;
    const xc = r;
    const yc = f * Math.cos(t) - h * Math.sin(t);
    const u = Math.atan2(xc, zc) / ((hfovDeg / 2) * D2R);
    const v = Math.atan2(yc, zc) / ((vfovDeg / 2) * D2R);
    if (Math.abs(u) > 1 || Math.abs(v) > 1) return null;
    return { u, v, range: Math.hypot(f, r, h) };
  }

  function toBody(de, dn, headingDeg) {
    const s = Math.sin(headingDeg * D2R);
    const c = Math.cos(headingDeg * D2R);
    return { f: de * s + dn * c, r: de * c - dn * s };
  }

  const ORIGIN = { lat: 10.8505, lon: 106.7718 }; // approx. HCMUTE campus, Thu Duc
  const CEILING = 25;
  const GEOFENCE_R = 150;
  const CAPACITY_MAH = 8000;
  const CAMERA = { tilt: 60, hfov: 47.9, vfov: 36.87 }; // pinhole, 4:3; matches the 3D camera view
  const GRID_COLS = 16;
  const GRID_ROWS = 12;
  const THERMAL = { tilt: 45, hfov: 55, vfov: 35 };
  const SOURCE = { e: 55, n: 35, h: 9 };
  const STATION = { e: -30, n: -25 };
  const RESIDENTIAL = [[150, 120], [235, 135], [230, 215], [140, 200]];
  const SENSOR_TAU = { pm25: 1.5, pm10: 1.5, co: 12, no2: 12, so2: 12, voc: 8 };
  const SENSOR_NOISE = { pm25: 1.5, pm10: 2.5, co: 0.04, no2: 0.8, so2: 0.5, voc: 6 };
  const PLUME_GAIN = { pm25: 1, pm10: 1.6, co: 0.02, no2: 0.25, so2: 0.15, voc: 2.5 };
  // Second, invisible source: a chemical leak (VOC + SO2, no smoke, no heat).
  const LEAK = { e: -25, n: 55, h: 4, q: 90000 };
  const LEAK_GAIN = { pm25: 0, pm10: 0, co: 0, no2: 0, so2: 0.12, voc: 3 };
  // Anomaly thresholds above the ground-station baseline (same as the web app).
  const ANOM = { pm25: 25, co: 1.5, voc: 120, so2: 8 };
  const TRACK_ALT = 6; // m: the leak plume hugs the ground, so tracking flies lower than the survey

  // Gaussian plume (ground-reflected), result in PM2.5-equivalent ug/m3 above background.
  function plume(e, n, z, windToDeg, u, src = SOURCE, q = 16600) {
    const a = windToDeg * D2R;
    const de = e - src.e;
    const dn = n - src.n;
    const x = de * Math.sin(a) + dn * Math.cos(a);
    const y = de * Math.cos(a) - dn * Math.sin(a);
    if (x < 0.5) return 0;
    const sy = (0.22 * x) / Math.sqrt(1 + 1e-4 * x);
    const sz = 0.2 * x;
    const H = src.h;
    return (
      (q / (2 * Math.PI * u * sy * sz)) *
      Math.exp(-(y * y) / (2 * sy * sy)) *
      (Math.exp(-((z - H) ** 2) / (2 * sz * sz)) + Math.exp(-((z + H) ** 2) / (2 * sz * sz)))
    );
  }

  // Smoke column density seen by each cell of the camera image (pinhole model), 0..100.
  // Stands in for the per-cell output of an onboard smoke-density model.
  function smokeGrid(pos, hdDeg, windTo, u, tiltDeg) {
    const t = tiltDeg * D2R;
    const h = hdDeg * D2R;
    const kx = Math.tan((CAMERA.hfov / 2) * D2R);
    const ky = Math.tan((CAMERA.vfov / 2) * D2R);
    const out = new Array(GRID_COLS * GRID_ROWS);
    for (let r = 0; r < GRID_ROWS; r++) {
      const ty = (1 - (2 * (r + 0.5)) / GRID_ROWS) * ky;
      for (let c = 0; c < GRID_COLS; c++) {
        const tx = ((2 * (c + 0.5)) / GRID_COLS - 1) * kx;
        let f = Math.sin(t) + Math.cos(t) * ty;
        let rr = tx;
        let d = Math.cos(t) - Math.sin(t) * ty;
        const nrm = Math.hypot(f, rr, d);
        f /= nrm; rr /= nrm; d /= nrm;
        const de = f * Math.sin(h) + rr * Math.cos(h);
        const dn = f * Math.cos(h) - rr * Math.sin(h);
        let col = 0;
        const step = 3.5;
        for (let k = 1; k <= 26; k++) {
          const sd = k * step;
          const z = pos[2] - d * sd;
          if (z < 0) break;
          col += plume(pos[0] + de * sd, pos[1] + dn * sd, z, windTo, u) * step;
        }
        // log scale: column 50 -> 0, 8000 -> 100 (ug/m3 * m, PM2.5-equivalent)
        out[r * GRID_COLS + c] = col <= 50 ? 0 : Math.round(Math.min(100, (100 * Math.log10(col / 50)) / Math.log10(160)));
      }
    }
    return out;
  }

  function convexHull(pts) {
    pts = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [];
    for (const p of pts) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    const up = [];
    for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    return lo.slice(0, -1).concat(up.slice(0, -1));
  }

  function buildPlan() {
    const P = [];
    P.push({ kind: 'hold', dur: 15, mode: 'MANUAL', armed: false, phase: 'Kiểm tra trước bay' });
    P.push({ kind: 'goto', to: [0, 0, 12], v: 2, vz: 1.5, mode: 'MANUAL', phase: 'Cất cánh' });
    P.push({ kind: 'goto', to: [0, 0, 28], v: 2, vz: 1.2, mode: 'MANUAL', phase: 'Thử khóa trần', cmdAlt: 28 });
    P.push({ kind: 'hold', dur: 6, mode: 'MANUAL', phase: 'Thử khóa trần', cmdAlt: 28 });
    const lanes = (h, label) => {
      const es = [];
      for (let e = -40; e <= 100; e += 20) es.push(e);
      if (label.includes('18')) es.reverse();
      es.forEach((e, i) => {
        const up = i % 2 === 0;
        P.push({ kind: 'goto', to: [e, up ? -40 : 100, h], v: 5, vz: 2, mode: 'AUTO', phase: label });
        P.push({ kind: 'goto', to: [e, up ? 100 : -40, h], v: 5, vz: 2, mode: 'AUTO', phase: label });
      });
    };
    lanes(10, 'Khảo sát lớp 10 m');
    lanes(18, 'Khảo sát lớp 18 m');
    P.push({ kind: 'goto', to: [63.5, 43.5, 10], v: 4, vz: 1.5, mode: 'SEMI', phase: 'Tiếp cận nguồn nghi vấn' });
    P.push({ kind: 'hold', dur: 35, mode: 'SEMI', phase: 'Giữ vị trí, mũi đón gió', final: true });
    P.push({ kind: 'goto', to: [0, 0, 18], v: 6, vz: 2, mode: 'AUTO', phase: 'Quay về (RTL)' });
    P.push({ kind: 'goto', to: [0, 0, 0], v: 1, vz: 0.9, mode: 'AUTO', phase: 'Hạ cánh' });
    P.push({ kind: 'hold', dur: 5, mode: 'AUTO', armed: false, phase: 'Đã tắt động cơ' });
    return P;
  }

  function wrap180(d) {
    return ((((d + 180) % 360) + 360) % 360) - 180;
  }

  // opts (testing only): { seed, leak: { e, n, h, q } }
  function generate(opts = {}) {
    const LK = opts.leak || LEAK;
    const R = rng(opts.seed || 20270117);
    const g = gaussFrom(R);
    const G = makeGeo(ORIGIN);
    const dt = 0.5;
    const plan = buildPlan();
    const samples = [];
    const events = [];
    const ev = (t, level, type, text, extra = {}) => events.push({ t: +t.toFixed(1), level, type, text, ...extra });
    const round = (x, k) => (x == null ? null : +x.toFixed(k));

    const baseline = () => ({ pm25: 28, pm10: 45, co: 0.6, no2: 18, so2: 6, voc: 120, temp: 31.5, rh: 68 });
    let base = baseline();
    const lag = {};
    const sm = {};
    const smHist = {};
    const comp = {};
    for (const k of Object.keys(SENSOR_TAU)) {
      lag[k] = base[k];
      sm[k] = base[k];
      smHist[k] = [base[k]];
      comp[k] = base[k];
    }

    let pi = 0;
    let segT = 0;
    const pos = [0, 0, 0];
    const vel = [0, 0, 0];
    let hd = 20;
    let mah = 0;
    const soc0 = 0.98;
    let lastPhase = null;
    let lastMode = null;
    let wasArmed = false;
    let ceilingEvent = false;
    let firstSmoke = null;
    let firstHot = false;
    let anomalyRun = 0;
    const anomalyPts = [];
    let lastAnomalyEvent = -999;
    let warnEvent = false;
    let half = false;
    let finalDone = false;
    let camTilt = CAMERA.tilt; // gimbal: optical axis angle from nadir
    let orbitTime = 0;
    let observeQueued = false;
    const OBS_ALT = 22;
    const OBS_R = 32;
    let lastScore = 0; // gas anomaly score of the previous step (max over gases of excess / threshold)
    let trackQueued = false;
    let nGas = 0;
    const cpPoints = []; // { label, e, n, kind } of marked sources, for zone delineation
    let mark = null; // marked checkpoint of the smoke source
    const GPS95 = 0.5; // m, the team's GPS (95 % horizontal)
    const MARK_STANDOFF = 6; // m upwind of the source, so the gimbal looks almost straight down
    const estimate = (t) => {
      if (firstSmoke == null) return null;
      if (mark) return { e: mark.e, n: mark.n, r: mark.r };
      const r = 2.4 + 22 * Math.exp(-(t - firstSmoke) / 120 - orbitTime / 30);
      const k = r / 2.4;
      return { e: SOURCE.e + 1.3 * k, n: SOURCE.n - 0.9 * k, r };
    };

    // Affected area per marked source: convex hull of the anomalous samples nearest to it, padded 4 m.
    function emitZones(t) {
      for (const cp of cpPoints) {
        const pts = anomalyPts.filter(([e, n]) => {
          const d = Math.hypot(e - cp.e, n - cp.n);
          return d < 150 && cpPoints.every((o) => o === cp || d <= Math.hypot(e - o.e, n - o.n));
        });
        pts.push([cp.e, cp.n]);
        if (pts.length < 4) continue;
        const hull = convexHull(pts);
        const cx = hull.reduce((a, p) => a + p[0], 0) / hull.length;
        const cy = hull.reduce((a, p) => a + p[1], 0) / hull.length;
        const padded = hull.map(([e, n]) => { const d = Math.hypot(e - cx, n - cy) || 1; return [e + ((e - cx) / d) * 4, n + ((n - cy) / d) * 4]; });
        let area = 0;
        for (let i = 0; i < padded.length; i++) {
          const [x1, y1] = padded[i];
          const [x2, y2] = padded[(i + 1) % padded.length];
          area += x1 * y2 - x2 * y1;
        }
        area = Math.abs(area) / 2;
        ev(t, 'info', 'zone', `Khoanh vùng ảnh hưởng ${cp.label.toLowerCase()}: ~${Math.round(area)} m² (${pts.length - 1} điểm đo vượt nền)`, {
          label: `Vùng ${cp.label.toLowerCase()}`, source: cp.label, kind_src: cp.kind, area_m2: Math.round(area),
          polygon: padded.map(([e, n]) => G.toLL(e, n).map((v) => +v.toFixed(7))),
        });
      }
    }

    for (let t = 0; pi < plan.length && t < 2000; t += dt) {
      const seg = plan[pi];
      const armed = seg.armed !== false;
      const mode = seg.mode;

      if (seg.phase !== lastPhase) {
        if (mode !== lastMode) ev(t, 'info', 'mode', `Chế độ bay: ${modeName(mode)}`);
        ev(t, 'info', 'phase', seg.phase);
        lastPhase = seg.phase;
        lastMode = mode;
      }
      if (armed && !wasArmed) ev(t, 'info', 'arm', 'Mở khóa động cơ (ARM), cất cánh');
      if (!armed && wasArmed) {
        ev(t, 'info', 'disarm', 'Khóa động cơ (DISARM), kết thúc chuyến bay');
        emitZones(t); // final zones with every sample of the flight
      }
      wasArmed = armed;

      // Wind (true) with slow meander.
      const windTo = 45 + 7 * Math.sin(t / 37) + 4 * Math.sin(t / 11.3 + 1) + 0.8 * g();
      const windSpd = Math.max(1.2, 3 + 0.5 * Math.sin(t / 23) + 0.15 * g());

      // Guidance.
      const des = [0, 0, 0];
      let done = false;
      if (seg.kind === 'hold') {
        segT += dt;
        done = segT >= seg.dur;
      } else if (seg.kind === 'track') {
        // Plume tracing: surge upwind while inside the gas plume, cast crosswind with a growing
        // zigzag when it is lost (cast-and-surge), keep the best reading.
        const tr = seg;
        tr.T = (tr.T || 0) + dt;
        const up = [Math.sin((windTo + 180) * D2R), Math.cos((windTo + 180) * D2R)];
        const cross = [up[1], -up[0]];
        if (lastScore > 1) {
          tr.lost = 0;
          tr.tm = 'surge';
          tr.amp = 8;
          tr.lastHit = tr.T;
        } else {
          tr.lost = (tr.lost || 0) + dt;
          if (tr.tm !== 'cast' && tr.lost > 2) { tr.tm = 'cast'; tr.castT = 0; }
        }
        let v;
        if (tr.tm !== 'cast') v = [up[0] * 2, up[1] * 2];
        else {
          tr.castT += dt;
          if (tr.castT * 2 > tr.amp) { tr.dir = -(tr.dir || 1); tr.castT = 0; tr.amp = Math.min(30, tr.amp * 1.4); }
          v = [cross[0] * 2 * (tr.dir || 1) + up[0] * 0.2, cross[1] * 2 * (tr.dir || 1) + up[1] * 0.2];
        }
        const dh = Math.hypot(pos[0], pos[1]);
        if (dh > GEOFENCE_R - 15) { v[0] -= (pos[0] / dh) * 2; v[1] -= (pos[1] / dh) * 2; } // stay inside the geofence
        des[0] = v[0];
        des[1] = v[1];
        des[2] = Math.max(-1.5, Math.min(1.5, (TRACK_ALT - pos[2]) * 0.8));
        if (!tr.best || lastScore > tr.best.s) tr.best = { s: lastScore, e: pos[0], n: pos[1] };
        if (lastScore > 1) {
          // The source sits near the most upwind point still inside the plume, not at the peak reading.
          const u = pos[0] * up[0] + pos[1] * up[1];
          if (!tr.front || u > tr.front.u) tr.front = { u, e: pos[0], n: pos[1] };
        }
        done = tr.T > 90 || (tr.T > 10 && tr.T - (tr.lastHit || 0) > 25);
      } else if (seg.kind === 'orbit') {
        // Circle the plume at a fixed radius, sweeping through the upwind side.
        const w = seg.v / seg.R;
        seg.ang += seg.dir * w * dt;
        seg.swept = (seg.swept || 0) + w * dt;
        const tx = seg.c[0] + seg.R * Math.sin(seg.ang) - pos[0];
        const ty = seg.c[1] + seg.R * Math.cos(seg.ang) - pos[1];
        const tan = [seg.dir * Math.cos(seg.ang) * seg.v, -seg.dir * Math.sin(seg.ang) * seg.v];
        des[0] = tan[0] + 0.8 * tx;
        des[1] = tan[1] + 0.8 * ty;
        des[2] = Math.max(-2, Math.min(2, (Math.min(seg.alt, CEILING) - pos[2]) * 0.8));
        orbitTime += dt;
        done = seg.swept >= seg.sweep;
      } else {
        if (seg.markGoto != null && !seg.to) {
          // Target the estimate refined by the orbit, not the coarse one from the first detection.
          const est = estimate(t);
          seg.c = [est.e, est.n];
          seg.to = [est.e + MARK_STANDOFF * Math.sin(seg.markGoto * D2R), est.n + MARK_STANDOFF * Math.cos(seg.markGoto * D2R), OBS_ALT];
          if (plan[pi + 1] && plan[pi + 1].markSeg) plan[pi + 1].c = seg.c;
        }
        const tz = Math.min(seg.to[2], CEILING); // hard ceiling filter on the command
        const dx = seg.to[0] - pos[0];
        const dy = seg.to[1] - pos[1];
        const dz = tz - pos[2];
        const dh = Math.hypot(dx, dy);
        const vh = Math.min(seg.v, dh * 0.8);
        if (dh > 1e-3) {
          des[0] = (dx / dh) * vh;
          des[1] = (dy / dh) * vh;
        }
        des[2] = Math.max(-(seg.vz || 2), Math.min(seg.vz || 2, dz * 0.8));
        done = dh < 0.5 && Math.abs(dz) < 0.3;
        if (seg.cmdAlt > CEILING && !ceilingEvent && pos[2] > CEILING - 0.4) {
          ev(t, 'warn', 'ceiling', `Lệnh độ cao ${seg.cmdAlt} m bị chặn: khóa trần ${CEILING} m`);
          ceilingEvent = true;
        }
      }
      for (let k = 0; k < 3; k++) vel[k] += (des[k] - vel[k]) * Math.min(1, dt / 0.7);
      for (let k = 0; k < 3; k++) pos[k] += vel[k] * dt;
      pos[2] = Math.max(0, Math.min(CEILING, pos[2]));
      if (pos[2] === 0 && vel[2] < 0) vel[2] = 0;

      const hspeed = Math.hypot(vel[0], vel[1]);
      let targetHd = hd;
      let targetTilt = CAMERA.tilt;
      if (seg.roi && seg.c) {
        // Region-of-interest: nose and gimbal locked on the estimated source.
        const de = seg.c[0] - pos[0];
        const dn = seg.c[1] - pos[1];
        targetHd = Math.atan2(de, dn) / D2R;
        targetTilt = Math.max(5, Math.min(75, Math.atan2(Math.hypot(de, dn), Math.max(1, pos[2] - 4)) / D2R));
      } else if (mode === 'SEMI' && seg.kind === 'hold') targetHd = windTo + 180;
      else if (hspeed > 0.6) targetHd = Math.atan2(vel[0], vel[1]) / D2R;
      const dHd = wrap180(targetHd - hd);
      hd = (hd + Math.max(-50 * dt, Math.min(50 * dt, dHd)) + 360) % 360;
      camTilt += Math.max(-25 * dt, Math.min(25 * dt, targetTilt - camTilt));

      if (done) {
        if (seg.final && !finalDone) finalDone = true;
        if (seg.kind === 'orbit') {
          const est = estimate(t);
          ev(t, 'info', 'observe', `Hoàn tất quan sát bao quát: nguồn ước lượng ±${est.r.toFixed(1)} m, bay tới để đánh dấu`);
        }
        if (seg.kind === 'track') {
          nGas += 1;
          const sGps = GPS95 / 2.45;
          // Gas-only localisation is coarse: 4.5 m covers 10 of 14 simulated leak cases (2.4-10 m errors);
          // when the leak plume overlaps the smoke plume the tracker can follow the wrong one (28-31 m).
          const sLoc = 4.5;
          const r = 2.45 * Math.hypot(sGps, sLoc);
          const label = `Nguồn khí độc #${nGas}`;
          const at = seg.front || seg.best;
          const [mlon, mlat] = G.toLL(at.e, at.n);
          cpPoints.push({ label, e: at.e, n: at.n, kind: 'gas' });
          ev(t, 'mark', 'checkpoint', `Đánh dấu checkpoint ${label.toLowerCase()} ±${r.toFixed(0)} m (ước lượng thô theo nồng độ khí, không thấy khói)`, {
            label, kind_src: 'gas', lat: +mlat.toFixed(7), lon: +mlon.toFixed(7), r: +r.toFixed(2), alt: TRACK_ALT,
          });
          emitZones(t);
        }
        if (seg.markSeg && !mark) {
          // Near-nadir view of the smoke base from the measured pose. GPS error is a shared bias;
          // the local term covers altitude, gimbal, yaw, pixel noise and how sharply the smoke
          // base can be pinned visually (assumed 0.25 m).
          const sGps = GPS95 / 2.45;
          const h = pos[2];
          const D = MARK_STANDOFF;
          const ray = Math.atan2(D, h);
          const sLoc = Math.sqrt((Math.tan(ray) * 0.05) ** 2 + (h / Math.cos(ray) ** 2) ** 2 * ((0.3 * D2R) ** 2 + (1.45 / 500) ** 2) +
            (D * 1.0 * D2R) ** 2 + 0.25 ** 2);
          const sig = Math.hypot(sGps, sLoc);
          const e = SOURCE.e + sGps * g() + sLoc * g();
          const n = SOURCE.n + sGps * g() + sLoc * g();
          mark = { e, n, r: 2.45 * sig };
          const [mlon, mlat] = G.toLL(e, n);
          ev(t, 'mark', 'checkpoint', `Đánh dấu checkpoint nguồn khói ±${mark.r.toFixed(2)} m (GPS ±${GPS95 * 100} cm)`, {
            label: 'Nguồn khói #1', kind_src: 'smoke', lat: +mlat.toFixed(7), lon: +mlon.toFixed(7), r: +mark.r.toFixed(2), alt: +h.toFixed(1),
          });
          cpPoints.push({ label: 'Nguồn khói #1', e, n, kind: 'smoke' });
          emitZones(t);
        }
        pi += 1;
        segT = 0;
      }

      const airborne = pos[2] > 0.3;

      // Ground station baseline, refreshed every 10 s over LoRa.
      if (Math.abs(t % 10) < 1e-6) {
        const b = baseline();
        base = {
          pm25: b.pm25 + 2 * Math.sin(t / 200) + 0.8 * g(),
          pm10: b.pm10 + 3 * Math.sin(t / 200) + 1.2 * g(),
          co: b.co + 0.03 * g(),
          no2: b.no2 + 0.6 * g(),
          so2: b.so2 + 0.3 * g(),
          voc: b.voc + 4 * g(),
          temp: b.temp + 0.002 * t + 0.05 * g(),
          rh: b.rh - 0.002 * t + 0.2 * g(),
        };
        if (t === 0) {
          ev(t, 'info', 'calib', 'Đối chuẩn với trạm IoT nền qua LoRa trước ca bay');
        }
      }

      // Sampled air: true field -> first-order sensor lag -> noise -> lag compensation.
      const c = plume(pos[0], pos[1], pos[2], windTo, windSpd) * (0.75 + 0.5 * R());
      const cLeak = plume(pos[0], pos[1], pos[2], windTo, windSpd, LK, LK.q) * (0.7 + 0.6 * R());
      const read = {};
      const raw = {};
      for (const k of Object.keys(SENSOR_TAU)) {
        const tau = SENSOR_TAU[k];
        const truth = base[k] + c * PLUME_GAIN[k] + cLeak * LEAK_GAIN[k];
        lag[k] += (truth - lag[k]) * Math.min(1, dt / tau);
        const meas = lag[k] + SENSOR_NOISE[k] * g();
        raw[k] = meas;
        sm[k] += (meas - sm[k]) * 0.35;
        smHist[k].push(sm[k]);
        if (smHist[k].length > 5) smHist[k].shift();
        const deriv = (sm[k] - smHist[k][0]) / ((smHist[k].length - 1 || 1) * dt);
        const est = Math.max(0, sm[k] + tau * deriv);
        comp[k] += (est - comp[k]) * 0.4;
        read[k] = comp[k];
      }
      const temp = base.temp + c * 0.004 - pos[2] * 0.0065 + 0.08 * g();
      const rh = base.rh - c * 0.01 + 0.3 * g();

      const score = Math.max(...Object.keys(ANOM).map((k) => (read[k] - base[k]) / ANOM[k]));
      lastScore = score;
      const anomaly = score > 1;
      anomalyRun = anomaly ? anomalyRun + dt : 0;
      if (anomaly) anomalyPts.push([pos[0], pos[1]]);
      if (anomalyRun >= 2 && t - lastAnomalyEvent > 30) {
        ev(t, 'alert', 'anomaly',
          `Bất thường: PM2.5 ${read.pm25.toFixed(0)} µg/m³ (nền ${base.pm25.toFixed(0)}), CO ${read.co.toFixed(2)} ppm, VOC ${read.voc.toFixed(0)} ppb (nền ${base.voc.toFixed(0)}), SO₂ ${read.so2.toFixed(1)} ppb`);
        lastAnomalyEvent = t;
      }
      // Gas trigger: anomaly on the planned route, away from any source already marked.
      const onRoute = mode === 'AUTO' && seg.kind === 'goto' && seg.phase.startsWith('Khảo sát');
      const nearKnown = cpPoints.some((p) => Math.hypot(p.e - pos[0], p.n - pos[1]) < 90) || (firstSmoke != null && !mark);
      if (anomalyRun >= 2 && onRoute && !nearKnown && !trackQueued) {
        trackQueued = true;
        plan.splice(pi, 0, { kind: 'track', mode: 'AUTO', phase: 'Dí theo vệt khí độc: ngược gió, zigzag khi mất vệt' });
        ev(t, 'alert', 'gas', `Phát hiện khí độc trên tuyến (VOC +${(read.voc - base.voc).toFixed(0)} ppb, SO₂ +${(read.so2 - base.so2).toFixed(1)} ppb): rời tuyến, dí theo vệt khí`);
      }

      // Battery (6S, 8000 mAh).
      let I = 0.4;
      if (armed) I = airborne ? 17 + 1.6 * hspeed + 5 * Math.max(vel[2], 0) - 2 * Math.max(-vel[2], 0) + 0.4 * g() : 1.2;
      mah += (I * dt) / 3.6;
      const soc = soc0 - mah / CAPACITY_MAH;
      const volt = 6 * (3.42 + 0.78 * soc) - 0.018 * I;
      if (!half && soc < 0.5) {
        ev(t, 'warn', 'battery', 'Pin còn 50%');
        half = true;
      }

      // Perception: smoke from the RGB camera (Edge AI), hotspot from the MLX90640.
      let smoke = null;
      let hot = null;
      let grid = null;
      const rel = toBody(SOURCE.e - pos[0], SOURCE.n - pos[1], hd);
      if (pos[2] > 2) {
        grid = smokeGrid(pos, hd, windTo, windSpd, camTilt);
        let mx = 0, x0 = 1, y0 = 1, x1 = 0, y1 = 0;
        for (let r = 0; r < GRID_ROWS; r++) {
          for (let c = 0; c < GRID_COLS; c++) {
            const dd = grid[r * GRID_COLS + c];
            mx = Math.max(mx, dd);
            if (dd >= 35) {
              x0 = Math.min(x0, c / GRID_COLS); x1 = Math.max(x1, (c + 1) / GRID_COLS);
              y0 = Math.min(y0, r / GRID_ROWS); y1 = Math.max(y1, (r + 1) / GRID_ROWS);
            }
          }
        }
        if (mx >= 35) {
          smoke = {
            conf: Math.min(0.97, 0.5 + 0.45 * (mx / 100) + 0.03 * g()),
            box: [x0, y0, x1, y1].map((v) => +v.toFixed(4)),
            dist: Math.hypot(SOURCE.e - pos[0], SOURCE.n - pos[1]),
            bearing: (Math.atan2(SOURCE.e - pos[0], SOURCE.n - pos[1]) / D2R + 360) % 360,
          };
        }
        const q = project(rel.f, rel.r, pos[2], camTilt - 15, THERMAL.hfov, THERMAL.vfov); // co-mounted, 15 deg below camera axis
        if (q) {
          const fill = Math.min(1, (1 / (0.03 * q.range)) ** 2);
          hot = { max: 32 + 128 * fill + 1.5 * g(), u: q.u, v: q.v, range: q.range };
        }
      }
      if (smoke && firstSmoke == null) {
        firstSmoke = t;
        ev(t, 'alert', 'smoke',
          `Edge AI phát hiện khói (tin cậy ${smoke.conf.toFixed(2)}), hướng ${smoke.bearing.toFixed(0)}°, ~${smoke.dist.toFixed(0)} m`);
      }
      if (firstSmoke != null && !observeQueued && mode === 'AUTO') {
        // Pause the survey: climb, move upwind of the plume and circle it with the camera on the source.
        observeQueued = true;
        const est = estimate(t);
        const wf = windTo + 180;
        const cand = [wf + 90, wf - 90].map((b) => ({
          b, e: est.e + OBS_R * Math.sin(b * D2R), n: est.n + OBS_R * Math.cos(b * D2R),
        }));
        cand.sort((a, b) => Math.hypot(a.e - pos[0], a.n - pos[1]) - Math.hypot(b.e - pos[0], b.n - pos[1]));
        const start = cand[0];
        const dir = wrap180(wf - start.b) > 0 ? 1 : -1;
        const c = [est.e, est.n];
        plan.splice(pi, 0,
          { kind: 'goto', to: [start.e, start.n, OBS_ALT], v: 4, vz: 2, mode: 'AUTO', roi: true, c,
            phase: `Phát hiện khói: lên ${OBS_ALT} m quan sát bao quát` },
          { kind: 'orbit', c, R: OBS_R, alt: OBS_ALT, ang: start.b * D2R, dir, sweep: Math.PI, v: 3, mode: 'AUTO', roi: true,
            phase: 'Bay vòng phía đầu gió, camera khóa vào nguồn' },
          { kind: 'goto', to: null, markGoto: wf, v: 3, vz: 2, mode: 'AUTO', roi: true, c,
            phase: 'Tới sát nguồn, hạ gimbal gần thẳng đứng' },
          { kind: 'hold', dur: 4, mode: 'AUTO', roi: true, c, markSeg: true, phase: 'Đánh dấu checkpoint nguồn khói' });
        ev(t, 'info', 'observe', `Tạm dừng khảo sát: lên ${OBS_ALT} m, bay nửa vòng bán kính ${OBS_R} m phía đầu gió để nhìn bao quát cột khói`);
      }
      if (hot && hot.max > 60 && !firstHot) {
        firstHot = true;
        ev(t, 'alert', 'thermal', `Ảnh nhiệt: điểm nóng ${hot.max.toFixed(0)} °C`);
      }

      // Source estimate (simulated estimator output: shrinking radius after first detection).
      let src = null;
      const est = estimate(t);
      if (est) {
        const r = est.r;
        const [lon, lat] = G.toLL(est.e, est.n);
        src = { lon, lat, r };
        if (!warnEvent && r < 8) {
          ev(t, 'alert', 'warning', 'Vùng ảnh hưởng cuối hướng gió chạm Khu dân cư (giả định), cách nguồn ~170 m');
          warnEvent = true;
        }
      }
      if (seg.final && done) {
        ev(t, 'info', 'source', 'Đo khí tại chỗ xác nhận nguồn: PM2.5 và CO vượt mức nền');
      }

      const [lon, lat] = G.toLL(pos[0] + 0.05 * g(), pos[1] + 0.05 * g());
      const dHome = Math.hypot(pos[0], pos[1]);
      const fps = Math.min(24.8, Math.max(20.3, 22.5 + 1.0 * g()));
      samples.push({
        t: round(t, 1),
        lat: round(lat, 7),
        lon: round(lon, 7),
        alt: round(pos[2], 2),
        cmd_alt: seg.cmdAlt ? seg.cmdAlt : null,
        heading: round(hd, 1),
        cam_tilt: round(camTilt, 1),
        roi: !!seg.roi,
        track_mode: seg.kind === 'track' ? seg.tm || 'surge' : null,
        speed: round(hspeed, 2),
        vz: round(vel[2], 2),
        mode,
        phase: seg.phase,
        armed,
        battery_pct: round(soc * 100, 1),
        voltage: round(volt, 2),
        current: round(I, 1),
        mah: round(mah, 0),
        sats: 16 + Math.round(2 * Math.sin(t / 90)),
        hdop: round(0.7 + 0.1 * Math.sin(t / 50), 2),
        rssi: round(-38 - 22 * Math.log10(Math.hypot(dHome, pos[2]) + 1) + 1.5 * g(), 0),
        dist_home: round(dHome, 1),
        flow_lpm: round(Math.min(2, Math.max(1, 1.5 + 0.015 * hspeed + 0.03 * g())), 2),
        ai_fps: round(fps, 1),
        wind_dir: round(((windTo + 180 + 6 * g()) % 360 + 360) % 360, 0),
        wind_spd: round(windSpd + 0.3 * g(), 1),
        pm25: round(read.pm25, 1),
        pm10: round(read.pm10, 1),
        co: round(read.co, 2),
        no2: round(read.no2, 1),
        so2: round(read.so2, 1),
        voc: round(read.voc, 0),
        temp: round(temp, 1),
        rh: round(rh, 1),
        pm25_raw: round(raw.pm25, 1),
        co_raw: round(raw.co, 2),
        base_pm25: round(base.pm25, 1),
        base_pm10: round(base.pm10, 1),
        base_co: round(base.co, 2),
        base_no2: round(base.no2, 1),
        base_so2: round(base.so2, 1),
        base_voc: round(base.voc, 0),
        anomaly,
        smoke_conf: smoke ? round(smoke.conf, 2) : null,
        smoke_box: smoke ? smoke.box : null,
        smoke_grid: grid,
        smoke_dist: smoke ? round(smoke.dist, 1) : null,
        smoke_bearing: smoke ? round(smoke.bearing, 0) : null,
        hot_max: hot ? round(hot.max, 1) : round(34 + 0.6 * g(), 1),
        hot_u: hot ? round(hot.u, 3) : null,
        hot_v: hot ? round(hot.v, 3) : null,
        hot_range: hot ? round(hot.range, 1) : null,
        src_lat: src ? round(src.lat, 7) : null,
        src_lon: src ? round(src.lon, 7) : null,
        src_r: src ? round(src.r, 1) : null,
      });
    }

    const ll = (p) => G.toLL(p.e, p.n);
    const [hLon, hLat] = G.toLL(0, 0);
    const [sLon, sLat] = ll(STATION);
    const [tLon, tLat] = ll(SOURCE);
    return {
      meta: {
        name: 'Chuyến khảo sát mô phỏng - khuôn viên HCMUTE (giả lập)',
        simulated: true,
        origin: ORIGIN,
        home: { lat: hLat, lon: hLon },
        ceiling: CEILING,
        geofence: { lat: hLat, lon: hLon, radius: GEOFENCE_R },
        station: { lat: sLat, lon: sLon, name: 'Trạm IoT nền (LoRa)' },
        residential: { name: 'Khu dân cư (giả định)', polygon: RESIDENTIAL.map(([e, n]) => G.toLL(e, n)) },
        trueSource: { lat: tLat, lon: tLon, h: SOURCE.h },
        trueLeak: (() => { const [lo, la] = ll(LK); return { lat: la, lon: lo, h: LK.h }; })(),
        camera: CAMERA,
        grid: { cols: GRID_COLS, rows: GRID_ROWS },
        thermal: THERMAL,
        capacity_mAh: CAPACITY_MAH,
      },
      samples,
      events: events.sort((a, b) => a.t - b.t),
    };
  }

  function modeName(m) {
    return { MANUAL: 'Điều khiển tay', SEMI: 'Bán tự động', AUTO: 'Tự động' }[m] || m;
  }

  global.UAVSIM = { generate, makeGeo, project, toBody, modeName, D2R };
})(window);
