// ② Fire-circle checkpoint localisation (SIMULATION).
// A UAV searches the competition field, sees fire circles through a gimbal camera, projects each
// detection to the ground with its *measured* pose (GPS error ±50 cm by default) and merges the
// sightings into checkpoints (uav_core.mission.sightings: merge 1.0 m, trusted after 3 sightings).
// With the gimbal strategy the camera tilts up to look far while searching, then the UAV flies over
// a confirmed circle and tilts straight down to mark it, where the projection error is smallest.
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const D2R = Math.PI / 180;

  // ---- field (ros2_ws/src/uav_sim/uav_sim/field.py, rulebook 27/02/2026) ----
  const FIELD = { L: 24, W: 12, safe: 3.5, helipad: 1.5 };
  const HX = FIELD.L - 1 - FIELD.helipad / 2;
  const HY = FIELD.W / 2;
  const TARGETS = [
    { label: 'F1', color: 'red', pts: 20, d: 1.0 },
    { label: 'F2', color: 'red', pts: 20, d: 1.0 },
    { label: 'F3', color: 'yellow', pts: 30, d: 0.6 },
    { label: 'F4', color: 'yellow', pts: 30, d: 0.6 },
    { label: 'F5', color: 'blue', pts: 50, d: 0.4 },
  ];
  const GATES = [[FIELD.L - 7.5, FIELD.W - 2.5], [FIELD.L - 17.5, FIELD.W - 2.5], [FIELD.L - 17.5, 2.5], [FIELD.L - 7.5, 2.5]];
  const COLOR_VI = { red: 'Đỏ', yellow: 'Vàng', blue: 'Xanh' };
  const COLOR_CSS = { red: '#ef4444', yellow: '#eab308', blue: '#4f46e5' };
  // Assumed field origin for exported GPS checkpoints (set to the real field corner on site).
  const ORIGIN = { lat: 10.8505, lon: 106.7718 };

  // ---- camera and sensors ----
  const CAM = { w: 640, h: 480, f: 500 }; // uav_core CameraConfig.f_px default; real value from calibration
  const ALT = 4.0; // rulebook autonomous band 3-5 m
  const PLINTH = 0.1;
  const SIGMA_PX = 1.45; // gives the 1.82 px mean centre error measured on the 54 test frames
  const P_COLOR_OK = 0.951; // fitted HSV ranges, 85 held-out frames (config/README.md)
  const P_DETECT = 0.92; // assumed per-frame detection probability
  const SIGMA_ALT = 0.05, SIGMA_YAW = 1.0 * D2R, SIGMA_TILT = 0.3 * D2R; // assumed
  const GPS_TAU = 60; // s, GPS error is a slowly drifting bias, not white noise
  const MERGE_M = 1.0, MIN_COUNT = 3; // MissionConfig.search.sighting_merge_m / sighting_min_count
  const MARK_TILT = 12; // deg: a sighting counts towards marking only when the ray is this close to nadir

  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function layout(kind) {
    if (kind === 'q') {
      const f1x = HX - FIELD.helipad / 2 - 8, f2x = f1x - 2.5;
      const xy = { F1: [f1x, HY], F2: [f2x, HY], F3: [f2x, HY - 2.5], F4: [f2x, HY + 2.5], F5: [f2x - 2.5, HY] };
      return TARGETS.map((t) => ({ ...t, x: xy[t.label][0], y: xy[t.label][1] }));
    }
    // random_layout(): fire area, >= 1 m apart edge to edge, clear of gates and field edges
    const R = rng(kind === 'r1' ? 11 : 29);
    const placed = [];
    for (const t of TARGETS) {
      const r = t.d / 2;
      for (let k = 0; k < 10000; k++) {
        const x = 4.5 + 1 + r + 1 + R() * (FIELD.L - FIELD.safe - 1 - (4.5 + 1) - 2 * (r + 1));
        const y = 1 + r + R() * (FIELD.W - 2 - 2 * r);
        if (placed.every((p) => Math.hypot(p.x - x, p.y - y) >= r + p.d / 2 + 1) && GATES.every(([gx, gy]) => Math.hypot(gx - x, gy - y) >= r + 1.8)) {
          placed.push({ ...t, x, y });
          break;
        }
      }
    }
    return placed;
  }

  // ---- camera geometry: forward, right, optical axis, image-up for yaw psi and tilt th ----
  function axes(psi, th) {
    const fwd = [Math.cos(psi), Math.sin(psi), 0];
    const right = [Math.sin(psi), -Math.cos(psi), 0];
    const o = [Math.sin(th) * fwd[0], Math.sin(th) * fwd[1], -Math.cos(th)];
    const up = [Math.cos(th) * fwd[0], Math.cos(th) * fwd[1], Math.sin(th)];
    return { right, o, up };
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function toPixel(pose, P) {
    const A = axes(pose.psi, pose.th);
    const d = [P[0] - pose.x, P[1] - pose.y, P[2] - pose.z];
    const zc = dot(d, A.o);
    if (zc <= 0.05) return null;
    return { u: CAM.w / 2 + (CAM.f * dot(d, A.right)) / zc, v: CAM.h / 2 - (CAM.f * dot(d, A.up)) / zc, zc };
  }
  function toGround(pose, u, v, z = PLINTH, maxRange = 25) {
    const A = axes(pose.psi, pose.th);
    const a = (u - CAM.w / 2) / CAM.f, b = (v - CAM.h / 2) / CAM.f;
    const dir = [0, 1, 2].map((k) => A.o[k] + a * A.right[k] - b * A.up[k]);
    if (dir[2] >= -1e-3) return null;
    let t = (z - pose.z) / dir[2];
    const hr = Math.hypot(dir[0], dir[1]) * t;
    if (hr > maxRange) t *= maxRange / hr;
    return [pose.x + dir[0] * t, pose.y + dir[1] * t];
  }

  // ---- simulation ----
  function simulate(opts) {
    const R = rng(4242 + (opts.strategy === 'nadir' ? 1 : 0) + Math.round(opts.gps * 100));
    const g = () => { let u = 0; while (!u) u = R(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * R()); };
    const targets = layout(opts.layout);
    const sGps = opts.gps / 2.45; // per-axis sigma from a 95 % horizontal radius
    const dt = 0.1;
    const frames = [], events = [], sightings = [];
    const clusters = [];
    const ev = (t, kind, text) => events.push({ t: +t.toFixed(1), kind, text });

    let x = HX, y = HY, z = 0, psi = Math.PI, th = 0, vx = 0, vy = 0;
    let gpsE = [g() * sGps, g() * sGps];
    let state = 'TAKEOFF', wp = 0, target = null, markT = 0, seen = new Set();
    const lanes = opts.strategy === 'nadir'
      ? [[21, 2], [5, 2], [5, 6], [21, 6], [21, 10], [5, 10]]
      : [[21, 4], [5, 4], [5, 8], [21, 8]];
    ev(0, 'info', 'Cất cánh từ bãi đáp lên 4 m');

    for (let t = 0; t < 240; t += dt) {
      // GPS bias as first-order Gauss-Markov
      const k = Math.exp(-dt / GPS_TAU);
      gpsE = gpsE.map((e) => e * k + sGps * Math.sqrt(1 - k * k) * g());

      // guidance
      let goal = null, speed = 1.0, thGoal = 0;
      if (state === 'TAKEOFF') {
        z = Math.min(ALT, z + 1.2 * dt);
        if (z >= ALT - 0.01) { state = 'SEARCH'; ev(t, 'info', opts.strategy === 'nadir' ? 'Tìm kiếm: bay 3 làn, camera nhìn thẳng xuống' : 'Tìm kiếm: bay 2 làn, gimbal quét nghiêng 0-50°'); }
      } else if (state === 'SEARCH') {
        goal = lanes[wp];
        thGoal = opts.strategy === 'nadir' ? 0 : (25 - 25 * Math.cos((2 * Math.PI * t) / 5)) * D2R;
        const pending = clusters.find((c) => !c.marked && !c.dropped && c.count >= MIN_COUNT);
        if (pending) {
          state = 'APPROACH';
          target = pending;
          ev(t, 'info', `Xác nhận vòng ${COLOR_VI[pending.color]} (≥${MIN_COUNT} lần thấy) → bay tới, hạ gimbal để đánh dấu`);
        } else if (Math.hypot(goal[0] - x, goal[1] - y) < 0.3) {
          wp++;
          if (wp >= lanes.length) { state = 'RETURN'; ev(t, 'info', 'Hết vùng tìm kiếm → quay về bãi đáp'); }
        }
      } else if (state === 'APPROACH') {
        goal = [target.x, target.y];
        speed = 0.8;
        const D = Math.hypot(target.x - x, target.y - y);
        thGoal = Math.min(60 * D2R, Math.atan2(D, z - PLINTH));
        if (D < 0.25) { state = 'MARK'; markT = t; target.nadirAtStart = target.nadir; }
      } else if (state === 'MARK') {
        goal = [x, y];
        thGoal = 0;
        if (target.nadir - target.nadirAtStart >= 3 && t - markT > 1.5) {
          target.marked = t;
          state = 'SEARCH';
          ev(t, 'mark', `Đánh dấu checkpoint ${COLOR_VI[target.color]} ±${(2.45 * target.sigma()).toFixed(2)} m`);
        } else if (t - markT > 8) {
          target.dropped = true; // nothing seen from overhead: forget it, as SightingMap.forget does
          state = 'SEARCH';
          ev(t, 'info', `Không thấy lại vòng ${COLOR_VI[target.color]} từ trên xuống → bỏ điểm này`);
        }
      } else if (state === 'RETURN') {
        goal = [HX, HY];
        if (Math.hypot(HX - x, HY - y) < 0.15) { state = 'LAND'; ev(t, 'info', 'Hạ cánh'); }
      } else if (state === 'LAND') {
        z = Math.max(0, z - 0.7 * dt);
        if (z <= 0) { frames.push(frame(t)); break; }
      }

      if (goal) {
        const dx = goal[0] - x, dy = goal[1] - y, d = Math.hypot(dx, dy);
        const v = Math.min(speed, d * 1.2);
        const dvx = d > 1e-3 ? (dx / d) * v : 0, dvy = d > 1e-3 ? (dy / d) * v : 0;
        vx += (dvx - vx) * Math.min(1, dt / 0.6);
        vy += (dvy - vy) * Math.min(1, dt / 0.6);
        x += vx * dt;
        y += vy * dt;
        if (d > 0.4) {
          const want = Math.atan2(dy, dx);
          let dpsi = ((want - psi + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
          psi += Math.max(-90 * D2R * dt, Math.min(90 * D2R * dt, dpsi));
        }
      }
      th += Math.max(-40 * D2R * dt, Math.min(40 * D2R * dt, thGoal - th));

      // perception and localisation, 10 Hz
      const pose = { x, y, z, psi, th };
      const dets = [];
      if (z > 1.5) {
        for (const T of targets) {
          const p = toPixel(pose, [T.x, T.y, PLINTH]);
          if (!p) continue;
          const rpx = (CAM.f * (T.d / 2)) / p.zc;
          if (p.u < 0 || p.u > CAM.w || p.v < 0 || p.v > CAM.h || rpx < 4 || R() > P_DETECT) continue;
          const u = p.u + SIGMA_PX * g(), v = p.v + SIGMA_PX * g();
          let color = T.color;
          if (R() > P_COLOR_OK) color = ['red', 'yellow', 'blue'].filter((c) => c !== T.color)[Math.floor(R() * 2)];
          dets.push({ u, v, r: rpx, color, truth: T.label });
          // measured pose -> ground
          const meas = { x: x + gpsE[0], y: y + gpsE[1], z: z + SIGMA_ALT * g(), psi: psi + SIGMA_YAW * g(), th: th + SIGMA_TILT * g() };
          const gp = toGround(meas, u, v);
          if (!gp) continue;
          const D = Math.hypot(gp[0] - meas.x, gp[1] - meas.y);
          const h = Math.max(0.5, meas.z - PLINTH);
          const ray = Math.atan2(D, h);
          // per-sighting sigma without the shared GPS bias
          const sLoc = Math.sqrt((Math.tan(ray) * SIGMA_ALT) ** 2 + (h / Math.cos(ray) ** 2) ** 2 * (SIGMA_TILT ** 2 + (SIGMA_PX / CAM.f) ** 2) + (D * SIGMA_YAW) ** 2);
          const s = { t, x: gp[0], y: gp[1], color, sLoc, tilt: ray / D2R, truth: T.label };
          sightings.push(s);
          observe(s);
          if (!seen.has(T.label)) {
            seen.add(T.label);
            ev(t, 'see', `Thấy vòng ${COLOR_VI[color]} lần đầu: cách ${D.toFixed(1)} m, gimbal ${(th / D2R).toFixed(0)}°`);
          }
        }
      }
      if (Math.round(t * 10) % 2 === 0) frames.push(frame(t, dets));
    }

    // SightingMap.observe with two changes: inverse-variance weights (a tilted camera makes sightings
    // unequal) and a colour vote per spot instead of one spot per colour, so the ~5 % colour errors
    // do not pile up into ghost circles of the wrong colour at the same place.
    function observe(s) {
      const sTot = Math.sqrt(s.sLoc ** 2 + sGps ** 2);
      const same = clusters.filter((c) => !c.dropped &&
        Math.hypot(c.x - s.x, c.y - s.y) < Math.max(MERGE_M, 2.45 * Math.hypot(sTot, c.sigma())));
      if (!same.length) {
        clusters.push(makeCluster(s));
        return;
      }
      const c = same.reduce((a, b) => (Math.hypot(a.x - s.x, a.y - s.y) < Math.hypot(b.x - s.x, b.y - s.y) ? a : b));
      const w = 1 / s.sLoc ** 2;
      c.x = (c.x * c.w + s.x * w) / (c.w + w);
      c.y = (c.y * c.w + s.y * w) / (c.w + w);
      c.w += w;
      c.count++;
      if (s.tilt <= MARK_TILT) c.nadir++;
      c.truth[s.truth] = (c.truth[s.truth] || 0) + 1;
      c.votes[s.color] = (c.votes[s.color] || 0) + 1;
      c.color = Object.entries(c.votes).sort((a, b) => b[1] - a[1])[0][0];
    }
    function makeCluster(s) {
      return {
        id: clusters.length + 1, color: s.color, x: s.x, y: s.y, w: 1 / s.sLoc ** 2, count: 1,
        nadir: s.tilt <= MARK_TILT ? 1 : 0, marked: null, dropped: false, truth: { [s.truth]: 1 }, votes: { [s.color]: 1 },
        sigma() { return Math.sqrt(1 / this.w + sGps ** 2); },
      };
    }
    function frame(t, dets = []) {
      return {
        t, x, y, z, psi, th, state, dets, nS: sightings.length,
        clusters: clusters.map((c) => ({ id: c.id, color: c.color, x: c.x, y: c.y, r95: 2.45 * c.sigma(), count: c.count, marked: c.marked != null && c.marked <= t, dropped: c.dropped })),
      };
    }

    const marks = clusters.filter((c) => c.marked != null).map((c) => {
      const truth = Object.entries(c.truth).sort((a, b) => b[1] - a[1])[0][0];
      const T = targets.find((q) => q.label === truth);
      return { id: c.id, color: c.color, x: c.x, y: c.y, r95: 2.45 * c.sigma(), count: c.count, truth, T, err: Math.hypot(c.x - T.x, c.y - T.y), t: c.marked };
    }).sort((a, b) => a.t - b.t);
    return { targets, frames, events, sightings, marks, dur: frames[frames.length - 1].t, opts };
  }

  // ---- rendering ----
  const st = { sim: null, t: 0, playing: false, speed: 3, i: 0 };

  function frameAt(t) {
    const F = st.sim.frames;
    let lo = 0, hi = F.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (F[m].t <= t) lo = m; else hi = m - 1; }
    return lo;
  }

  function fieldXf(cv) {
    const pad = 30;
    const s = Math.min((cv.width / devicePixelRatio - 2 * pad) / FIELD.L, (cv.height / devicePixelRatio - 2 * pad) / FIELD.W);
    const ox = (cv.width / devicePixelRatio - s * FIELD.L) / 2, oy = (cv.height / devicePixelRatio + s * FIELD.W) / 2;
    return { s, X: (x) => ox + x * s, Y: (y) => oy - y * s };
  }

  function drawField() {
    const cv = $('#field');
    const dpr = devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const { s, X, Y } = fieldXf(cv);
    const sim = st.sim;
    const fi = frameAt(st.t);
    const f = sim.frames[fi];

    // field
    ctx.fillStyle = '#dfe9dc';
    ctx.fillRect(X(0), Y(FIELD.W), FIELD.L * s, FIELD.W * s);
    ctx.fillStyle = '#eaf2e7';
    ctx.fillRect(X(FIELD.L - FIELD.safe), Y(FIELD.W), FIELD.safe * s, FIELD.W * s);
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1;
    for (let gx = 0; gx <= FIELD.L; gx += 2) { ctx.beginPath(); ctx.moveTo(X(gx), Y(0)); ctx.lineTo(X(gx), Y(FIELD.W)); ctx.globalAlpha = 0.25; ctx.stroke(); }
    for (let gy = 0; gy <= FIELD.W; gy += 2) { ctx.beginPath(); ctx.moveTo(X(0), Y(gy)); ctx.lineTo(X(FIELD.L), Y(gy)); ctx.stroke(); }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#475569';
    ctx.lineWidth = 2;
    ctx.strokeRect(X(0), Y(FIELD.W), FIELD.L * s, FIELD.W * s);
    ctx.fillStyle = '#64748b';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('0 m', X(0), Y(0) + 14);
    ctx.textAlign = 'right';
    ctx.fillText('24 m', X(FIELD.L), Y(0) + 14);
    ctx.fillText('Vùng an toàn', X(FIELD.L) - 4, Y(FIELD.W) + 14);
    // helipad + gates
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(X(HX - 0.75), Y(HY + 0.75), 1.5 * s, 1.5 * s);
    ctx.fillStyle = '#334155';
    ctx.font = `700 ${Math.round(s * 0.9)}px Inter, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText('H', X(HX), Y(HY) + s * 0.32);
    for (const [gx, gy] of GATES) {
      ctx.strokeStyle = '#a16207';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(X(gx), Y(gy), 0.8 * s, 0, 2 * Math.PI); ctx.stroke();
    }
    // true circles (only known in simulation)
    for (const T of sim.targets) {
      ctx.fillStyle = COLOR_CSS[T.color];
      ctx.globalAlpha = 0.85;
      ctx.beginPath(); ctx.arc(X(T.x), Y(T.y), (T.d / 2) * s, 0, 2 * Math.PI); ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#0f172a';
      ctx.font = '600 11px Inter, sans-serif';
      ctx.fillText(T.label, X(T.x), Y(T.y) - (T.d / 2) * s - 4);
    }
    // camera footprint
    const pose = { x: f.x, y: f.y, z: Math.max(f.z, 0.3), psi: f.psi, th: f.th };
    const corners = [[0, 0], [CAM.w, 0], [CAM.w, CAM.h], [0, CAM.h]].map(([u, v]) => toGround(pose, u, v, PLINTH, 16)).filter(Boolean);
    if (corners.length === 4 && f.z > 0.5) {
      ctx.fillStyle = 'rgba(56,189,248,.16)';
      ctx.strokeStyle = 'rgba(14,165,233,.9)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      corners.forEach(([cx, cy], i) => (i ? ctx.lineTo(X(cx), Y(cy)) : ctx.moveTo(X(cx), Y(cy))));
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
    // path
    ctx.strokeStyle = 'rgba(15,23,42,.55)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i <= fi; i++) { const q = sim.frames[i]; i ? ctx.lineTo(X(q.x), Y(q.y)) : ctx.moveTo(X(q.x), Y(q.y)); }
    ctx.stroke();
    // sightings so far
    for (const sg of sim.sightings) {
      if (sg.t > st.t) break;
      ctx.fillStyle = COLOR_CSS[sg.color];
      ctx.globalAlpha = sg.tilt <= MARK_TILT ? 0.9 : 0.35;
      ctx.beginPath(); ctx.arc(X(sg.x), Y(sg.y), sg.tilt <= MARK_TILT ? 2.4 : 1.6, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.globalAlpha = 1;
    // clusters / checkpoints
    for (const c of f.clusters) {
      if (c.dropped) continue;
      const confirmed = c.count >= MIN_COUNT;
      ctx.strokeStyle = COLOR_CSS[c.color];
      ctx.lineWidth = c.marked ? 2.5 : 1.5;
      ctx.setLineDash(c.marked ? [] : [5, 4]);
      ctx.globalAlpha = confirmed ? 1 : 0.5;
      ctx.beginPath(); ctx.arc(X(c.x), Y(c.y), c.r95 * s, 0, 2 * Math.PI); ctx.stroke();
      ctx.setLineDash([]);
      if (c.marked) {
        ctx.fillStyle = COLOR_CSS[c.color];
        ctx.globalAlpha = 0.12;
        ctx.fill();
        ctx.globalAlpha = 1;
        // pin
        const px = X(c.x), py = Y(c.y);
        ctx.fillStyle = '#0f172a';
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px - 6, py - 14); ctx.lineTo(px + 6, py - 14); ctx.closePath(); ctx.fill();
        ctx.beginPath(); ctx.arc(px, py - 17, 7, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = '#fff';
        ctx.font = '700 9px Inter, sans-serif';
        ctx.fillText('✓', px, py - 14);
        tagAt(ctx, `${COLOR_VI[c.color]} ±${c.r95.toFixed(2)} m`, px + 10, py - 20);
      }
      ctx.globalAlpha = 1;
    }
    // drone
    const dx = X(f.x), dy = Y(f.y);
    ctx.save();
    ctx.translate(dx, dy);
    ctx.rotate(-f.psi);
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 3;
    const a = 0.32 * s * 1.4;
    ctx.beginPath(); ctx.moveTo(-a, -a); ctx.lineTo(a, a); ctx.moveTo(-a, a); ctx.lineTo(a, -a); ctx.stroke();
    ctx.fillStyle = '#fff';
    for (const [px, py] of [[-a, -a], [a, a], [-a, a], [a, -a]]) { ctx.beginPath(); ctx.arc(px, py, 0.16 * s * 1.4, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
    ctx.fillStyle = '#2563eb';
    ctx.beginPath(); ctx.moveTo(a * 1.5, 0); ctx.lineTo(a * 0.6, -a * 0.4); ctx.lineTo(a * 0.6, a * 0.4); ctx.closePath(); ctx.fill();
    ctx.restore();

    $('#field-legend').innerHTML =
      '<span style="--c:#ef4444">Vòng lửa thật (chỉ biết trong mô phỏng)</span>' +
      '<span style="--c:rgba(15,23,42,.35)">Điểm nhìn thấy: mờ = nhìn nghiêng, đậm = nhìn thẳng xuống</span>' +
      '<span style="--c:transparent;--b:2px dashed #64748b">Vòng nét đứt: cụm chưa đánh dấu (bán kính sai số 95%)</span>' +
      '<span style="--c:#0f172a">Ghim ✓: checkpoint đã đánh dấu</span>' +
      '<span style="--c:rgba(56,189,248,.5)">Vùng camera đang nhìn</span>';
    return f;
  }

  function tagAt(ctx, txt, x, y) {
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'left';
    const w = ctx.measureText(txt).width + 8;
    ctx.fillStyle = 'rgba(255,255,255,.92)';
    ctx.fillRect(x, y - 11, w, 15);
    ctx.fillStyle = '#0f172a';
    ctx.fillText(txt, x + 4, y);
    ctx.textAlign = 'center';
  }

  // First-person view rendered with the same pinhole model the localiser inverts.
  function drawCam(f) {
    const cv = $('#cp-cam');
    const dpr = devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const kx = W / CAM.w, ky = H / CAM.h;
    const pose = { x: f.x, y: f.y, z: Math.max(f.z, 0.25), psi: f.psi, th: f.th };
    const P = (p) => { const q = toPixel(pose, p); return q ? [q.u * kx, q.v * ky] : null; };
    // sky / ground split
    ctx.fillStyle = '#9fb59a';
    ctx.fillRect(0, 0, W, H);
    if (pose.th > 0.01) {
      // image row of the horizon: the ray with zero vertical component
      const hy = Math.max(0, Math.min(H, (CAM.h / 2 - (CAM.f * Math.cos(pose.th)) / Math.sin(pose.th)) * ky));
      if (hy > 0) { ctx.fillStyle = '#cfe3f5'; ctx.fillRect(0, 0, W, hy); }
    }
    const poly = (pts, fill, stroke, lw = 1) => {
      const q = pts.map(P);
      if (q.some((p) => !p)) return;
      ctx.beginPath();
      q.forEach(([u, v], i) => (i ? ctx.lineTo(u, v) : ctx.moveTo(u, v)));
      ctx.closePath();
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
    };
    const seg = (a, b, stroke, lw) => {
      // clip to the camera's front half-space
      const A2 = axes(pose.psi, pose.th);
      const z = (p) => dot([p[0] - pose.x, p[1] - pose.y, p[2] - pose.z], A2.o);
      let za = z(a), zb = z(b);
      if (za < 0.06 && zb < 0.06) return;
      if (za < 0.06) { const k = (0.06 - za) / (zb - za); a = a.map((v, i) => v + (b[i] - v) * k); }
      if (zb < 0.06) { const k = (0.06 - zb) / (za - zb); b = b.map((v, i) => v + (a[i] - v) * k); }
      const pa = P(a), pb = P(b);
      if (!pa || !pb) return;
      ctx.strokeStyle = stroke; ctx.lineWidth = lw;
      ctx.beginPath(); ctx.moveTo(...pa); ctx.lineTo(...pb); ctx.stroke();
    };
    for (let gx = 0; gx <= FIELD.L; gx += 2) seg([gx, 0, 0], [gx, FIELD.W, 0], 'rgba(255,255,255,.18)', 1);
    for (let gy = 0; gy <= FIELD.W; gy += 2) seg([0, gy, 0], [FIELD.L, gy, 0], 'rgba(255,255,255,.18)', 1);
    [[0, 0], [FIELD.L, 0], [FIELD.L, FIELD.W], [0, FIELD.W], [0, 0]].reduce((p, c) => { seg([...p, 0], [...c, 0], '#f8fafc', 2); return c; });
    poly([[HX - 0.75, HY - 0.75, 0.01], [HX + 0.75, HY - 0.75, 0.01], [HX + 0.75, HY + 0.75, 0.01], [HX - 0.75, HY + 0.75, 0.01]], '#e2e8f0', '#64748b');
    for (const T of st.sim.targets) {
      const pts = [];
      for (let k = 0; k < 28; k++) pts.push([T.x + (T.d / 2) * Math.cos((k / 28) * 2 * Math.PI), T.y + (T.d / 2) * Math.sin((k / 28) * 2 * Math.PI), PLINTH]);
      poly(pts, COLOR_CSS[T.color], 'rgba(0,0,0,.25)');
    }
    // detections
    ctx.font = '600 10.5px Inter, sans-serif';
    for (const d of f.dets) {
      const u = d.u * kx, v = d.v * ky, r = Math.max(6, d.r * kx * 1.15);
      ctx.strokeStyle = '#a3e635';
      ctx.lineWidth = 2;
      ctx.strokeRect(u - r, v - r, 2 * r, 2 * r);
      const txt = COLOR_VI[d.color];
      const w = ctx.measureText(txt).width + 8;
      ctx.fillStyle = 'rgba(26,46,5,.85)';
      ctx.fillRect(u - r, v - r - 15, w, 14);
      ctx.fillStyle = '#d9f99d';
      ctx.textAlign = 'left';
      ctx.fillText(txt, u - r + 4, v - r - 4);
    }
    // HUD
    ctx.strokeStyle = 'rgba(255,255,255,.8)';
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(W / 2 - 9, H / 2); ctx.lineTo(W / 2 + 9, H / 2); ctx.moveTo(W / 2, H / 2 - 9); ctx.lineTo(W / 2, H / 2 + 9); ctx.stroke();
    const STATE_VI = { TAKEOFF: 'CẤT CÁNH', SEARCH: 'TÌM KIẾM', APPROACH: 'TIẾP CẬN', MARK: 'ĐÁNH DẤU', RETURN: 'QUAY VỀ', LAND: 'HẠ CÁNH' };
    ctx.font = '600 11px ui-monospace, Menlo, monospace';
    const lines = [`${STATE_VI[f.state]}`, `ALT ${f.z.toFixed(1)} m  GIMBAL ${(f.th / D2R).toFixed(0)}°`];
    lines.forEach((l, i) => {
      const w = ctx.measureText(l).width + 8;
      ctx.fillStyle = i === 0 && f.state === 'MARK' ? 'rgba(22,163,74,.9)' : 'rgba(15,23,42,.6)';
      ctx.fillRect(6, 6 + i * 17, w, 15);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(l, 10, 17 + i * 17);
    });
    $('#cp-cam-meta').textContent = `640×480 · f = ${CAM.f} px · cao ${ALT} m`;
  }

  function fmtT(t) {
    t = Math.max(0, Math.floor(t));
    return `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`;
  }

  function render() {
    if (!st.sim || $('#field').clientWidth < 50) return; // tab hidden
    const f = drawField();
    drawCam(f);
    const STATE_VI = { TAKEOFF: 'Cất cánh', SEARCH: 'Tìm kiếm', APPROACH: 'Tiếp cận mục tiêu', MARK: 'Đánh dấu (nhìn thẳng xuống)', RETURN: 'Quay về', LAND: 'Hạ cánh' };
    $('#cp-clock').textContent = `${fmtT(st.t)} / ${fmtT(st.sim.dur)}`;
    $('#cp-phase').textContent = STATE_VI[f.state];
    $('#cp-scrub').value = Math.round((st.t / st.sim.dur) * 1000);
    document.querySelectorAll('#cp-events li').forEach((li) => li.classList.toggle('past', +li.dataset.t <= st.t));
    const marks = st.sim.marks.filter((m) => m.t <= st.t);
    $('#cp-body').innerHTML = marks.map((m) => {
      const enough = m.r95 <= m.T.d / 2;
      return `<tr><td><i class="sw" style="background:${COLOR_CSS[m.color]}"></i>${COLOR_VI[m.color]} <small>(${m.truth}, Ø${m.T.d} m)</small></td>` +
        `<td>${m.x.toFixed(2)}, ${m.y.toFixed(2)}</td><td>${m.r95.toFixed(2)} m</td>` +
        `<td class="${m.err <= m.r95 ? 'ok' : 'bad'}">${m.err.toFixed(2)} m</td>` +
        `<td class="${enough ? 'ok' : 'warn'}">${enough ? 'Thả theo GPS' : 'Dẫn tới, căn bằng camera'}</td></tr>`;
    }).join('') || '<tr><td colspan="5" style="color:var(--muted)">Chưa đánh dấu checkpoint nào.</td></tr>';
  }

  function run() {
    const opts = { gps: +$('#gps').value, strategy: $('#strategy').value, layout: $('#layout').value };
    st.sim = simulate(opts);
    st.t = 0;
    $('#cp-events').innerHTML = st.sim.events.map((e) =>
      `<li data-t="${e.t}" class="${e.kind}">${fmtT(e.t)} · ${e.text}</li>`).join('');
    document.querySelectorAll('#cp-events li').forEach((li) => (li.onclick = () => { st.t = +li.dataset.t; render(); }));
    const ms = st.sim.marks;
    const found = new Set(ms.map((m) => m.truth));
    const missed = st.sim.targets.filter((T) => !found.has(T.label)).map((T) => T.label);
    $('#cp-note').innerHTML =
      `Kết quả lượt này: đánh dấu ${ms.length}/${st.sim.targets.length} vòng${missed.length ? ` (sót ${missed.join(', ')})` : ''} trong ${fmtT(st.sim.dur)}. ` +
      `Sai số GPS là độ lệch trôi chậm, nên nhìn nhiều lần không trung bình hết được: bán kính 95% của checkpoint không nhỏ hơn sai số GPS. ` +
      `Vì vậy với vòng nhỏ (Ø0.4 m) checkpoint dùng để dẫn UAV tới, còn căn tâm thả bóng vẫn bằng camera như code hiện tại. ` +
      `Giả định: f = 500 px, nhận diện 92%/khung, nhiễu tâm 1.45 px và đúng màu 95.1% (hai số sau lấy từ kết quả đo).`;
    render();
  }

  function exportCSV() {
    const mLat = 111320, mLon = 111320 * Math.cos(ORIGIN.lat * D2R);
    const rows = [['id', 'color', 'truth_sim', 'x_m', 'y_m', 'lat', 'lon', 'r95_m', 'sightings']].concat(
      st.sim.marks.map((m) => [m.id, m.color, m.truth, m.x.toFixed(3), m.y.toFixed(3), (ORIGIN.lat + m.y / mLat).toFixed(8), (ORIGIN.lon + m.x / mLon).toFixed(8), m.r95.toFixed(3), m.count]));
    download('checkpoints.csv', rows.map((r) => r.join(',')).join('\n'), 'text/csv');
  }
  function exportWPL() {
    const mLat = 111320, mLon = 111320 * Math.cos(ORIGIN.lat * D2R);
    const ll = (x, y) => [(ORIGIN.lat + y / mLat).toFixed(8), (ORIGIN.lon + x / mLon).toFixed(8)];
    const lines = ['QGC WPL 110'];
    const [hl, ho] = ll(HX, HY);
    lines.push(['0', '1', '0', '16', '0', '0', '0', '0', hl, ho, '0', '1'].join('\t'));
    st.sim.marks.forEach((m, i) => {
      const [la, lo] = ll(m.x, m.y);
      lines.push([i + 1, 0, 3, 16, 2, 0, 0, 0, la, lo, ALT.toFixed(1), 1].join('\t')); // NAV_WAYPOINT, hold 2 s, relative alt
    });
    download('checkpoints.waypoints', lines.join('\n') + '\n', 'text/plain');
  }
  function download(name, text, type) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.25, (now - last) / 1000);
    last = now;
    if (st.playing && st.sim && $('#page-checkpoint').classList.contains('on')) {
      st.t += dt * st.speed;
      if (st.t >= st.sim.dur) { st.t = st.sim.dur; st.playing = false; $('#cp-play').textContent = '▶'; }
      render();
    }
    requestAnimationFrame(loop);
  }

  function main() {
    ['gps', 'strategy', 'layout'].forEach((id) => ($('#' + id).onchange = run));
    $('#cp-play').onclick = () => {
      if (st.t >= st.sim.dur) st.t = 0;
      st.playing = !st.playing;
      $('#cp-play').textContent = st.playing ? '❚❚' : '▶';
    };
    $('#cp-start').onclick = () => { st.t = 0; render(); };
    $('#cp-speed').onchange = (e) => (st.speed = +e.target.value);
    $('#cp-scrub').oninput = (e) => { st.t = (e.target.value / 1000) * st.sim.dur; render(); };
    $('#cp-csv').onclick = exportCSV;
    $('#cp-wpl').onclick = exportWPL;
    window.addEventListener('resize', render);
    window.addEventListener('keydown', (e) => {
      if (!$('#page-checkpoint').classList.contains('on') || ['INPUT', 'SELECT'].includes(e.target.tagName)) return;
      if (e.code === 'Space') { e.preventDefault(); $('#cp-play').click(); }
    });
    run();
    const q = new URLSearchParams(location.search).get('t');
    if (q) { st.t = Math.min(+q, st.sim.dur); render(); }
    requestAnimationFrame(loop);
  }

  window.__cp = st;
  main();
})();
