// UAV flight-log monitor: 3D replay, first-person camera with a smoke-density grid,
// telemetry, air quality and events, all on one screen.
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const { makeGeo, modeName, D2R } = window.UAVSIM;

  const METRICS = {
    pm25: { label: 'PM2.5', unit: 'µg/m³', lo: 20, hi: 150, base: 'base_pm25', fix: 0 },
    pm10: { label: 'PM10', unit: 'µg/m³', lo: 30, hi: 250, base: 'base_pm10', fix: 0 },
    co: { label: 'CO', unit: 'ppm', lo: 0.4, hi: 4, base: 'base_co', fix: 2 },
    no2: { label: 'NO₂', unit: 'ppb', lo: 10, hi: 60, base: 'base_no2', fix: 1 },
    so2: { label: 'SO₂', unit: 'ppb', lo: 3, hi: 35, base: 'base_so2', fix: 1 },
    voc: { label: 'VOC', unit: 'ppb', lo: 100, hi: 500, base: 'base_voc', fix: 0 },
    alt: { label: 'Độ cao', unit: 'm', lo: 0, hi: 25, fix: 1 },
  };
  const ANOMALY_DELTA = { pm25: 25, pm10: 40, co: 1.5, no2: 12, so2: 8, voc: 120 };
  const RAMP = [
    [0, [43, 182, 115]], [0.25, [163, 209, 74]], [0.45, [242, 194, 48]],
    [0.65, [240, 138, 36]], [0.82, [224, 65, 47]], [1, [142, 43, 181]],
  ];
  // Smoke-density levels for the camera grid (cell value 0..100).
  const SMOKE_LEVELS = [
    { min: 65, name: 'Mạnh', c: [220, 38, 38] },
    { min: 35, name: 'Vừa', c: [249, 115, 22] },
    { min: 15, name: 'Nhẹ', c: [250, 204, 21] },
  ];
  const levelOf = (v) => SMOKE_LEVELS.find((l) => v >= l.min) || null;
  const LAYERS = [
    ['trail', 'Đường bay'], ['smokegrid', 'Lưới khói (camera chiếu xuống)'], ['map3d', 'Lưới ô nhiễm (đo được)'],
    ['plume', 'Khói (mô phỏng)'], ['warn', 'Vùng cảnh báo'], ['fence', 'Hàng rào / trần bay'],
    ['follow', 'Bám theo UAV'],
  ];
  const BASES = { flat: 'Vệ tinh 2D', sat3d: 'Vệ tinh 3D', map: 'Bản đồ' };

  const state = {
    log: null, geo: null, dur: 1, t: 0, playing: false, speed: 4,
    metric: 'pm25',
    base: [new URLSearchParams(location.search).get('base'), localStorage.getItem('uavmon.base')].find((b) => BASES[b]) || 'sat3d',
    droneScale: 16, layers: { trail: true, smokegrid: true, map3d: true, plume: true, warn: true, fence: true, follow: false },
    lastUi: 0, dirty: true, idwKey: '', idwCells: [], tab: 'aq',
  };

  let overlay = null;
  let mapApi = null;
  let camMap = null;
  let camOverlay = null;
  const ONTOP = { depthCompare: 'always' };

  // ---------- helpers ----------
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const fmtT = (t) => {
    t = Math.max(0, Math.floor(t));
    return `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`;
  };
  const num = (v, k = 1) => (v == null || Number.isNaN(v) ? '-' : Number(v).toFixed(k));
  function rampColor(f, a = 255) {
    f = clamp(f, 0, 1);
    for (let i = 1; i < RAMP.length; i++) {
      if (f <= RAMP[i][0]) {
        const [f0, c0] = RAMP[i - 1];
        const [f1, c1] = RAMP[i];
        const k = (f - f0) / (f1 - f0);
        return [0, 1, 2].map((j) => Math.round(c0[j] + (c1[j] - c0[j]) * k)).concat(a);
      }
    }
    return RAMP[RAMP.length - 1][1].concat(a);
  }
  const metricFrac = (v) => {
    const m = METRICS[state.metric];
    return clamp((v - m.lo) / (m.hi - m.lo), 0, 1);
  };
  const metricColor = (v, a) => (v == null ? [148, 163, 184, a ?? 255] : rampColor(metricFrac(v), a));
  const cssRgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

  // ---------- log loading ----------
  function coerce(v) {
    if (v === '' || v === undefined) return null;
    if (v === 'true' || v === 'false') return v === 'true';
    if (typeof v === 'string') {
      const t = v.trim();
      if (t.startsWith('[') || t.startsWith('{')) {
        try { return JSON.parse(t); } catch { return v; }
      }
      if (t !== '' && !Number.isNaN(+t)) return +t;
    }
    return v;
  }

  function metaDefaults(meta, first) {
    meta.home = meta.home || { lat: first.lat, lon: first.lon };
    meta.ceiling = meta.ceiling ?? 25;
    meta.camera = meta.camera || { tilt: 60, hfov: 47.9, vfov: 36.87 };
    meta.grid = meta.grid || { cols: 16, rows: 12 };
    return meta;
  }

  function normalize(log) {
    const samples = log.samples
      .map((s) => Object.fromEntries(Object.entries(s).map(([k, v]) => [k, coerce(v)])))
      .filter((s) => Number.isFinite(s.lat) && Number.isFinite(s.lon) && Number.isFinite(s.t))
      .map((s) => ({ ...s, alt: s.alt ?? s.alt_rel ?? s.altitude ?? 0 }))
      .sort((a, b) => a.t - b.t);
    if (samples.length < 2) throw new Error('log cần ít nhất 2 mẫu có t, lat, lon');
    const t0 = samples[0].t;
    if (t0 !== 0) samples.forEach((s) => (s.t -= t0));
    const meta = metaDefaults(log.meta || {}, samples[0]);
    const geo = makeGeo(meta.origin || meta.home);
    samples.forEach((s) => {
      const [e, n] = geo.toEN(s.lon, s.lat);
      s._e = e;
      s._n = n;
    });
    // In streams and JSONL, events carry type "event" and their own type in "kind".
    const events = (log.events || []).map((e) => ({ ...e, type: e.kind || e.type, t: e.t - t0 })).sort((a, b) => a.t - b.t);
    return { meta, samples, events, geo };
  }

  function setLog(raw) {
    stopLive(false);
    activate(normalize(raw));
  }

  function activate(L) {
    state.log = L;
    state.geo = L.geo;
    state.dur = L.samples[L.samples.length - 1].t;
    state.t = 0;
    state.playing = false;
    state.idwKey = '';
    $('#log-name').textContent = `${L.meta.name || 'Log chuyến bay'} · ${L.samples.length} mẫu · ${fmtT(state.dur)}`;
    updateBadge();
    const plumeToggle = document.querySelector('[data-layer="plume"]');
    if (plumeToggle) plumeToggle.closest('label').style.display = L.meta.trueSource ? '' : 'none';
    renderEvents();
    drawChartsBase();
    if (mapApi) mapApi.home(L.meta.home);
    state.dirty = true;
    updatePlay();
  }

  function parseCSV(text) {
    const rows = [];
    let row = [];
    let cur = '';
    let q = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (q) {
        if (ch === '"' && text[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch;
      } else if (ch === '"') q = true;
      else if (ch === ',') { row.push(cur); cur = ''; }
      else if (ch === '\n' || ch === '\r') {
        if (ch === '\r' && text[i + 1] === '\n') i++;
        row.push(cur); cur = '';
        if (row.some((c) => c !== '')) rows.push(row);
        row = [];
      } else cur += ch;
    }
    row.push(cur);
    if (row.some((c) => c !== '')) rows.push(row);
    const head = rows[0].map((h) => h.trim());
    return rows.slice(1).map((r) => Object.fromEntries(r.map((v, i) => [head[i], v])));
  }

  function parseFile(name, text) {
    const lower = name.toLowerCase();
    if (lower.endsWith('.csv')) return { meta: { name }, samples: parseCSV(text) };
    if (lower.endsWith('.jsonl')) {
      const rows = text.split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l));
      return {
        meta: { name, ...(rows.find((r) => r.type === 'meta') || {}) },
        samples: rows.filter((r) => r.type !== 'meta' && r.type !== 'event'),
        events: rows.filter((r) => r.type === 'event'),
      };
    }
    const j = JSON.parse(text);
    return Array.isArray(j) ? { meta: { name }, samples: j } : { ...j, meta: { name, ...j.meta } };
  }

  function exportCheckpoints(kind) {
    const cps = checkpoints(state.dur);
    if (!cps.length) { alertBox('Log này chưa có checkpoint nào.'); return; }
    let text, name, type;
    if (kind === 'csv') {
      const zs = zones(state.dur);
      const wkt = (P) => `"POLYGON((${P.concat([P[0]]).map(([lo, la]) => `${lo} ${la}`).join(', ')}))"`;
      text = ['type,label,source,lat,lon,r95_m,alt_m,area_m2,t_s,wkt']
        .concat(cps.map((c) => ['point', c.label, c.kind_src || '', c.lat, c.lon, c.r, c.alt ?? '', '', c.t.toFixed(1), ''].join(',')))
        .concat(zs.map((z) => ['zone', z.label, z.kind_src || '', '', '', '', '', z.area_m2, z.t.toFixed(1), wkt(z.polygon)].join(','))).join('\n');
      name = 'checkpoints.csv';
      type = 'text/csv';
    } else {
      const h = state.log.meta.home;
      const rows = ['QGC WPL 110', ['0', '1', '0', '16', '0', '0', '0', '0', h.lat.toFixed(8), h.lon.toFixed(8), '0', '1'].join('\t')];
      cps.forEach((c, i) => rows.push([i + 1, 0, 3, 16, 2, 0, 0, 0, (+c.lat).toFixed(8), (+c.lon).toFixed(8), (+(c.alt ?? 20)).toFixed(1), 1].join('\t')));
      text = rows.join('\n') + '\n';
      name = 'checkpoints.waypoints';
      type = 'text/plain';
    }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function exportJSON() {
    const L = state.log;
    const samples = L.samples.map((s) => Object.fromEntries(Object.entries(s).filter(([k]) => !k.startsWith('_'))));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify({ meta: L.meta, samples, events: L.events })], { type: 'application/json' }));
    a.download = 'uav-log.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function exportCSV() {
    const S = state.log.samples;
    const keys = Object.keys(S[0]).filter((k) => !k.startsWith('_'));
    const cell = (v) => {
      if (v == null) return '';
      const s = typeof v === 'object' ? JSON.stringify(v) : String(v);
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const csv = [keys.join(',')].concat(S.map((s) => keys.map((k) => cell(s[k])).join(','))).join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    a.download = 'uav-log.csv';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // ---------- live telemetry ----------
  // Each message is one JSON sample in the log schema, an array of samples (backfill), or an object
  // with "type": "meta" | "event". Server-Sent Events (http/https) or WebSocket (ws/wss) URLs.
  const live = { on: false, conn: null, url: '', following: true, lastMsg: 0, connected: false, L: null, pendingEvents: [], retry: null };

  function updateBadge() {
    const badge = $('#src-badge');
    const L = state.log;
    if (live.on) {
      const age = live.lastMsg ? (performance.now() - live.lastMsg) / 1000 : Infinity;
      const ok = live.connected && age < 3;
      badge.textContent = ok ? '● TRỰC TIẾP' : !live.lastMsg ? 'ĐANG CHỜ TÍN HIỆU…' : `MẤT TÍN HIỆU ${age < 600 ? Math.round(age) + ' s' : ''}`;
      badge.className = `badge ${ok ? 'live' : 'stale'}`;
      badge.title = `Nguồn: ${live.url}` + (L?.meta.simulated ? ' (dữ liệu phát lại từ log mô phỏng)' : '');
    } else if (L) {
      badge.textContent = L.meta.simulated ? 'DỮ LIỆU MÔ PHỎNG' : L.meta.recordedLive ? 'PHIÊN TRỰC TIẾP ĐÃ GHI' : 'LOG THỰC';
      badge.className = `badge ${L.meta.simulated ? 'sim' : 'real'}`;
      badge.title = L.meta.simulated
        ? 'Toàn bộ số liệu do sim.js sinh ra để trình diễn giao diện, không phải đo đạc.'
        : 'Log nạp từ tệp hoặc ghi từ phiên trực tiếp';
    }
    $('#btn-live').classList.toggle('on', live.on);
    $('#btn-live-edge').hidden = !(live.on && state.log === live.L && !live.following);
  }

  function startLive(url) {
    stopLive(false);
    live.on = true;
    live.url = url;
    live.following = true;
    live.lastMsg = 0;
    live.connected = false;
    live.pendingEvents = [];
    live.L = { meta: { name: 'Phiên trực tiếp', live: true }, samples: [], events: [], geo: null, t0: null };
    state.playing = false;
    localStorage.setItem('uavmon.liveUrl', url);
    connect();
    updateBadge();
  }

  function connect() {
    if (!live.on) return;
    const onMsg = (data) => {
      live.lastMsg = performance.now();
      live.connected = true;
      let m;
      try { m = JSON.parse(data); } catch { return; }
      (Array.isArray(m) ? m : [m]).forEach(ingest);
    };
    if (/^wss?:/i.test(live.url)) {
      const ws = new WebSocket(live.url);
      ws.onopen = () => (live.connected = true);
      ws.onmessage = (e) => onMsg(e.data);
      ws.onclose = () => {
        live.connected = false;
        if (live.on && live.conn === ws) live.retry = setTimeout(connect, 2000);
      };
      live.conn = ws;
    } else {
      const es = new EventSource(live.url);
      es.onopen = () => (live.connected = true);
      es.onmessage = (e) => onMsg(e.data);
      es.onerror = () => (live.connected = false); // EventSource reconnects by itself
      live.conn = es;
    }
  }

  function stopLive(keep = true) {
    if (!live.on) return;
    live.on = false;
    clearTimeout(live.retry);
    const c = live.conn;
    live.conn = null;
    if (c) c.close();
    const L = live.L;
    if (keep && L && L.samples.length >= 2) {
      L.meta.live = false;
      L.meta.recordedLive = true;
      L.meta.name = `Phiên trực tiếp đã ghi (${new Date().toLocaleString('vi-VN')})`;
      $('#log-name').textContent = `${L.meta.name} · ${L.samples.length} mẫu · ${fmtT(state.dur)} · có thể Xuất log`;
    }
    updateBadge();
  }

  function ingest(m) {
    const L = live.L;
    if (!m || typeof m !== 'object') return;
    if (m.type === 'meta') {
      const { type, ...rest } = m;
      Object.assign(L.meta, rest, { live: true });
      return;
    }
    if (m.type === 'event') {
      if (L.t0 == null) live.pendingEvents.push(m);
      else addLiveEvent(m);
      return;
    }
    const s = Object.fromEntries(Object.entries(m).map(([k, v]) => [k, coerce(v)]));
    if (!Number.isFinite(s.lat) || !Number.isFinite(s.lon)) return;
    if (!Number.isFinite(s.t)) s.t = Date.now() / 1000;
    s.alt = s.alt ?? s.alt_rel ?? s.altitude ?? 0;
    if (L.t0 == null) {
      L.t0 = s.t;
      metaDefaults(L.meta, s);
      L.geo = makeGeo(L.meta.origin || L.meta.home);
    }
    s.t -= L.t0;
    const last = L.samples[L.samples.length - 1];
    if (last && s.t <= last.t) return; // out of order or duplicate
    const [e, n] = L.geo.toEN(s.lon, s.lat);
    s._e = e;
    s._n = n;
    L.samples.push(s);
    if (L.samples.length === 2) {
      live.pendingEvents.splice(0).forEach(addLiveEvent);
      activate(L);
      state.t = s.t;
    }
    if (state.log === L) {
      state.dur = s.t;
      live.chartsDirty = true;
      state.dirty = true;
    }
  }

  function addLiveEvent(m) {
    const L = live.L;
    const { type, ...rest } = m;
    L.events.push({ ...rest, type: rest.kind || type, t: (Number.isFinite(+m.t) ? +m.t : Date.now() / 1000) - L.t0, level: m.level || 'info', text: m.text || '' });
    if (state.log === L) renderEvents();
  }

  // ---------- sampling ----------
  function idxAt(t) {
    const S = state.log.samples;
    let lo = 0;
    let hi = S.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (S[mid].t <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
  }

  function current() {
    const S = state.log.samples;
    const i = idxAt(state.t);
    const a = S[i];
    const b = S[Math.min(i + 1, S.length - 1)];
    const k = b.t > a.t ? clamp((state.t - a.t) / (b.t - a.t), 0, 1) : 0;
    const lerp = (x, y) => (x == null || y == null ? x : x + (y - x) * k);
    const dh = (((b.heading ?? 0) - (a.heading ?? 0) + 540) % 360) - 180;
    return {
      i, s: a,
      lon: lerp(a.lon, b.lon), lat: lerp(a.lat, b.lat), alt: lerp(a.alt, b.alt),
      e: lerp(a._e, b._e), n: lerp(a._n, b._n),
      heading: ((a.heading ?? 0) + dh * k + 360) % 360,
      tilt: lerp(a.cam_tilt, b.cam_tilt) ?? state.log.meta.camera.tilt,
    };
  }

  // ---------- geometry ----------
  function circle(lon, lat, r, z = 0, steps = 72) {
    const G = makeGeo({ lat, lon });
    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * 2 * Math.PI;
      pts.push([...G.toLL(r * Math.sin(a), r * Math.cos(a)), z]);
    }
    return pts;
  }

  function sector(lon, lat, dirDeg, half, len) {
    const G = makeGeo({ lat, lon });
    const pts = [[lon, lat]];
    for (let d = -half; d <= half; d += 4) {
      const a = (dirDeg + d) * D2R;
      pts.push(G.toLL(len * Math.sin(a), len * Math.cos(a)));
    }
    pts.push([lon, lat]);
    return pts;
  }

  // Pinhole ray through normalised image point (x right, y down, both 0..1) hitting the ground.
  function groundPoint(cur, cam, x, y, maxRange = 150) {
    const t = (cur.tilt ?? cam.tilt) * D2R;
    const tx = (2 * x - 1) * Math.tan((cam.hfov / 2) * D2R);
    const ty = (1 - 2 * y) * Math.tan((cam.vfov / 2) * D2R);
    const f = Math.sin(t) + Math.cos(t) * ty;
    const r = tx;
    const d = Math.cos(t) - Math.sin(t) * ty;
    const alt = Math.max(cur.alt, 0.5);
    let k = d > 0.02 ? alt / d : Infinity;
    k = Math.min(k, maxRange / Math.hypot(f, r));
    const h = cur.heading * D2R;
    const de = f * k * Math.sin(h) + r * k * Math.cos(h);
    const dn = f * k * Math.cos(h) - r * k * Math.sin(h);
    return [...state.geo.toLL(cur.e + de, cur.n + dn), 0.4];
  }

  // Latest checkpoint per label up to time t (events with type "checkpoint" and lat/lon).
  function checkpoints(t = state.t) {
    const by = new Map();
    for (const e of state.log.events) {
      if (e.t > t + 0.01) break;
      if (e.type === 'checkpoint' && Number.isFinite(+e.lat) && Number.isFinite(+e.lon)) by.set(e.label || `#${by.size + 1}`, e);
    }
    return [...by.values()];
  }

  // Latest affected-area polygon per label (events with type "zone" and polygon [[lon, lat], ...]).
  function zones(t = state.t) {
    const by = new Map();
    for (const e of state.log.events) {
      if (e.t > t + 0.01) break;
      if (e.type === 'zone' && Array.isArray(e.polygon) && e.polygon.length >= 3) by.set(e.label || `Vùng ${by.size + 1}`, e);
    }
    return [...by.values()];
  }
  const CP_RGB = { smoke: [220, 38, 38], gas: [147, 51, 234] };
  const cpRgb = (c) => CP_RGB[c.kind_src] || [22, 163, 74];

  // ---------- map layers ----------
  function idwGrid(cur) {
    const S = state.log.samples;
    if (!state.layers.map3d || cur.alt < 3) return [];
    const slice = Math.round(cur.alt);
    const key = `${state.metric}|${slice}|${Math.floor(cur.i / 6)}`;
    if (key === state.idwKey) return state.idwCells;
    const pts = [];
    for (let i = 0; i <= cur.i; i++) {
      const s = S[i];
      if (s.alt > 2 && Math.abs(s.alt - slice) < 4 && s[state.metric] != null) pts.push(s);
    }
    const cells = [];
    if (pts.length > 3) {
      let e0 = Infinity, e1 = -Infinity, n0 = Infinity, n1 = -Infinity;
      for (const s of S) {
        e0 = Math.min(e0, s._e); e1 = Math.max(e1, s._e); n0 = Math.min(n0, s._n); n1 = Math.max(n1, s._n);
      }
      const step = 8;
      const g = state.geo;
      for (let e = e0 - step; e <= e1 + step; e += step) {
        for (let n = n0 - step; n <= n1 + step; n += step) {
          const ce = e + step / 2;
          const cn = n + step / 2;
          let wsum = 0, vsum = 0, near = Infinity;
          for (const s of pts) {
            const d2 = (s._e - ce) ** 2 + (s._n - cn) ** 2;
            if (d2 < near) near = d2;
            if (d2 > 900) continue;
            const w = 1 / (d2 + 4);
            wsum += w;
            vsum += w * s[state.metric];
          }
          if (near > 225 || wsum === 0) continue;
          const gap = 0.6;
          cells.push({
            v: vsum / wsum,
            poly: [g.toLL(e + gap, n + gap), g.toLL(e + step - gap, n + gap), g.toLL(e + step - gap, n + step - gap),
              g.toLL(e + gap, n + step - gap)].map((p) => [...p, slice - 0.5]),
          });
        }
      }
    }
    state.idwKey = key;
    state.idwCells = cells;
    return cells;
  }

  function smokeGridCells(cur) {
    const grid = cur.s.smoke_grid;
    const M = state.log.meta;
    if (!Array.isArray(grid) || cur.alt < 1) return [];
    const { cols, rows } = M.grid;
    const corner = [];
    for (let r = 0; r <= rows; r++) {
      for (let c = 0; c <= cols; c++) corner.push(groundPoint(cur, M.camera, c / cols, r / rows));
    }
    const at = (r, c) => corner[r * (cols + 1) + c];
    const cells = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = grid[r * cols + c];
        const lv = levelOf(v);
        if (!lv) continue;
        cells.push({ v, lv, poly: [at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c)] });
      }
    }
    return cells;
  }

  function plumeParticles(t, cur) {
    const ts = state.log.meta.trueSource;
    if (!ts || !state.layers.plume) return [];
    const windTo = ((cur.s.wind_dir ?? 225) + 180) % 360;
    const spd = cur.s.wind_spd ?? 3;
    const G = makeGeo({ lat: ts.lat, lon: ts.lon });
    const N = 260;
    const life = 70;
    const a = windTo * D2R;
    const out = [];
    for (let i = 0; i < N; i++) {
      const gy = (Math.sin(i * 12.9898) * 43758.5453) % 1;
      const gz = (Math.sin(i * 78.233) * 12345.678) % 1;
      const age = (t + (i * life) / N) % life;
      const x = spd * age;
      const sy = (0.22 * x) / Math.sqrt(1 + 1e-4 * x);
      const y = sy * gy * 1.6;
      const z = Math.max(0.5, ts.h * (1 - Math.exp(-age / 6)) + 0.1 * x * gz);
      const e = x * Math.sin(a) + y * Math.cos(a);
      const n = x * Math.cos(a) - y * Math.sin(a);
      out.push({ p: [...G.toLL(e, n), z], r: 0.9 + 0.07 * x, alpha: Math.round(140 * (1 - age / life)) });
    }
    return out;
  }

  const plumeLayer = (id, data) => new deck.ScatterplotLayer({
    id, data, getPosition: (d) => d.p, getRadius: (d) => d.r, radiusUnits: 'meters', billboard: true,
    getFillColor: (d) => [158, 154, 148, d.alpha], stroked: false, parameters: { depthWriteEnabled: false },
  });

  function buildLayers(cur) {
    const L = state.log;
    const M = L.meta;
    const S = L.samples;
    const s = cur.s;
    const layers = [];
    const { ScatterplotLayer, LineLayer, PathLayer, PolygonLayer, TextLayer } = deck;

    if (state.layers.fence && M.geofence) {
      const gf = M.geofence;
      layers.push(new PolygonLayer({
        id: 'fence', data: [{ poly: circle(gf.lon, gf.lat, gf.radius) }], getPolygon: (d) => d.poly,
        filled: true, getFillColor: [37, 99, 235, 12], stroked: true, getLineColor: [37, 99, 235, 210],
        lineWidthUnits: 'pixels', getLineWidth: 2,
      }));
      layers.push(new PathLayer({
        id: 'ceiling', data: [{ path: circle(gf.lon, gf.lat, gf.radius, M.ceiling) }], getPath: (d) => d.path,
        getColor: [220, 38, 38, 130], widthUnits: 'pixels', getWidth: 1.5,
      }));
    }
    if (M.residential) {
      layers.push(new PolygonLayer({
        id: 'residential', data: [M.residential], getPolygon: (d) => d.polygon, filled: true,
        getFillColor: [245, 158, 11, 55], stroked: true, getLineColor: [217, 119, 6, 230],
        lineWidthUnits: 'pixels', getLineWidth: 2,
      }));
    }
    if (state.layers.warn && s.src_lat != null) {
      const dir = ((s.wind_dir ?? 225) + 180) % 360;
      layers.push(new PolygonLayer({
        id: 'warn', data: [{ poly: sector(s.src_lon, s.src_lat, dir, 22, 260) }], getPolygon: (d) => d.poly,
        filled: true, getFillColor: [220, 38, 38, 30], stroked: true, getLineColor: [220, 38, 38, 170],
        lineWidthUnits: 'pixels', getLineWidth: 1.5,
      }));
    }

    const cells = idwGrid(cur);
    if (cells.length) {
      layers.push(new PolygonLayer({
        id: 'idw', data: cells, getPolygon: (d) => d.poly, filled: true, stroked: true,
        getFillColor: (d) => metricColor(d.v, Math.round(25 + 160 * metricFrac(d.v))),
        getLineColor: [255, 255, 255, 50], lineWidthUnits: 'pixels', getLineWidth: 1,
        updateTriggers: { getFillColor: [state.metric, state.idwKey] },
      }));
    }

    const plume = plumeParticles(state.t, cur);
    if (plume.length) layers.push(plumeLayer('plume', plume));

    if (state.layers.smokegrid && cur.alt > 1) {
      const fp = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => groundPoint(cur, M.camera, x, y));
      layers.push(new PolygonLayer({
        id: 'fov', data: [{ poly: fp }], getPolygon: (d) => d.poly, filled: true, getFillColor: [56, 189, 248, 22],
        stroked: true, getLineColor: [14, 165, 233, 220], lineWidthUnits: 'pixels', getLineWidth: 1.5,
      }));
      const sg = smokeGridCells(cur);
      if (sg.length) {
        layers.push(new PolygonLayer({
          id: 'smokegrid', data: sg, getPolygon: (d) => d.poly, filled: true, stroked: true,
          getFillColor: (d) => [...d.lv.c, 70 + Math.round(1.3 * d.v)], getLineColor: [255, 255, 255, 120],
          lineWidthUnits: 'pixels', getLineWidth: 1, parameters: ONTOP,
        }));
      }
    }

    if (state.layers.trail) {
      layers.push(new PathLayer({
        id: 'plan', data: [{ path: S.map((p) => [p.lon, p.lat, p.alt]) }], getPath: (d) => d.path,
        getColor: [255, 255, 255, 70], widthUnits: 'pixels', getWidth: 1.5,
      }));
      const segs = [];
      for (let i = 1; i <= cur.i; i++) segs.push(i);
      layers.push(new LineLayer({
        id: 'trail', data: segs, pickable: true, autoHighlight: true, highlightColor: [37, 99, 235, 255],
        getSourcePosition: (i) => [S[i - 1].lon, S[i - 1].lat, S[i - 1].alt],
        getTargetPosition: (i) => [S[i].lon, S[i].lat, S[i].alt],
        getColor: (i) => metricColor(S[i][state.metric]), widthUnits: 'pixels', getWidth: 4,
        updateTriggers: { getColor: [state.metric] }, parameters: ONTOP,
      }));
    }

    const pts = [];
    const add = (o, text, off) => o && pts.push({ p: [o.lon, o.lat, 0], text, off });
    add(M.home, 'H');
    add(M.station, M.station?.name || 'Trạm nền');
    if (M.residential?.polygon) {
      const P = M.residential.polygon;
      add({ lon: P.reduce((a, p) => a + p[0], 0) / P.length, lat: P.reduce((a, p) => a + p[1], 0) / P.length },
        M.residential.name || 'Khu dân cư');
    }
    const zs = zones();
    if (zs.length) {
      layers.push(new PolygonLayer({
        id: 'zones', data: zs, getPolygon: (d) => d.polygon, filled: true, stroked: true,
        getFillColor: (d) => [...cpRgb(d), 38], getLineColor: (d) => [...cpRgb(d), 220],
        lineWidthUnits: 'pixels', getLineWidth: 2,
      }));
      zs.forEach((z) => {
        const P = z.polygon;
        pts.push({ p: [P.reduce((a, q) => a + q[0], 0) / P.length, P.reduce((a, q) => a + q[1], 0) / P.length, 0], text: `${z.label} ~${z.area_m2} m²`, off: [0, 40] });
      });
    }
    const cps = checkpoints();
    if (cps.length) {
      layers.push(new ScatterplotLayer({
        id: 'cp-r', data: cps, getPosition: (d) => [+d.lon, +d.lat, 0.3], getRadius: (d) => +d.r || 1, radiusUnits: 'meters',
        radiusMinPixels: 8, filled: true, getFillColor: (d) => [...cpRgb(d), 45], stroked: true, getLineColor: (d) => [...cpRgb(d), 255],
        lineWidthUnits: 'pixels', getLineWidth: 2.5, parameters: ONTOP,
      }));
      cps.forEach((c) => pts.push({ p: [+c.lon, +c.lat, 0], text: `✓ ${c.label || 'Checkpoint'} ±${num(+c.r, 2)} m`, off: [0, -22] }));
    }
    if (s.src_lat != null && !cps.length) {
      layers.push(new ScatterplotLayer({
        id: 'src', data: [s], getPosition: (d) => [d.src_lon, d.src_lat, 0.2], getRadius: (d) => d.src_r,
        radiusUnits: 'meters', radiusMinPixels: 6, filled: true, getFillColor: [220, 38, 38, 60], stroked: true,
        getLineColor: [220, 38, 38, 255], lineWidthUnits: 'pixels', getLineWidth: 2,
      }));
      add({ lon: s.src_lon, lat: s.src_lat }, `Nguồn nghi vấn ±${num(s.src_r, 1)} m`, [0, 22]);
    }
    layers.push(new ScatterplotLayer({
      id: 'markers', data: [M.home, M.station].filter(Boolean), getPosition: (d) => [d.lon, d.lat, 0.2],
      getRadius: 5, radiusUnits: 'pixels', getFillColor: [255, 255, 255, 255], stroked: true,
      getLineColor: [37, 99, 235, 255], lineWidthUnits: 'pixels', getLineWidth: 3,
    }));
    layers.push(...droneLayers(cur));
    layers.push(new TextLayer({
      id: 'labels', data: pts, getPosition: (d) => d.p, getText: (d) => d.text, getSize: 12, characterSet: 'auto',
      fontFamily: 'Inter, -apple-system, Segoe UI, sans-serif', fontWeight: 600, getColor: [15, 23, 42, 255],
      background: true, getBackgroundColor: [255, 255, 255, 230], backgroundPadding: [5, 3],
      getPixelOffset: (d) => d.off || [0, -16], parameters: ONTOP,
    }));
    return layers;
  }

  function droneLayers(cur) {
    const { ScatterplotLayer, LineLayer } = deck;
    const k = state.droneScale;
    const G = state.geo;
    const z = cur.alt + 0.05;
    const at = (fwd, right) => {
      const h = cur.heading * D2R;
      return [...G.toLL(cur.e + fwd * Math.sin(h) + right * Math.cos(h), cur.n + fwd * Math.cos(h) - right * Math.sin(h)), z];
    };
    const arm = 0.32 * k;
    const rotors = [45, 135, 225, 315].map((a) => at(arm * Math.cos(a * D2R), arm * Math.sin(a * D2R)));
    const center = at(0, 0);
    const lines = rotors.map((p) => ({ a: center, b: p, c: [15, 23, 42, 255], w: 5 }));
    lines.push({ a: center, b: at(0.38 * k + arm * 0.6, 0), c: [234, 88, 12, 255], w: 3 });
    const armed = cur.s.armed !== false;
    return [
      new ScatterplotLayer({
        id: 'shadow', data: [0], getPosition: () => [cur.lon, cur.lat, 0.1], getRadius: 0.45 * k,
        radiusUnits: 'meters', radiusMinPixels: 3, getFillColor: [15, 23, 42, 70], parameters: ONTOP,
      }),
      new LineLayer({
        id: 'arms', parameters: ONTOP, data: [{ a: [cur.lon, cur.lat, 0], b: center, c: [255, 255, 255, 150], w: 1.5 }, ...lines],
        getSourcePosition: (d) => d.a, getTargetPosition: (d) => d.b, getColor: (d) => d.c, widthUnits: 'pixels', getWidth: (d) => d.w,
      }),
      new ScatterplotLayer({
        id: 'rotors', parameters: ONTOP, data: rotors, getPosition: (d) => d, getRadius: 0.14 * k, radiusUnits: 'meters',
        radiusMinPixels: 3, filled: true, getFillColor: armed ? [255, 255, 255, 200] : [203, 213, 225, 190],
        stroked: true, getLineColor: [15, 23, 42, 255], lineWidthUnits: 'pixels', getLineWidth: 1.5,
      }),
      new ScatterplotLayer({
        id: 'body', parameters: ONTOP, data: [center], getPosition: (d) => d, getRadius: 0.1 * k, radiusUnits: 'meters',
        radiusMinPixels: 4, getFillColor: [37, 99, 235, 255], stroked: true, getLineColor: [255, 255, 255, 255],
        lineWidthUnits: 'pixels', getLineWidth: 2,
      }),
    ];
  }

  function tooltip({ object, layer }) {
    if (object == null || !layer) return null;
    if (layer.id === 'smokegrid') {
      return { html: `Lưới khói: <b>${object.lv.name}</b> (${object.v}/100)`, style: { background: '#0f172a', color: '#fff', padding: '6px 8px' } };
    }
    if (layer.id !== 'trail') return null;
    const s = state.log.samples[object];
    const m = METRICS[state.metric];
    return {
      html: `<b>${fmtT(s.t)}</b> · ${modeName(s.mode || '')}<br>Độ cao ${num(s.alt)} m · Pin ${num(s.battery_pct, 0)}%<br>` +
        `${m.label} ${num(s[state.metric], m.fix)} ${m.unit}<br><small>Bấm để tua tới</small>`,
      style: { background: '#0f172a', color: '#fff', padding: '7px 9px' },
    };
  }

  function onMapClick(info) {
    if (!state.log) return;
    if (info.layer && info.layer.id === 'trail' && info.object != null) {
      seek(state.log.samples[info.object].t);
      return;
    }
    if (info.coordinate) showPasses(info.coordinate[0], info.coordinate[1]);
  }

  function showPasses(lon, lat) {
    const [e, n] = state.geo.toEN(lon, lat);
    const S = state.log.samples;
    const R = 15;
    const runs = [];
    let best = null;
    for (let i = 0; i < S.length; i++) {
      const d = Math.hypot(S[i]._e - e, S[i]._n - n);
      if (d < R && S[i].alt > 0.5) {
        if (!best || d < best.d) best = { i, d };
      } else if (best) {
        runs.push(best);
        best = null;
      }
    }
    if (best) runs.push(best);
    const box = $('#passes');
    const m = METRICS[state.metric];
    box.innerHTML = `<h4>Log UAV quanh điểm đã chọn (bán kính ${R} m)<button class="x" title="Đóng">✕</button></h4>` +
      (runs.length
        ? `<div style="color:var(--muted)">UAV đã đi qua ${runs.length} lần:</div>` +
          runs.slice(0, 8).map(({ i, d }) => {
            const s = S[i];
            return `<button class="pass" data-t="${s.t}"><b>${fmtT(s.t)}</b> · cao ${num(s.alt)} m · cách ${num(d)} m · ` +
              `${m.label} ${num(s[state.metric], m.fix)} · pin ${num(s.battery_pct, 0)}%</button>`;
          }).join('')
        : '<div style="color:var(--muted)">Không có điểm log nào trong bán kính này.</div>');
    box.hidden = false;
    box.querySelector('.x').onclick = () => (box.hidden = true);
    box.querySelectorAll('.pass').forEach((b) => (b.onclick = () => seek(+b.dataset.t)));
  }

  // ---------- base maps ----------
  const SAT_SOURCE = {
    type: 'raster', tileSize: 256, maxzoom: 19,
    tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
    attribution: 'Ảnh vệ tinh © Esri, Maxar, Earthstar Geographics · Khối nhà © OpenStreetMap',
  };
  function satStyle(buildings) {
    const style = {
      version: 8,
      sources: { sat: SAT_SOURCE },
      layers: [{ id: 'sat', type: 'raster', source: 'sat' }],
    };
    if (buildings) {
      style.sources.omt = { type: 'vector', url: 'https://tiles.openfreemap.org/planet' };
      style.layers.push({
        id: 'buildings-3d', type: 'fill-extrusion', source: 'omt', 'source-layer': 'building', minzoom: 14,
        paint: {
          'fill-extrusion-color': ['interpolate', ['linear'], ['coalesce', ['get', 'render_height'], 6], 0, '#e7e1d6', 40, '#cfd8e3'],
          'fill-extrusion-height': ['coalesce', ['get', 'render_height'], 6],
          'fill-extrusion-base': ['coalesce', ['get', 'render_min_height'], 0],
          'fill-extrusion-opacity': 0.88,
        },
      });
    }
    return style;
  }
  const MAP_STYLE = 'https://tiles.openfreemap.org/styles/liberty';
  const styleFor = (b) => (b === 'map' ? MAP_STYLE : satStyle(b === 'sat3d'));
  const viewFor = (b) => (b === 'flat' ? { pitch: 0, bearing: 0 } : { pitch: 55, bearing: -20 });

  function initMapLibre(home) {
    const v = viewFor(state.base);
    const map = new maplibregl.Map({
      container: 'map', style: styleFor(state.base), center: [home.lon + 0.0007, home.lat + 0.0006],
      zoom: 17.15, maxPitch: 80, attributionControl: { compact: true }, ...v,
    });
    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-left');
    overlay = new deck.MapboxOverlay({ interleaved: false, layers: [], getTooltip: tooltip, onClick: onMapClick });
    map.addControl(overlay);
    mapApi = {
      kind: 'maplibre',
      home: (h) => map.flyTo({ center: [h.lon + 0.0007, h.lat + 0.0006], zoom: 17.15, ...viewFor(state.base), duration: 1200 }),
      center: (lon, lat) => map.jumpTo({ center: [lon, lat] }),
      setBase: (b) => {
        map.setStyle(styleFor(b));
        map.easeTo({ ...viewFor(b), duration: 900 });
      },
    };
    window.__map = map;
  }

  function initCamera() {
    camMap = new maplibregl.Map({
      container: 'cammap', style: styleFor(state.base === 'map' ? 'map' : 'sat3d'), interactive: false,
      attributionControl: false, center: [106.7718, 10.8505], zoom: 19, pitch: 60, maxPitch: 85, maxZoom: 24,
      fadeDuration: 0,
    });
    camOverlay = new deck.MapboxOverlay({ interleaved: false, layers: [] });
    camMap.addControl(camOverlay);
    new ResizeObserver(() => { camMap.resize(); state.dirty = true; }).observe($('#cammap'));
  }

  function updateCamera(cur) {
    if (!camMap) return;
    const cam = state.log.meta.camera;
    const alt = Math.max(cur.alt, 1.2);
    const h = cur.heading * D2R;
    const fwd = alt * Math.tan(clamp(cur.tilt ?? cam.tilt, 5, 84) * D2R);
    const tgt = state.geo.toLL(cur.e + fwd * Math.sin(h), cur.n + fwd * Math.cos(h));
    const opts = camMap.calculateCameraOptionsFromTo(
      new maplibregl.LngLat(cur.lon, cur.lat), alt, new maplibregl.LngLat(tgt[0], tgt[1]), 0);
    camMap.jumpTo(opts);
    const plume = plumeParticles(state.t, cur);
    camOverlay.setProps({ layers: plume.length ? [plumeLayer('cam-plume', plume)] : [] });
  }

  function drawCamOverlay(cur) {
    const cv = $('#camover');
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth;
    const H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const s = cur.s;
    const M = state.log.meta;
    const { cols, rows } = M.grid;
    const grid = Array.isArray(s.smoke_grid) ? s.smoke_grid : null;
    const cw = W / cols;
    const ch = H / rows;
    const counts = { Mạnh: 0, Vừa: 0, Nhẹ: 0 };

    if (cur.alt < 0.5) {
      ctx.fillStyle = 'rgba(15,23,42,.45)';
      ctx.fillRect(0, 0, W, H);
    }
    // grid lines
    ctx.strokeStyle = 'rgba(255,255,255,.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let c = 1; c < cols; c++) { ctx.moveTo(c * cw, 0); ctx.lineTo(c * cw, H); }
    for (let r = 1; r < rows; r++) { ctx.moveTo(0, r * ch); ctx.lineTo(W, r * ch); }
    ctx.stroke();
    // smoke-density cells
    if (grid && state.layers.smokegrid) {
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = grid[r * cols + c];
          const lv = levelOf(v);
          if (!lv) continue;
          counts[lv.name]++;
          ctx.fillStyle = cssRgb(lv.c, 0.18 + 0.4 * (v / 100));
          ctx.fillRect(c * cw + 1, r * ch + 1, cw - 2, ch - 2);
          ctx.strokeStyle = cssRgb(lv.c, 0.95);
          ctx.lineWidth = lv.name === 'Mạnh' ? 1.6 : 1;
          ctx.strokeRect(c * cw + 1, r * ch + 1, cw - 2, ch - 2);
        }
      }
      const mi = grid.indexOf(Math.max(...grid));
      if (grid[mi] >= 15) {
        const mc = mi % cols;
        const mr = Math.floor(mi / cols);
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.strokeRect(mc * cw, mr * ch, cw, ch);
        ctx.font = '600 10.5px Inter, sans-serif';
        tag(ctx, `đậm nhất ${grid[mi]}`, mc * cw + cw + 2, mr * ch + ch / 2 + 5, '#fff', 'rgba(127,29,29,.85)');
      }
    }
    // AI detection box
    if (s.smoke_conf != null && Array.isArray(s.smoke_box)) {
      const [x0, y0, x1, y1] = s.smoke_box;
      ctx.strokeStyle = '#a3e635';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H);
      ctx.setLineDash([]);
      tag(ctx, `KHÓI ${(s.smoke_conf * 100).toFixed(0)}%`, x0 * W, y0 * H - 3, '#1a2e05', '#bef264');
    }
    // HUD
    ctx.strokeStyle = 'rgba(255,255,255,.75)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(W / 2 - 10, H / 2); ctx.lineTo(W / 2 - 3, H / 2); ctx.moveTo(W / 2 + 3, H / 2); ctx.lineTo(W / 2 + 10, H / 2);
    ctx.moveTo(W / 2, H / 2 - 10); ctx.lineTo(W / 2, H / 2 - 3); ctx.moveTo(W / 2, H / 2 + 3); ctx.lineTo(W / 2, H / 2 + 10);
    ctx.stroke();
    ctx.textAlign = 'left';
    ctx.font = '600 11px ui-monospace, Menlo, monospace';
    const hud = [`● ${live.on ? 'LIVE' : 'REC'} ${fmtT(state.t)}`, `ALT ${num(cur.alt)} m  HDG ${num(cur.heading, 0).padStart(3, '0')}°`,
      `GIMBAL ${num(cur.tilt, 0)}°  AI ${num(s.ai_fps)} FPS`];
    hud.forEach((line, i) => tag(ctx, line, 6, 16 + i * 16, i === 0 ? '#fecaca' : '#e2e8f0', 'rgba(15,23,42,.55)'));
    if (s.roi) {
      ctx.font = '700 11px Inter, sans-serif';
      tag(ctx, '◎ KHÓA MỤC TIÊU', W - 118, 16, '#fff', 'rgba(37,99,235,.9)');
    }

    $('#cam-meta').textContent = `gimbal ${num(cur.tilt, 0)}° · FOV ${M.camera.hfov.toFixed(0)}°×${M.camera.vfov.toFixed(0)}° · lưới ${cols}×${rows}`;
    $('#grid-legend').innerHTML = SMOKE_LEVELS.map((l) => `<span><i style="background:${cssRgb(l.c)}"></i>${l.name} <b>${counts[l.name]}</b></span>`).join('') +
      (grid ? '' : '<span>log không có lưới khói</span>') +
      (s.smoke_conf != null ? `<span class="smoke">Khói ~${num(s.smoke_dist, 0)} m, hướng ${num(s.smoke_bearing, 0)}°</span>` : '');
  }

  function tag(ctx, txt, x, y, color, bg) {
    const w = ctx.measureText(txt).width + 8;
    x = clamp(x, 0, ctx.canvas.clientWidth - w);
    y = clamp(y, 14, ctx.canvas.clientHeight);
    ctx.fillStyle = bg;
    ctx.fillRect(x, y - 12, w, 16);
    ctx.fillStyle = color;
    ctx.fillText(txt, x + 4, y);
  }

  function loadGoogle(key) {
    return new Promise((resolve, reject) => {
      window.__gmReady = resolve;
      window.gm_authFailure = () => reject(new Error('Google Maps từ chối API key'));
      const sc = document.createElement('script');
      sc.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(key)}&v=weekly&callback=__gmReady`;
      sc.async = true;
      sc.onerror = reject;
      document.head.appendChild(sc);
    });
  }

  async function initGoogle(key, home) {
    await loadGoogle(key);
    const gmap = new google.maps.Map($('#map'), {
      center: { lat: home.lat, lng: home.lon }, zoom: 18, tilt: state.base === 'flat' ? 0 : 60, heading: 335,
      mapId: localStorage.getItem('uavmon.gmMapId') || 'DEMO_MAP_ID',
      mapTypeId: state.base === 'map' ? 'roadmap' : 'satellite', gestureHandling: 'greedy',
    });
    overlay = new deck.GoogleMapsOverlay({ interleaved: true, layers: [], getTooltip: tooltip, onClick: onMapClick });
    overlay.setMap(gmap);
    mapApi = {
      kind: 'google',
      home: (h) => gmap.moveCamera({ center: { lat: h.lat, lng: h.lon }, zoom: 18, tilt: state.base === 'flat' ? 0 : 60, heading: 335 }),
      center: (lon, lat) => gmap.moveCamera({ center: { lat, lng: lon } }),
      setBase: (b) => {
        gmap.setMapTypeId(b === 'map' ? 'roadmap' : 'satellite');
        gmap.moveCamera({ tilt: b === 'flat' ? 0 : 60 });
      },
    };
  }

  // ---------- UI ----------
  function buildControls() {
    const sel = $('#metric');
    sel.innerHTML = Object.entries(METRICS).map(([k, m]) => `<option value="${k}">Tô màu theo ${m.label} (${m.unit})</option>`).join('');
    sel.value = state.metric;
    sel.onchange = () => {
      state.metric = sel.value;
      state.idwKey = '';
      drawChartsBase();
      renderLegend();
      state.dirty = true;
    };
    $('#toggles').innerHTML = LAYERS.map(([k, label]) =>
      `<label><input type="checkbox" data-layer="${k}" ${state.layers[k] ? 'checked' : ''}>${label}</label>`).join('');
    document.querySelectorAll('[data-layer]').forEach((cb) => (cb.onchange = () => {
      state.layers[cb.dataset.layer] = cb.checked;
      state.idwKey = '';
      state.dirty = true;
    }));
    $('#drone-scale').oninput = (e) => { state.droneScale = +e.target.value; state.dirty = true; };
    document.querySelectorAll('#base-seg button').forEach((b) => {
      b.classList.toggle('on', b.dataset.base === state.base);
      b.onclick = () => {
        state.base = b.dataset.base;
        localStorage.setItem('uavmon.base', state.base);
        document.querySelectorAll('#base-seg button').forEach((x) => x.classList.toggle('on', x === b));
        if (mapApi) mapApi.setBase(state.base);
        if (camMap) camMap.setStyle(styleFor(state.base === 'map' ? 'map' : state.base));
        state.dirty = true;
      };
    });
    document.querySelectorAll('.tab-bar button').forEach((b) => (b.onclick = () => {
      state.tab = b.dataset.tab;
      document.querySelectorAll('.tab-bar button').forEach((x) => x.classList.toggle('on', x === b));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('on', p.dataset.pane === state.tab));
      state.lastUi = 0;
      state.dirty = true;
    }));
    $('#btn-home').onclick = goHome;
    $('#cp-csv').onclick = () => exportCheckpoints('csv');
    $('#cp-wpl').onclick = () => exportCheckpoints('wpl');
    $('#btn-play').onclick = togglePlay;
    $('#btn-start').onclick = () => seek(0);
    $('#speed').onchange = (e) => (state.speed = +e.target.value);
    $('#scrub').oninput = (e) => seek((e.target.value / 1000) * state.dur);
    $('#btn-demo').onclick = (e) => { e.target.closest('details').open = false; setLog(window.UAVSIM.generate()); };
    $('#btn-sil').onclick = (e) => { e.target.closest('details').open = false; loadLogUrl(SIL_LOG); };
    document.querySelectorAll('[data-export]').forEach((b) => (b.onclick = () => {
      b.closest('details').open = false;
      if (b.dataset.export === 'csv') exportCSV(); else exportJSON();
    }));
    const ldlg = $('#live-dlg');
    $('#btn-live').onclick = () => {
      $('#live-url').value = live.url || localStorage.getItem('uavmon.liveUrl') || 'http://localhost:8766/stream';
      $('#live-stop').hidden = !live.on;
      ldlg.showModal();
    };
    ldlg.addEventListener('close', () => {
      if (ldlg.returnValue === 'connect') {
        const u = $('#live-url').value.trim();
        if (u) startLive(u);
      } else if (ldlg.returnValue === 'stop') stopLive(true);
    });
    $('#btn-live-edge').onclick = () => {
      live.following = true;
      seek(state.dur);
    };
    $('#file').onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        setLog(parseFile(f.name, await f.text()));
      } catch (err) {
        alertBox(`Không đọc được log: ${err.message}`);
      }
      e.target.value = '';
    };
    const dlg = $('#settings');
    $('#btn-settings').onclick = () => {
      $('#gm-key').value = localStorage.getItem('uavmon.gmKey') || '';
      $('#gm-mapid').value = localStorage.getItem('uavmon.gmMapId') || '';
      dlg.showModal();
    };
    dlg.addEventListener('close', () => {
      if (dlg.returnValue === 'save') {
        const k = $('#gm-key').value.trim();
        if (k) localStorage.setItem('uavmon.gmKey', k); else localStorage.removeItem('uavmon.gmKey');
        const id = $('#gm-mapid').value.trim();
        if (id) localStorage.setItem('uavmon.gmMapId', id); else localStorage.removeItem('uavmon.gmMapId');
        location.reload();
      } else if (dlg.returnValue === 'clear') {
        localStorage.removeItem('uavmon.gmKey');
        localStorage.removeItem('uavmon.gmMapId');
        location.reload();
      }
    });
    window.addEventListener('keydown', (e) => {
      if (['INPUT', 'SELECT'].includes(e.target.tagName) && e.target.type !== 'range') return;
      if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
      if (e.code === 'KeyH') goHome();
      if (e.code === 'ArrowRight') seek(state.t + (e.shiftKey ? 10 : 1));
      if (e.code === 'ArrowLeft') seek(state.t - (e.shiftKey ? 10 : 1));
    });
    const cv = $('#charts');
    let drag = false;
    const seekX = (ev) => {
      const r = cv.getBoundingClientRect();
      seek(clamp((ev.clientX - r.left) / r.width, 0, 1) * state.dur);
    };
    cv.onpointerdown = (ev) => { drag = true; cv.setPointerCapture(ev.pointerId); seekX(ev); };
    cv.onpointermove = (ev) => drag && seekX(ev);
    cv.onpointerup = () => (drag = false);
    window.addEventListener('resize', () => { drawChartsBase(); state.dirty = true; });
    setTimeout(() => ($('#hint').style.opacity = 0), 9000);
  }

  const SIL_LOG = 'logs/nckh-sim.json';
  async function loadLogUrl(url) {
    try {
      const r = await fetch(url, { cache: 'no-store' });
      if (!r.ok) throw new Error(`${r.status} ${url}`);
      setLog(parseFile(url, await r.text()));
    } catch (err) {
      alertBox(`Không tải được ${url}: chạy "uv run nckh-sim --out ${url}" trong repo NCKH (${err.message})`);
    }
  }

  function alertBox(msg) {
    const box = $('#passes');
    box.innerHTML = `<h4>${msg}<button class="x">✕</button></h4>`;
    box.hidden = false;
    box.querySelector('.x').onclick = () => (box.hidden = true);
  }

  function renderLegend() {
    const m = METRICS[state.metric];
    const grad = RAMP.map(([f, c]) => `${cssRgb(c)} ${f * 100}%`).join(',');
    $('#legend').innerHTML = `<b>${m.label}</b> <span style="color:var(--muted)">(${m.unit}) · đường bay, lưới đo</span>` +
      `<div class="ramp" style="background:linear-gradient(90deg,${grad})"></div>` +
      `<div class="ends"><span>≤ ${m.lo}</span><span>${((m.lo + m.hi) / 2).toFixed(m.fix)}</span><span>≥ ${m.hi}</span></div>` +
      '<div class="items">' +
      SMOKE_LEVELS.map((l) => `<span style="--c:${cssRgb(l.c)}">Lưới khói camera: ${l.name}</span>`).join('') +
      '<span style="--c:#2563eb">Hàng rào địa lý · vòng đỏ: trần bay</span>' +
      '<span style="--c:#f59e0b">Khu dân cư</span></div>';
  }

  function goHome() {
    // Back to the initial view; following the UAV would immediately pull the view away again.
    state.layers.follow = false;
    const cb = document.querySelector('[data-layer="follow"]');
    if (cb) cb.checked = false;
    $('#passes').hidden = true;
    if (mapApi && state.log) mapApi.home(state.log.meta.home);
  }

  function seek(t) {
    state.t = clamp(t, 0, state.dur);
    if (live.on) live.following = state.t >= state.dur - 1;
    state.dirty = true;
    state.lastUi = 0;
  }

  function togglePlay() {
    if (state.t >= state.dur) state.t = 0;
    state.playing = !state.playing;
    updatePlay();
  }

  function updatePlay() {
    $('#btn-play').textContent = state.playing ? '❚❚' : '▶';
  }

  function renderEvents() {
    const ev = state.log.events;
    $('#events').innerHTML = ev.map((e, i) =>
      `<li data-i="${i}" class="${e.level || 'info'}"><time>${fmtT(e.t)}</time><span>${e.text}</span></li>`).join('') ||
      '<li class="info"><time></time><span>Log không có sự kiện.</span></li>';
    document.querySelectorAll('#events li[data-i]').forEach((li) => (li.onclick = () => seek(ev[+li.dataset.i].t)));
  }

  function updateEvents() {
    let cur = -1;
    let alerts = 0;
    state.log.events.forEach((e, i) => {
      if (e.t <= state.t + 0.01) {
        cur = i;
        if (e.level === 'alert') alerts++;
      }
    });
    $('#ev-count').textContent = alerts ? alerts : '';
    document.querySelectorAll('#events li[data-i]').forEach((li) => {
      const i = +li.dataset.i;
      li.classList.toggle('future', i > cur);
      li.classList.toggle('current', i === cur);
    });
    const el = document.querySelector('#events li.current');
    if (el && state.tab === 'events' && state.playing) el.scrollIntoView({ block: 'nearest' });
  }

  function updatePanels(cur) {
    const s = cur.s;
    const M = state.log.meta;
    const set = (id, v) => ($(id).textContent = v);
    const modeEl = $('#mode');
    modeEl.textContent = s.armed === false ? 'Chưa ARM' : modeName(s.mode || '-');
    modeEl.className = `mode ${s.armed === false ? 'off' : s.mode || ''}`;
    set('#phase-s', (s.phase || '') + (s.track_mode ? (s.track_mode === 'cast' ? ' · zigzag tìm lại vệt' : ' · trong vệt, bay ngược gió') : ''));
    set('#s-alt', `${num(cur.alt)} m`);
    $('#b-alt').style.width = `${clamp(cur.alt / M.ceiling, 0, 1) * 100}%`;
    $('#b-alt').style.background = cur.alt > M.ceiling - 0.5 ? 'var(--bad)' : 'var(--accent)';
    set('#s-alt-sub', s.cmd_alt > M.ceiling ? `lệnh ${s.cmd_alt} m bị chặn` : `trần ${M.ceiling} m`);
    set('#s-bat', `${num(s.battery_pct, 0)}%`);
    const bp = s.battery_pct ?? 0;
    $('#b-bat').style.width = `${clamp(bp, 0, 100)}%`;
    $('#b-bat').style.background = bp < 30 ? 'var(--bad)' : bp < 50 ? 'var(--warn)' : 'var(--ok)';
    set('#s-bat-sub', `${num(s.voltage, 1)} V · ${num(s.current, 0)} A`);
    set('#s-spd', `${num(s.speed)}`);
    set('#s-spd-sub', `m/s · mũi ${num(cur.heading, 0)}°`);
    set('#s-home', `${num(s.dist_home, 0)} m`);
    set('#s-home-sub', M.geofence ? `giới hạn ${M.geofence.radius} m` : '');
    const kv = [
      ['GPS', s.sats != null ? `${s.sats} vt · HDOP ${num(s.hdop, 2)}` : '-'],
      ['Telemetry', s.rssi != null ? `${s.rssi} dBm` : '-'],
      ['Lưu lượng mẫu', s.flow_lpm != null ? `${num(s.flow_lpm, 2)} L/ph` : '-'],
      ['Dòng tiêu thụ', s.mah != null ? `${num(s.mah, 0)} mAh` : '-'],
      ['Gió', s.wind_spd != null ? `${num(s.wind_spd)} m/s · ${num(s.wind_dir, 0)}°` : '-'],
      ['Nhiệt / ẩm', s.temp != null ? `${num(s.temp)} °C · ${num(s.rh, 0)}%` : '-'],
    ];
    $('#kv-sys').innerHTML = kv.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join('');

    const alerts = [];
    $('#aq-body').innerHTML = ['pm25', 'pm10', 'co', 'no2', 'so2', 'voc'].map((k) => {
      const m = METRICS[k];
      const v = s[k];
      const b = s[m.base];
      const d = v != null && b != null ? v - b : null;
      const hi = d != null && d > ANOMALY_DELTA[k];
      if (hi) alerts.push(m.label);
      const c = rampColor((v - m.lo) / (m.hi - m.lo));
      return `<tr class="${hi ? 'hi' : ''}"><td><i style="background:${v == null ? '#cbd5e1' : cssRgb(c)}"></i>${m.label} <small>${m.unit}</small></td>` +
        `<td>${num(v, m.fix)}</td><td>${num(b, m.fix)}</td><td>${d == null ? '-' : (d >= 0 ? '+' : '') + d.toFixed(m.fix)}</td></tr>`;
    }).join('');
    const al = $('#aq-alert');
    al.hidden = !alerts.length;
    al.textContent = alerts.length ? `Vượt mức nền: ${alerts.join(', ')}` : '';
    $('#aq-dot').hidden = !alerts.length;

    if (s.wind_dir != null) {
      $('#wind').innerHTML = `<svg width="32" height="32" viewBox="-17 -17 34 34"><circle r="15" fill="#f1f5f9" stroke="#cbd5e1"/>` +
        `<text y="-9" text-anchor="middle" font-size="7" fill="#64748b">B</text>` +
        `<g transform="rotate(${(s.wind_dir + 180) % 360})"><path d="M0 -10 L4 2 L0 -1 L-4 2 Z" fill="#2563eb"/><line y1="-1" y2="10" stroke="#2563eb" stroke-width="2"/></g></svg>` +
        `<div><b>Gió ${num(s.wind_spd)} m/s</b><br><span style="color:var(--muted)">thổi từ ${num(s.wind_dir, 0)}°</span></div>`;
      $('#wind').hidden = false;
    } else $('#wind').hidden = true;

    drawThermal(cur);
    if (state.tab === 'raw') {
      $('#raw').innerHTML = Object.entries(s).filter(([k]) => !k.startsWith('_')).map(([k, v]) => {
        let txt = v == null ? '-' : v;
        if (Array.isArray(v) && v.length > 8) txt = `[${v.length} giá trị, max ${Math.max(...v)}]`;
        else if (Array.isArray(v)) txt = `[${v.join(', ')}]`;
        return `<tr><td>${k}</td><td>${txt}</td></tr>`;
      }).join('');
    }

    const cps = checkpoints();
    const zs = zones();
    $('#cp-count').textContent = cps.length + zs.length || '';
    const dot = (c) => `<i style="display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;background:rgb(${cpRgb(c)})"></i>`;
    $('#cp-body').innerHTML = cps.map((c) => `<tr><td>${dot(c)}<b>✓ ${c.label || 'Checkpoint'}</b></td><td>${(+c.lat).toFixed(6)}, ${(+c.lon).toFixed(6)}</td>` +
      `<td>${num(+c.r, c.r < 2 ? 2 : 0)} m</td><td>${fmtT(c.t)}</td></tr>`).join('') +
      zs.map((z) => `<tr><td>${dot(z)}▱ ${z.label}</td><td>${z.polygon.length} đỉnh</td><td>~${z.area_m2} m²</td><td>${fmtT(z.t)}</td></tr>`).join('') ||
      '<tr><td colspan="4" style="color:var(--muted)">Chưa có checkpoint nào tới thời điểm này.</td></tr>';
    $('#clock').textContent = `${fmtT(state.t)} / ${fmtT(state.dur)}`;
    $('#phase').textContent = s.phase || '';
    $('#phase').title = s.phase || '';
    $('#scrub').value = Math.round((state.t / state.dur) * 1000);
    updateEvents();
  }

  // ---------- thermal inset ----------
  const IRON = [[0, [0, 0, 20]], [0.25, [80, 0, 140]], [0.5, [200, 40, 70]], [0.75, [250, 150, 20]], [1, [255, 250, 220]]];
  function iron(f) {
    f = clamp(f, 0, 1);
    for (let i = 1; i < IRON.length; i++) {
      if (f <= IRON[i][0]) {
        const [f0, c0] = IRON[i - 1];
        const [f1, c1] = IRON[i];
        const k = (f - f0) / (f1 - f0);
        return [0, 1, 2].map((j) => Math.round(c0[j] + (c1[j] - c0[j]) * k));
      }
    }
    return IRON[IRON.length - 1][1];
  }
  const thermalSrc = document.createElement('canvas');
  thermalSrc.width = 32;
  thermalSrc.height = 24;

  function drawThermal(cur) {
    const s = cur.s;
    const cv = $('#thermal');
    const ctx = cv.getContext('2d');
    const W = cv.width;
    const H = cv.height;
    if (s.hot_max == null) { cv.style.display = 'none'; return; }
    cv.style.display = '';
    // The 32x24 frame is not stored in the log; it is rebuilt from the logged hotspot (max, u, v).
    const vals = new Float32Array(32 * 24);
    const cx = s.hot_u != null ? ((s.hot_u + 1) / 2) * 31 : null;
    const cy = s.hot_v != null ? (1 - (s.hot_v + 1) / 2) * 23 : null;
    const sig = s.hot_range ? Math.max(0.7, 1.6 * (20 / s.hot_range)) : 1;
    let lo = Infinity;
    let hi = -Infinity;
    for (let y = 0; y < 24; y++) {
      for (let x = 0; x < 32; x++) {
        let v = 31.5 + 0.9 * Math.sin((x + cur.e * 0.8) * 0.35) * Math.cos((y + cur.n * 0.8) * 0.3) +
          0.35 * ((Math.sin((x * 31 + y * 17) * 12.9898 + s.t) * 43758.5) % 1);
        if (cx != null) v += (s.hot_max - 32) * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sig * sig));
        vals[y * 32 + x] = v;
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    }
    hi = Math.max(hi, lo + 14);
    const sctx = thermalSrc.getContext('2d');
    const img = sctx.createImageData(32, 24);
    for (let i = 0; i < vals.length; i++) img.data.set([...iron((vals[i] - lo) / (hi - lo)), 255], i * 4);
    sctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(thermalSrc, 0, 0, W, H);
    ctx.font = '600 10px Inter, sans-serif';
    ctx.textAlign = 'left';
    if (cx != null && s.hot_max > 45) {
      const px = ((cx + 0.5) / 32) * W;
      const py = ((cy + 0.5) / 24) * H;
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(px - 6, py); ctx.lineTo(px + 6, py); ctx.moveTo(px, py - 6); ctx.lineTo(px, py + 6);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(15,23,42,.7)';
    ctx.fillRect(0, 0, W, 15);
    ctx.fillStyle = '#fde68a';
    ctx.fillText(`NHIỆT max ${s.hot_max.toFixed(0)}°C`, 4, 11);
  }

  // ---------- charts ----------
  const chartBase = document.createElement('canvas');
  function drawChartsBase() {
    if (!state.log) return;
    const cv = $('#charts');
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth;
    const H = cv.clientHeight;
    cv.width = chartBase.width = W * dpr;
    cv.height = chartBase.height = H * dpr;
    const ctx = chartBase.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const S = state.log.samples;
    const m = METRICS[state.metric];
    const vals = S.map((s) => s[state.metric]).filter((v) => v != null);
    const rows = [
      { key: 'alt', label: 'Độ cao (m)', lo: 0, hi: Math.max(state.log.meta.ceiling + 2, ...S.map((s) => s.alt)), color: '#2563eb', ref: state.log.meta.ceiling },
      { key: 'battery_pct', label: 'Pin (%)', lo: 0, hi: 100, color: '#16a34a' },
      { key: state.metric, label: `${m.label} (${m.unit})`, lo: Math.min(...vals), hi: Math.max(...vals), ramp: true },
    ];
    const rh = (H - 4) / rows.length;
    const x = (t) => (t / state.dur) * W;
    rows.forEach((r, ri) => {
      const y0 = ri * rh + 2;
      ctx.fillStyle = ri % 2 ? '#f8fafc' : '#ffffff';
      ctx.fillRect(0, y0, W, rh);
      if (!Number.isFinite(r.lo) || !Number.isFinite(r.hi)) return;
      const span = r.hi - r.lo || 1;
      const y = (v) => y0 + rh - 3 - ((v - r.lo) / span) * (rh - 6);
      if (r.ref != null) {
        ctx.strokeStyle = 'rgba(220,38,38,.55)';
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(0, y(r.ref)); ctx.lineTo(W, y(r.ref)); ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.lineWidth = 1.5;
      if (r.ramp) {
        for (let i = 1; i < S.length; i++) {
          if (S[i][r.key] == null || S[i - 1][r.key] == null) continue;
          ctx.strokeStyle = cssRgb(metricColor(S[i][r.key]));
          ctx.beginPath(); ctx.moveTo(x(S[i - 1].t), y(S[i - 1][r.key])); ctx.lineTo(x(S[i].t), y(S[i][r.key])); ctx.stroke();
        }
      } else {
        ctx.strokeStyle = r.color;
        ctx.beginPath();
        S.forEach((s, i) => (s[r.key] == null ? 0 : i ? ctx.lineTo(x(s.t), y(s[r.key])) : ctx.moveTo(x(s.t), y(s[r.key]))));
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(255,255,255,.8)';
      ctx.fillRect(3, y0 + 2, ctx.measureText(r.label).width + 8, 12);
      ctx.fillStyle = '#64748b';
      ctx.font = '10.5px Inter, sans-serif';
      ctx.fillText(r.label, 6, y0 + 11);
    });
    for (const e of state.log.events) {
      ctx.fillStyle = e.level === 'alert' ? '#dc2626' : e.level === 'warn' ? '#d97706' : '#94a3b8';
      ctx.fillRect(x(e.t) - 1, 0, 2, 6);
    }
  }

  function drawChartsCursor() {
    const cv = $('#charts');
    const ctx = cv.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(chartBase, 0, 0);
    const dpr = window.devicePixelRatio || 1;
    const xx = (state.t / state.dur) * cv.width;
    ctx.fillStyle = 'rgba(37,99,235,.08)';
    ctx.fillRect(0, 0, xx, cv.height);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(xx - dpr, 0, 2 * dpr, cv.height);
  }

  // ---------- loop ----------
  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.25, (now - last) / 1000);
    last = now;
    if (live.on && now - (live.badgeAt || 0) > 500) {
      live.badgeAt = now;
      updateBadge();
      if (state.log === live.L) $('#log-name').textContent = `Phiên trực tiếp · ${live.L.samples.length} mẫu · ${fmtT(state.dur)}`;
    }
    if (live.on && state.log === live.L) {
      if (live.chartsDirty && now - (live.chartsAt || 0) > 1500) {
        live.chartsAt = now;
        live.chartsDirty = false;
        drawChartsBase();
      }
      if (live.following) {
        // Render ~0.5 s behind the newest sample so motion stays smooth between packets.
        const target = state.dur - 0.5;
        state.t = Math.abs(target - state.t) > 2 ? target : Math.min(state.dur, state.t + dt);
        state.t = Math.max(0, state.t);
        state.dirty = true;
      }
    }
    if (state.log) {
      if (state.playing) {
        state.t += dt * state.speed;
        if (state.t >= state.dur) {
          state.t = state.dur;
          state.playing = false;
          if (live.on) live.following = true;
          updatePlay();
        }
        state.dirty = true;
      }
      if (state.dirty && overlay) {
        const cur = current();
        overlay.setProps({ layers: buildLayers(cur) });
        updateCamera(cur);
        drawCamOverlay(cur);
        if (state.layers.follow && mapApi) mapApi.center(cur.lon, cur.lat);
        if (now - state.lastUi > 120) {
          updatePanels(cur);
          drawChartsCursor();
          state.lastUi = now;
        }
        state.dirty = state.playing;
      }
    }
    requestAnimationFrame(frame);
  }

  async function main() {
    buildControls();
    renderLegend();
    const log = window.UAVSIM.generate();
    const home = log.meta.home;
    const key = new URLSearchParams(location.search).get('gmapsKey') || localStorage.getItem('uavmon.gmKey');
    try {
      if (key) await initGoogle(key, home); else initMapLibre(home);
    } catch (err) {
      console.warn('Google Maps failed, falling back to MapLibre', err);
      $('#map').innerHTML = '';
      initMapLibre(home);
      alertBox('Không tải được Google Maps (kiểm tra API key), đang dùng bản đồ mặc định.');
    }
    initCamera();
    setLog(log);
    const q = new URLSearchParams(location.search);
    if (q.get('log')) await loadLogUrl(q.get('log'));
    const t0 = parseFloat(q.get('t'));
    if (Number.isFinite(t0)) seek(t0);
    if (q.get('live')) startLive(q.get('live'));
    if (q.get('tab')) document.querySelector(`.tab-bar [data-tab="${q.get('tab')}"]`)?.click();
    requestAnimationFrame(frame);
  }

  window.__uavmon = { state, seek, live, startLive, stopLive };
  main();
})();
