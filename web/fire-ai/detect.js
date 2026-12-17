// ① Fire-circle detection on real frames, in the browser.
// Model: the Kaggle-trained YOLO11n-seg export (e4_mask_ratio2, seed 2), run with ONNX Runtime Web.
// Post-processing mirrors uav_core.perception: mask -> minimum enclosing circle -> fill-ratio
// gate -> HSV colour vote with the fitted ranges in config/hsv_calib.json.
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const MODEL_URL = 'model/e4_mask_ratio2-seed2.onnx';
  const HSV_URL = '../../config/hsv_calib.json';
  const S = 640; // model input
  const P = 160; // prototype resolution
  const CLASSES = ['circle', 'semicircle', 'H_landing'];
  const CLASS_VI = { circle: 'Vòng lửa', semicircle: 'Nửa vòng', H_landing: 'Bãi đáp H' };
  const COLOR_VI = { red: 'Đỏ', yellow: 'Vàng', blue: 'Xanh' };
  const COLOR_RGB = { red: [252, 42, 27], yellow: [250, 220, 55], blue: [60, 0, 251] };
  const CLASS_RGB = { circle: [236, 72, 153], semicircle: [168, 85, 247], H_landing: [34, 197, 94] };
  // uav_core.config.PerceptionConfig defaults
  const FILL_MIN = 0.4;
  const COLOR_THRESHOLD = 0.25;
  const EDGE_MARGIN = 5;
  const NMS_IOU = 0.6;

  const st = { session: null, hsv: null, frames: null, subset: 'test', idx: 0, img: null, dets: [], gt: [], hsvMask: null, conf: 0.25, raw: null };

  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  ort.env.wasm.numThreads = 1; // no cross-origin isolation on a plain static server

  const msg = (t) => ($('#viewer-msg').textContent = t);

  // ---------- geometry ----------
  function hull(pts) {
    pts = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [];
    for (const p of pts) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    const up = [];
    for (let i = pts.length - 1; i >= 0; i--) {
      const p = pts[i];
      while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop();
      up.push(p);
    }
    return lo.slice(0, -1).concat(up.slice(0, -1));
  }
  const inC = (c, p) => Math.hypot(p[0] - c.x, p[1] - c.y) <= c.r + 1e-7;
  const c2 = (a, b) => ({ x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, r: Math.hypot(a[0] - b[0], a[1] - b[1]) / 2 });
  function c3(a, b, c) {
    const d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if (Math.abs(d) < 1e-12) return [c2(a, b), c2(a, c), c2(b, c)].sort((p, q) => q.r - p.r)[0];
    const A = a[0] ** 2 + a[1] ** 2, B = b[0] ** 2 + b[1] ** 2, C = c[0] ** 2 + c[1] ** 2;
    const x = (A * (b[1] - c[1]) + B * (c[1] - a[1]) + C * (a[1] - b[1])) / d;
    const y = (A * (c[0] - b[0]) + B * (a[0] - c[0]) + C * (b[0] - a[0])) / d;
    return { x, y, r: Math.hypot(a[0] - x, a[1] - y) };
  }
  // Minimum enclosing circle (Welzl, iterative) - the cv2.minEnclosingCircle step.
  function minCircle(pts) {
    let c = null;
    for (let i = 0; i < pts.length; i++) {
      if (c && inC(c, pts[i])) continue;
      c = { x: pts[i][0], y: pts[i][1], r: 0 };
      for (let j = 0; j < i; j++) {
        if (inC(c, pts[j])) continue;
        c = c2(pts[i], pts[j]);
        for (let k = 0; k < j; k++) if (!inC(c, pts[k])) c = c3(pts[i], pts[j], pts[k]);
      }
    }
    return c || { x: 0, y: 0, r: 0 };
  }

  // OpenCV 8-bit HSV (H 0..180)
  function hsvOf(r, g, b) {
    const v = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    const d = v - mn;
    const s = v === 0 ? 0 : (255 * d) / v;
    let h = 0;
    if (d > 0) {
      if (v === r) h = (60 * (g - b)) / d;
      else if (v === g) h = 120 + (60 * (b - r)) / d;
      else h = 240 + (60 * (r - g)) / d;
      if (h < 0) h += 360;
    }
    return [Math.round(h / 2), Math.round(s), v];
  }
  function colorHits(h, s, v) {
    const out = [];
    for (const [name, ranges] of Object.entries(st.hsv)) {
      if (ranges.some(({ lo, hi }) => h >= lo[0] && h <= hi[0] && s >= lo[1] && s <= hi[1] && v >= lo[2] && v <= hi[2])) out.push(name);
    }
    return out;
  }

  // ---------- inference ----------
  function letterbox(img) {
    const r = Math.min(S / img.naturalWidth, S / img.naturalHeight);
    const nw = Math.round(img.naturalWidth * r);
    const nh = Math.round(img.naturalHeight * r);
    const px = Math.floor((S - nw) / 2);
    const py = Math.floor((S - nh) / 2);
    const c = document.createElement('canvas');
    c.width = c.height = S;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, S, S);
    ctx.drawImage(img, px, py, nw, nh);
    const d = ctx.getImageData(0, 0, S, S).data;
    const t = new Float32Array(3 * S * S);
    for (let i = 0; i < S * S; i++) {
      t[i] = d[i * 4] / 255;
      t[S * S + i] = d[i * 4 + 1] / 255;
      t[2 * S * S + i] = d[i * 4 + 2] / 255;
    }
    return { tensor: new ort.Tensor('float32', t, [1, 3, S, S]), r, px, py, nw, nh };
  }

  const iou = (a, b) => {
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9);
  };

  async function infer(img) {
    const lb = letterbox(img);
    const t0 = performance.now();
    const out = await st.session.run({ images: lb.tensor });
    const ms = performance.now() - t0;
    st.raw = { o0: out.output0.data, o1: out.output1.data, lb, ms };
  }

  function decode() {
    const { o0, o1, lb } = st.raw;
    const N = 8400;
    const cand = [];
    for (let i = 0; i < N; i++) {
      let best = -1, cls = 0;
      for (let c = 0; c < 3; c++) {
        const v = o0[(4 + c) * N + i];
        if (v > best) { best = v; cls = c; }
      }
      if (best < st.conf) continue;
      const cx = o0[i], cy = o0[N + i], w = o0[2 * N + i], h = o0[3 * N + i];
      cand.push({ i, cls, score: best, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
    }
    cand.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const c of cand) {
      if (keep.every((k) => k.cls !== c.cls || iou(k, c) < NMS_IOU)) keep.push(c);
      if (keep.length >= 50) break;
    }
    const W = st.img.naturalWidth;
    const H = st.img.naturalHeight;
    return keep.map((k) => {
      // mask = sigmoid(coef . protos), cropped to the box, at 160x160
      const coef = new Float32Array(32);
      for (let j = 0; j < 32; j++) coef[j] = o0[(7 + j) * N + k.i];
      const bx1 = Math.max(0, Math.floor(k.x1 / 4)), by1 = Math.max(0, Math.floor(k.y1 / 4));
      const bx2 = Math.min(P - 1, Math.ceil(k.x2 / 4)), by2 = Math.min(P - 1, Math.ceil(k.y2 / 4));
      const mask = new Uint8Array(P * P);
      const pts = [];
      let area = 0;
      for (let y = by1; y <= by2; y++) {
        for (let x = bx1; x <= bx2; x++) {
          let s = 0;
          const o = y * P + x;
          for (let j = 0; j < 32; j++) s += coef[j] * o1[j * P * P + o];
          if (s > 0) { // sigmoid(s) > 0.5
            mask[o] = 1;
            area++;
            pts.push([x, y]);
          }
        }
      }
      const cls = CLASSES[k.cls];
      const toImg = (x, y) => [(x * 4 + 2 - lb.px) / lb.r, (y * 4 + 2 - lb.py) / lb.r];
      let circle = null, fill = 0, edge = false, color = null, colorFrac = 0, fracs = {};
      if (pts.length >= 3) {
        const hp = hull(pts);
        const cm = minCircle(hp); // mask space -> fill ratio, as in extract_geometry
        fill = Math.min(1, area / Math.max(1, Math.PI * cm.r ** 2));
        const ci = minCircle(hp.map(([x, y]) => toImg(x, y))); // frame space -> centre and radius
        circle = ci;
        const xs = hp.map((p) => toImg(...p)[0]), ys = hp.map((p) => toImg(...p)[1]);
        edge = Math.min(...xs) <= EDGE_MARGIN || Math.min(...ys) <= EDGE_MARGIN || Math.max(...xs) >= W - EDGE_MARGIN || Math.max(...ys) >= H - EDGE_MARGIN;
        if (cls !== 'H_landing') ({ color, colorFrac, fracs } = colorVote(mask, lb));
      }
      return { cls, score: k.score, mask, area, circle, fill, edge, color, colorFrac, fracs };
    });
  }

  // Share of mask pixels inside each colour's HSV ranges; best one wins if >= threshold.
  function colorVote(mask, lb) {
    const img = st.pixels;
    const W = st.img.naturalWidth;
    const H = st.img.naturalHeight;
    const counts = { red: 0, yellow: 0, blue: 0 };
    let total = 0;
    for (let y = 0; y < H; y++) {
      const my = Math.floor((y * lb.r + lb.py) / 4);
      for (let x = 0; x < W; x++) {
        const mx = Math.floor((x * lb.r + lb.px) / 4);
        if (!mask[my * P + mx]) continue;
        total++;
        const o = (y * W + x) * 4;
        const [h, s, v] = hsvOf(img[o], img[o + 1], img[o + 2]);
        for (const c of colorHits(h, s, v)) counts[c]++;
      }
    }
    let best = null, bf = 0;
    const fracs = {};
    for (const c of Object.keys(counts)) {
      fracs[c] = counts[c] / Math.max(1, total);
      if (fracs[c] > bf) { best = c; bf = fracs[c]; }
    }
    return { color: bf >= COLOR_THRESHOLD ? best : null, colorFrac: bf, fracs };
  }

  // ---------- drawing ----------
  function verdict(d) {
    if (d.cls === 'H_landing') return ['ok', 'Bãi đáp'];
    if (d.cls === 'semicircle') return ['warn', 'Nửa vòng: bỏ qua'];
    if (!d.circle) return ['bad', 'Mặt nạ rỗng'];
    if (d.fill < FILL_MIN) return ['bad', 'Không đặc (vòng/cung)'];
    if (!d.color) return ['bad', 'Không rõ màu'];
    return ['ok', `Mục tiêu ${COLOR_VI[d.color]}${d.edge ? ' · chạm mép' : ''}`];
  }

  function draw() {
    const cv = $('#img-canvas');
    const img = st.img;
    if (!img) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext('2d');
    ctx.drawImage(img, 0, 0);
    const lw = Math.max(2, W / 320);

    if ($('#show-hsv').checked) {
      const ov = ctx.createImageData(W, H);
      const px = st.pixels;
      for (let i = 0; i < W * H; i++) {
        const [h, s, v] = hsvOf(px[i * 4], px[i * 4 + 1], px[i * 4 + 2]);
        const hit = colorHits(h, s, v)[0];
        if (hit) ov.data.set([...COLOR_RGB[hit], 200], i * 4);
      }
      const oc = document.createElement('canvas');
      oc.width = W; oc.height = H;
      oc.getContext('2d').putImageData(ov, 0, 0);
      ctx.fillStyle = 'rgba(0,0,0,.45)';
      ctx.fillRect(0, 0, W, H);
      ctx.drawImage(oc, 0, 0);
    }

    if ($('#show-gt').checked) {
      ctx.setLineDash([8, 6]);
      ctx.lineWidth = lw;
      for (const g of st.gt) {
        ctx.strokeStyle = 'rgba(255,255,255,.95)';
        ctx.beginPath();
        g.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x * W, y * H) : ctx.moveTo(x * W, y * H)));
        ctx.closePath();
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    const lb = st.raw?.lb;
    st.dets.forEach((d, n) => {
      const [kind] = verdict(d);
      const rgb = d.color ? COLOR_RGB[d.color] : CLASS_RGB[d.cls];
      if ($('#show-mask').checked && lb) {
        const mc = document.createElement('canvas');
        mc.width = mc.height = P;
        const mctx = mc.getContext('2d');
        const id = mctx.createImageData(P, P);
        for (let i = 0; i < P * P; i++) if (d.mask[i]) id.data.set([...rgb, 110], i * 4);
        mctx.putImageData(id, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(mc, lb.px / 4, lb.py / 4, lb.nw / 4, lb.nh / 4, 0, 0, W, H);
      }
      if ($('#show-circle').checked && d.circle) {
        const c = d.circle;
        ctx.lineWidth = lw * 1.3;
        ctx.strokeStyle = kind === 'ok' ? '#fff' : kind === 'warn' ? '#fde68a' : '#fca5a5';
        if (kind === 'bad') ctx.setLineDash([6, 5]);
        ctx.beginPath();
        ctx.arc(c.x, c.y, c.r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(c.x - 6, c.y); ctx.lineTo(c.x + 6, c.y); ctx.moveTo(c.x, c.y - 6); ctx.lineTo(c.x, c.y + 6);
        ctx.stroke();
        const label = `${n + 1} ${d.cls === 'H_landing' ? 'H' : d.color ? COLOR_VI[d.color] : CLASS_VI[d.cls]} ${(d.score * 100).toFixed(0)}%`;
        ctx.font = `600 ${Math.round(W / 50)}px Inter, sans-serif`;
        const tw = ctx.measureText(label).width + 10;
        const ty = Math.max(18, c.y - c.r - 6);
        ctx.fillStyle = kind === 'ok' ? 'rgba(15,23,42,.85)' : 'rgba(127,29,29,.85)';
        ctx.fillRect(c.x - tw / 2, ty - W / 50, tw, W / 50 + 6);
        ctx.fillStyle = '#fff';
        ctx.textAlign = 'center';
        ctx.fillText(label, c.x, ty);
      }
    });

    const counts = st.dets.reduce((a, d) => ((a[verdict(d)[0]] = (a[verdict(d)[0]] || 0) + 1), a), {});
    $('#det-sum').textContent = `${st.dets.length} phát hiện · ${counts.ok || 0} dùng được` + (st.gt.length ? ` · nhãn người: ${st.gt.length}` : '');
    $('#det-body').innerHTML = st.dets.map((d, n) => {
      const [kind, text] = verdict(d);
      const col = d.cls === 'H_landing' ? '-' : d.color
        ? `<i class="sw" style="background:rgb(${COLOR_RGB[d.color]})"></i>${COLOR_VI[d.color]} ${(d.colorFrac * 100).toFixed(0)}%`
        : `<span class="bad">- (${(d.colorFrac * 100).toFixed(0)}%)</span>`;
      return `<tr><td>${n + 1}</td><td>${CLASS_VI[d.cls]}</td><td>${(d.score * 100).toFixed(0)}%</td><td>${col}</td>` +
        `<td>${d.cls === 'H_landing' ? '-' : d.fill.toFixed(2)}</td><td class="${kind}">${text}</td></tr>`;
    }).join('') || '<tr><td colspan="6" style="color:var(--muted)">Không có phát hiện trên ngưỡng.</td></tr>';
    $('#infer-ms').textContent = st.raw ? `${st.raw.ms.toFixed(0)} ms / ảnh` : '-';
  }

  // ---------- frames ----------
  const list = () => st.frames.subsets[st.subset];

  async function loadImage(src) {
    const img = new Image();
    img.src = src;
    await img.decode();
    return img;
  }

  async function runOn(img, gt) {
    st.img = img;
    const c = document.createElement('canvas');
    c.width = img.naturalWidth;
    c.height = img.naturalHeight;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    st.pixels = ctx.getImageData(0, 0, c.width, c.height).data;
    st.gt = gt;
    if (!st.session) { draw(); return; }
    msg('Đang chạy mô hình…');
    await infer(img);
    st.dets = decode();
    msg('');
    draw();
  }

  async function show(i) {
    const L = list();
    st.idx = (i + L.length) % L.length;
    const f = L[st.idx];
    $('#frame-name').textContent = `${st.idx + 1}/${L.length} · frame ${f.frame}`;
    document.querySelectorAll('#strip img').forEach((im, k) => im.classList.toggle('on', k === st.idx));
    document.querySelector('#strip img.on')?.scrollIntoView({ block: 'nearest', inline: 'center' });
    const img = await loadImage(st.frames.image_dir + f.image);
    let gt = [];
    if (f.label) {
      const txt = await (await fetch(st.frames.label_dir + f.label)).text();
      gt = txt.trim().split('\n').filter(Boolean).map((l) => {
        const v = l.trim().split(/\s+/).map(Number);
        const pts = [];
        for (let k = 1; k + 1 < v.length; k += 2) pts.push([v[k], v[k + 1]]);
        return { cls: CLASSES[v[0]], pts };
      });
    }
    await runOn(img, gt);
  }

  function buildStrip() {
    $('#strip').innerHTML = list().map((f, k) => `<img loading="lazy" data-k="${k}" src="${st.frames.image_dir + f.image}" alt="frame ${f.frame}">`).join('');
    document.querySelectorAll('#strip img').forEach((im) => (im.onclick = () => show(+im.dataset.k)));
  }

  async function main() {
    ['show-mask', 'show-circle', 'show-gt', 'show-hsv'].forEach((id) => ($('#' + id).onchange = draw));
    $('#conf').oninput = (e) => {
      st.conf = +e.target.value;
      $('#conf-v').textContent = st.conf.toFixed(2);
      if (st.raw) { st.dets = decode(); draw(); }
    };
    $('#prev').onclick = () => show(st.idx - 1);
    $('#next').onclick = () => show(st.idx + 1);
    $('#subset').onchange = (e) => { st.subset = e.target.value; buildStrip(); show(0); };
    $('#upload').onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      $('#frame-name').textContent = f.name;
      document.querySelectorAll('#strip img').forEach((im) => im.classList.remove('on'));
      await runOn(await loadImage(URL.createObjectURL(f)), []);
    };
    window.addEventListener('keydown', (e) => {
      if (!$('#page-detect').classList.contains('on') || ['INPUT', 'SELECT'].includes(e.target.tagName)) return;
      if (e.code === 'ArrowRight') show(st.idx + 1);
      if (e.code === 'ArrowLeft') show(st.idx - 1);
    });
    try {
      [st.frames, st.hsv] = await Promise.all([
        fetch('frames.json').then((r) => r.json()),
        fetch(HSV_URL).then((r) => r.json()),
      ]);
    } catch (err) {
      msg('Không đọc được danh sách ảnh / dải HSV - chạy server tại thư mục gốc repo');
      return;
    }
    buildStrip();
    msg('Đang tải mô hình (11.7 MB)…');
    try {
      st.session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] });
    } catch (err) {
      console.error(err);
      msg('Không tải được mô hình: cần web/fire-ai/model/e4_mask_ratio2-seed2.onnx (xem README)');
    }
    await show(0);
  }

  window.__detect = st;
  main();
})();
