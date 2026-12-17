/* Animations of the demo deck. Illustrative, deterministic drawings: not real data unless a caption says so.
 *
 * Every <canvas class="anim" data-draw="name" data-w data-h> is painted by DRAW[name](ctx, s, t, W, H, T):
 *   s  number of visible fragments in its slide (each → advances one step),
 *   t  seconds since s last changed (the current step animates; earlier steps are drawn finished),
 *   T  a free-running clock in seconds, for looping motion.
 * ?static draws every step finished, for screenshots and PDF export.
 * Poster mode (<html class="poster">, used by ../poster_a1): no Reveal; every canvas is drawn finished at
 * step data-step (default 0), sharper, whatever its section.
 */
(function () {
  const POSTER = document.documentElement.classList.contains("poster");
  const STATIC = POSTER || /[?&]static\b/.test(location.search);
  const C = {
    ink: "#1f2430", muted: "#5b6475", blue: "#1d4ed8", purple: "#6d5bd0", teal: "#0f766e", ours: "#c2410c",
    grid: "#d5d9e2", bsoft: "#e3eafc", osoft: "#fdebdc", tsoft: "#dcf1ee", psoft: "#ece9fb", grey: "#eceae3", red: "#b91c1c",
  };
  const SANS = "Segoe UI, system-ui, sans-serif";
  const MATH = "Cambria Math, Cambria, Georgia, serif";

  /* ------------------------------------------------------------------ helpers */
  const setup = (canvas, w, h) => {
    const r = Math.max(POSTER ? 3 : 2, window.devicePixelRatio || 1);
    canvas.width = w * r; canvas.height = h * r;
    canvas.style.width = w + "px"; canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.scale(r, r);
    return ctx;
  };
  const clamp = (v) => Math.max(0, Math.min(1, v));
  const seg = (t, a, b) => clamp((t - a) / (b - a));
  const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);
  /** Progress of a phase that runs from a to b seconds inside step k. */
  const phaser = (s, t) => (k, a = 0, b = 1) => (s > k ? 1 : s < k ? 0 : ease(seg(t, a, b)));

  const text = (ctx, s, x, y, size, color, o = {}) => {
    ctx.font = `${o.weight || 400} ${size}px ${o.family || SANS}`;
    ctx.fillStyle = color; ctx.textAlign = o.align || "left"; ctx.textBaseline = o.base || "alphabetic";
    ctx.globalAlpha = o.alpha === undefined ? 1 : clamp(o.alpha);
    ctx.fillText(s, x, y);
    ctx.globalAlpha = 1;
  };
  const measure = (ctx, s, size, weight, family) => {
    ctx.font = `${weight || 400} ${size}px ${family || SANS}`;
    return ctx.measureText(s).width;
  };
  const rrect = (ctx, x, y, w, h, r) => {
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  };
  const box = (ctx, x, y, w, h, o = {}) => {
    ctx.globalAlpha = o.alpha === undefined ? 1 : clamp(o.alpha);
    rrect(ctx, x, y, w, h, o.r === undefined ? 10 : o.r);
    ctx.fillStyle = o.fill || "#fff"; ctx.fill();
    ctx.lineWidth = o.lw || 2; ctx.strokeStyle = o.stroke || C.grid;
    ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };
  /** Text on a white pill, readable over lines and curves. */
  const tag = (ctx, s, x, y, size, color, o = {}) => {
    const w = measure(ctx, s, size, o.weight || 700, o.family);
    const align = o.align || "left";
    const left = align === "right" ? x - w : align === "center" ? x - w / 2 : x;
    ctx.globalAlpha = o.alpha === undefined ? 1 : clamp(o.alpha);
    rrect(ctx, left - 5, y - size, w + 10, size + 7, 5);
    ctx.fillStyle = o.fill || "rgba(255,255,255,0.94)"; ctx.fill();
    if (o.stroke) { ctx.lineWidth = 1.5; ctx.strokeStyle = o.stroke; ctx.stroke(); }
    ctx.globalAlpha = 1;
    text(ctx, s, x, y, size, color, Object.assign({ weight: 700 }, o));
    return w + 10;
  };
  const head = (ctx, x, y, ang, color, size = 9) => {
    ctx.beginPath(); ctx.moveTo(x, y);
    ctx.lineTo(x - size * Math.cos(ang - 0.42), y - size * Math.sin(ang - 0.42));
    ctx.lineTo(x - size * Math.cos(ang + 0.42), y - size * Math.sin(ang + 0.42));
    ctx.closePath(); ctx.fillStyle = color; ctx.fill();
  };
  /** Straight arrow drawn up to fraction p. */
  const arrow = (ctx, x1, y1, x2, y2, color, lw = 2.2, p = 1, o = {}) => {
    if (p <= 0) return;
    const ex = x1 + (x2 - x1) * p, ey = y1 + (y2 - y1) * p;
    ctx.globalAlpha = o.alpha === undefined ? 1 : clamp(o.alpha);
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(ex, ey); ctx.stroke(); ctx.setLineDash([]);
    if (p > 0.97) head(ctx, x2, y2, Math.atan2(y2 - y1, x2 - x1), color, 6 + lw * 1.6);
    ctx.globalAlpha = 1;
  };
  /** Quadratic arrow (control point cx, cy) drawn up to fraction p. */
  const curve = (ctx, x1, y1, cx, cy, x2, y2, color, lw = 2.2, p = 1, o = {}) => {
    if (p <= 0) return;
    const pt = (u) => [(1 - u) * (1 - u) * x1 + 2 * (1 - u) * u * cx + u * u * x2, (1 - u) * (1 - u) * y1 + 2 * (1 - u) * u * cy + u * u * y2];
    ctx.globalAlpha = o.alpha === undefined ? 1 : clamp(o.alpha);
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(o.dash || []);
    ctx.beginPath(); ctx.moveTo(x1, y1);
    const n = 40;
    for (let i = 1; i <= Math.ceil(n * p); i++) { const [x, y] = pt(Math.min(p, i / n)); ctx.lineTo(x, y); }
    ctx.stroke(); ctx.setLineDash([]);
    if (p > 0.97 && !o.noHead) { const [ax, ay] = pt(0.96); head(ctx, x2, y2, Math.atan2(y2 - ay, x2 - ax), color, 6 + lw * 1.6); }
    ctx.globalAlpha = 1;
  };
  const circle = (ctx, x, y, r, o = {}) => {
    ctx.globalAlpha = o.alpha === undefined ? 1 : clamp(o.alpha);
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
    if (o.fill) { ctx.fillStyle = o.fill; ctx.fill(); }
    if (o.stroke) { ctx.lineWidth = o.lw || 2; ctx.strokeStyle = o.stroke; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]); }
    ctx.globalAlpha = 1;
  };
  /** Plot the first fraction p of ys inside the rectangle (range lo..hi, or the data range). */
  const plot = (ctx, ys, x, y, w, h, color, p = 1, lw = 2, o = {}) => {
    if (p <= 0) return;
    const lo = o.lo !== undefined ? o.lo : Math.min(...ys), hi = o.hi !== undefined ? o.hi : Math.max(...ys);
    const pad = o.pad === undefined ? 6 : o.pad;
    const n = Math.max(2, Math.floor(ys.length * clamp(p)));
    ctx.globalAlpha = o.alpha === undefined ? 1 : clamp(o.alpha);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const px = x + pad + (i / (ys.length - 1)) * (w - 2 * pad);
      const py = y + h - pad - ((ys[i] - lo) / (hi - lo || 1)) * (h - 2 * pad);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = "round"; ctx.setLineDash(o.dash || []); ctx.stroke(); ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };
  const xAt = (i, n, x, w, pad = 6) => x + pad + (i / (n - 1)) * (w - 2 * pad);
  const yAt = (v, lo, hi, y, h, pad = 6) => y + h - pad - ((v - lo) / (hi - lo || 1)) * (h - 2 * pad);
  /** Deterministic generators, so every viewing shows the same picture. */
  const rng = (seed) => () => ((seed = (seed * 1664525 + 1013904223) % 4294967296) / 4294967296);
  const gauss = (R) => () => { const u = R() || 1e-9, v = R(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const series = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const sub = (k) => String(k).split("").map((d) => "₀₁₂₃₄₅₆₇₈₉"[+d]).join("");
  const blink = (T, f = 2.2) => (STATIC ? 1 : 0.6 + 0.4 * Math.abs(Math.sin(T * f)));

  /** Tree node: an operation (circle) or a leaf chip (coefficient or lagged observation). */
  const treeNode = (ctx, n, a, hl) => {
    if (a <= 0) return;
    if (n.kind === "op") {
      circle(ctx, n.x, n.y, 21, { fill: hl === "op" ? C.osoft : "#fff", stroke: hl === "op" ? C.ours : C.ink, lw: hl === "op" ? 3 : 2.2, alpha: a });
      text(ctx, n.label, n.x, n.y + 7, 21, C.ink, { weight: 700, align: "center", alpha: a });
    } else {
      const coef = n.kind === "coef";
      const col = coef ? C.blue : C.teal, soft = coef ? C.bsoft : C.tsoft;
      const w = measure(ctx, n.label, 16, 700) + 22, on = hl === n.kind;
      box(ctx, n.x - w / 2, n.y - 17, w, 34, { fill: soft, stroke: col, lw: on ? 3.2 : 1.8, r: 8, alpha: a });
      text(ctx, n.label, n.x, n.y + 6, 16, col, { weight: 700, align: "center", alpha: a });
    }
  };
  const treeEdges = (ctx, nodes, edges, shown) => {
    edges.forEach(([i, j]) => {
      const a = Math.min(shown(nodes[i]), shown(nodes[j]));
      if (a <= 0) return;
      ctx.globalAlpha = a; ctx.strokeStyle = "#cfcabd"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(nodes[i].x, nodes[i].y); ctx.lineTo(nodes[j].x, nodes[j].y); ctx.stroke();
      ctx.globalAlpha = 1;
    });
  };

  /** The three-stage pipeline strip shown on the pipeline slides. */
  const pipeStrip = (ctx, W, active, ctrl = 0) => {
    const blocks = [["sample equation", 0], ["stability control", 1], ["generate series", 2]];
    const w = 250, gap = 60, total = 3 * w + 2 * gap, x0 = (W - total) / 2, y = 4, h = 38;
    blocks.forEach(([s, i]) => {
      const x = x0 + i * (w + gap);
      const isCtrl = i === 1, on = active === i;
      const a = isCtrl ? Math.max(0.35, ctrl) : 1;
      box(ctx, x, y, w, h, {
        fill: on ? (isCtrl ? C.osoft : C.bsoft) : "#fff", stroke: on ? (isCtrl ? C.ours : C.blue) : C.grid,
        lw: on ? 2.6 : 1.6, r: 9, dash: isCtrl && ctrl < 1 ? [6, 5] : [], alpha: a,
      });
      text(ctx, s, x + w / 2, y + 25, 16, on ? (isCtrl ? C.ours : C.blue) : C.muted, { weight: on ? 700 : 600, align: "center", alpha: isCtrl && ctrl < 1 ? 0.6 : 1 });
      if (i < 2) arrow(ctx, x + w + 6, y + h / 2, x + w + gap - 6, y + h / 2, C.muted, 1.8);
    });
  };

  const DRAW = {};

  /* ================================================================ 1. two problems */
  const R0 = rng(3);
  const MINI = [
    series(60, (i) => Math.sin(i / 4.5)),
    series(60, (i) => i / 30 + 0.35 * Math.sin(i / 2.2)),
    series(60, (i) => Math.sin(i / 3) * Math.exp(-i / 50) + 0.2 * (R0() - 0.5)),
    series(60, (i) => (i % 15 < 7 ? 1 : 0) + 0.15 * (R0() - 0.5)),
    series(60, (i) => Math.sin(i / 7) + 0.4 * Math.sin(i / 1.6)),
    series(60, (i) => -i / 40 + 0.5 * Math.cos(i / 5)),
  ];
  const MCOL = [C.teal, C.ours, C.purple, C.blue, C.teal, C.purple];
  const R1 = rng(17);
  const HA = series(48, (i) => Math.sin(i / 3.6) + 0.18 * (R1() - 0.5));
  const HB = series(48, (i) => 0.8 * Math.cos(i / 5.2 + 0.6) + 0.2 * (R1() - 0.5));

  DRAW.problemas = (ctx, s, t, W, H, T, d) => {
    const volta = d && d.mode === "volta";
    if (volta) { s = 2; t = 99; }
    // one frame per research gap: the zoom (js/demo_zoom.js) enters and leaves through them
    box(ctx, 2, 2, 596, 452, { r: 16, stroke: volta ? "#d9dbe3" : C.grid, fill: "#fff", alpha: Math.max(0.5, phaser(s, t)(0, 0, 0.6)) });
    box(ctx, 612, 2, 586, 452, { r: 16, stroke: volta ? C.purple : C.grid, lw: volta ? 3 : 2, fill: "#fff", alpha: Math.max(0.5, phaser(s, t)(1, 0, 0.6)) });
    ctx.save(); ctx.translate(18, 12); ctx.scale(0.962, 0.962);
    drawProblemas(ctx, s, t, W, H, T);
    ctx.restore();
    if (volta) {
      ctx.globalAlpha = 0.6; rrect(ctx, 3, 3, 594, 450, 15); ctx.fillStyle = "#fff"; ctx.fill(); ctx.globalAlpha = 1;
      tag(ctx, "✓ seen: LMC-Synth and its limitations", 300, 440, 16, C.teal, { align: "center", stroke: C.teal });
      tag(ctx, "now: zoom here", 1186, 30, 15, C.purple, { align: "right", stroke: C.purple, alpha: blink(T, 1.8) });
    }
  };
  function drawProblemas(ctx, s, t, W, H, T) {
    const P = phaser(s, t);
    // ---- left: data to train
    const pl = P(0, 0, 0.8);
    text(ctx, "1 · Training data", 10, 28, 24, C.blue, { weight: 750, alpha: Math.max(0.25, pl) });
    text(ctx, "foundation models learn from many time series", 10, 56, 16, C.muted, { alpha: pl });
    MINI.forEach((ys, i) => {
      const a = P(0, 0.2 + i * 0.15, 0.7 + i * 0.15);
      const x = 10 + (i % 2) * 150, y = 90 + Math.floor(i / 2) * 92;
      box(ctx, x, y, 136, 74, { r: 8, alpha: a });
      plot(ctx, ys, x, y, 136, 74, MCOL[i], a, 2, { alpha: a });
    });
    const mx = 380, my = 140, mw = 190, mh = 170;
    const am = P(0, 1.2, 1.8);
    box(ctx, mx, my, mw, mh, { fill: C.bsoft, stroke: C.blue, lw: 2.6, r: 16, alpha: am });
    // a few "neurons"
    [[0, 3], [1, 4], [2, 3]].forEach(([c, n]) => {
      for (let k = 0; k < n; k++) circle(ctx, mx + 50 + c * 45, my + 40 + k * 24 + (4 - n) * 12, 7, { fill: "#fff", stroke: C.blue, lw: 1.6, alpha: am });
    });
    text(ctx, "time-series", mx + mw / 2, my + mh - 30, 16, C.blue, { weight: 700, align: "center", alpha: am });
    text(ctx, "foundation model", mx + mw / 2, my + mh - 12, 16, C.blue, { weight: 700, align: "center", alpha: am });
    if (am > 0.5) {
      arrow(ctx, 306, 225, mx - 8, 225, C.muted, 2, 1, { alpha: am });
      // series packets flowing into the model
      for (let k = 0; k < 3; k++) {
        const u = STATIC ? 0.35 + k * 0.2 : ((T * 0.45 + k / 3) % 1);
        const px = 300 + u * (mx - 340), py = 205 + 0 * k;
        box(ctx, px, py - 2, 34, 22, { r: 4, stroke: MCOL[k * 2], lw: 1.5, alpha: am * (1 - Math.abs(u - 0.5) * 1.2) });
        plot(ctx, MINI[k * 2].slice(0, 30), px, py - 2, 34, 22, MCOL[k * 2], 1, 1.4, { pad: 3, alpha: am * (1 - Math.abs(u - 0.5) * 1.2) });
      }
    }
    text(ctx, "where do enough, and varied, series for pretraining come from?", 10, 400, 17, C.ink, { weight: 600, alpha: P(0, 2.2, 2.8) });

    // ---- right: explain a forecast
    const X = 640, pr = P(1, 0, 0.8);
    text(ctx, "2 · Explaining forecasts", X, 28, 24, C.purple, { weight: 750, alpha: Math.max(0.25, pr) });
    text(ctx, "which observations mattered for this forecast?", X, 56, 16, C.muted, { alpha: pr });
    const hw = 280, rows = [{ ys: HA, y: 92, c: C.blue }, { ys: HB, y: 182, c: C.teal }];
    rows.forEach((r) => {
      box(ctx, X, r.y, hw, 74, { r: 8, alpha: pr });
      plot(ctx, r.ys, X, r.y, hw, 74, r.c, P(1, 0.2, 1.2), 2);
    });
    const ab = P(1, 1.0, 1.5);
    box(ctx, X + 330, 130, 110, 90, { fill: C.psoft, stroke: C.purple, lw: 2.4, r: 14, alpha: ab });
    text(ctx, "model", X + 385, 182, 18, C.purple, { weight: 700, align: "center", alpha: ab });
    arrow(ctx, X + hw + 8, 175, X + 322, 175, C.muted, 2, ab);
    arrow(ctx, X + 448, 175, X + 498, 175, C.muted, 2, P(1, 1.4, 1.8));
    const af = P(1, 1.7, 2.1);
    circle(ctx, X + 512, 175, 10, { fill: C.purple, alpha: af });
    text(ctx, "forecast", X + 512, 208, 15, C.purple, { weight: 700, align: "center", alpha: af });
    // highlight a few observations: "important?"
    const ah = P(1, 2.2, 3.0);
    if (ah > 0) {
      [[0, 39], [0, 44], [1, 30], [1, 45]].forEach(([r, i], k) => {
        const a = clamp(ah * 4 - k);
        const px = xAt(i, 48, X, hw);
        ctx.globalAlpha = 0.28 * a; ctx.fillStyle = C.ours; ctx.fillRect(px - 6, rows[r].y + 3, 12, 68); ctx.globalAlpha = 1;
      });
      tag(ctx, "important?", X + hw - 6, 88, 15, C.ours, { align: "right", alpha: ah });
    }
    // unknown mechanism
    const aq = P(1, 3.2, 3.9);
    box(ctx, X, 290, 540, 120, { fill: "#fffaf6", stroke: C.ours, dash: [7, 5], r: 12, alpha: aq });
    text(ctx, "?", X + 60, 372, 64, C.ours, { weight: 800, align: "center", alpha: aq * blink(T) });
    text(ctx, "the mechanism that generated these data", X + 120, 338, 19, C.ink, { weight: 700, alpha: aq });
    text(ctx, "is usually unknown", X + 120, 366, 19, C.ours, { weight: 700, alpha: aq });
  }

  /* ================================================================ 3. what the mixture lacks */
  const NF = 48;
  const L1 = series(NF, (i) => Math.sin((2 * Math.PI * i) / 22) + 0.3 * Math.sin((2 * Math.PI * i) / 7));
  const L2 = series(NF, (i) => 0.9 * Math.sin((2 * Math.PI * i) / 15 + 1.2) + 0.25 * Math.cos((2 * Math.PI * i) / 5));
  const RF = rng(7);
  const WTS = [[0.85, 0.15], [0.55, 0.45], [0.15, 0.85]];
  const CHF = WTS.map(([a, b]) => L1.map((v, i) => a * v + b * L2[i] + 0.08 * (RF() - 0.5)));
  const CHC = [C.blue, C.teal, C.purple];

  DRAW.falta = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    const lat = [{ ys: L1, y: 50, c: C.blue, n: "l₁" }, { ys: L2, y: 210, c: C.purple, n: "l₂" }];
    const latW = 250, latH = 110, chX = 430, chW = 560, chH = 98, chY = [30, 145, 260];
    const i0 = 40, lag = 2;
    text(ctx, "latents", 0, 34, 15, C.muted, { weight: 700 });
    text(ctx, "observed channels", chX, 22, 15, C.muted, { weight: 700 });
    lat.forEach((l) => {
      box(ctx, 0, l.y, latW, latH, { stroke: l.c, r: 8 });
      plot(ctx, l.ys, 0, l.y, latW, latH, l.c, P(0, 0, 1.2), 2);
      tag(ctx, l.n, 10, l.y + 20, 15, l.c);
    });
    const grow = P(0, 1.0, 2.2);
    WTS.forEach((w, j) => w.forEach((v, a) => {
      const x0 = latW, y0 = lat[a].y + latH / 2, x1 = chX, y1 = chY[j] + chH / 2;
      const xm = x0 + (x1 - x0) * grow, ym = y0 + (y1 - y0) * grow;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo(x0 + 70 * grow, y0, xm - 70 * grow, ym, xm, ym);
      ctx.strokeStyle = lat[a].c; ctx.globalAlpha = (0.2 + 0.55 * v) * (s >= 1 ? 0.45 : 1); ctx.lineWidth = 1 + 8 * v; ctx.stroke(); ctx.globalAlpha = 1;
    }));
    tag(ctx, "xⱼ(t) = Σ wⱼᵣ · lᵣ(t)   mixing at the same instant", 6, 356, 15, C.ink, { align: "left", alpha: P(0, 1.8, 2.4), weight: 600, family: SANS });
    const lo = -1.6, hi = 1.6;
    CHF.forEach((ys, j) => {
      box(ctx, chX, chY[j], chW, chH, { r: 8 });
      plot(ctx, ys.slice(0, i0), chX, chY[j], chW * (i0 - 1) / (NF - 1) + 6 * (1 - (i0 - 1) / (NF - 1)) * 2, chH, CHC[j], P(0, 2.0, 3.2), 2.2, { lo, hi });
      tag(ctx, `x${sub(j + 1)}(t)`, chX + 10, chY[j] + 22, 15, CHC[j]);
    });
    // step 1: a lagged read the mixture never writes
    const a1 = P(1, 0, 0.6), a2 = P(1, 0.6, 1.6), a3 = P(1, 1.6, 2.2);
    if (a1 > 0) {
      const xs = xAt(i0 - 1 - lag, NF, chX, chW), xt = xAt(i0 - 1, NF, chX, chW);
      [[xs, "t−2"], [xt, "t"]].forEach(([x, l]) => {
        ctx.globalAlpha = a1; ctx.setLineDash([4, 5]); ctx.strokeStyle = C.muted; ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(x, chY[0]); ctx.lineTo(x, chY[2] + chH); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
        tag(ctx, l, x, chY[2] + chH + 24, 15, C.muted, { align: "center", alpha: a1 });
      });
      const ys = yAt(CHF[0][i0 - 1 - lag], lo, hi, chY[0], chH), yt = chY[2] + chH / 2;
      circle(ctx, xs, ys, 7, { fill: C.blue, alpha: a1 });
      circle(ctx, xt + 2, yt, 9, { fill: "#fff", stroke: C.ours, lw: 3, alpha: a1 });
      tag(ctx, "next value of x₃", xt + 18, yt + 6, 15, C.ours, { alpha: a1 });
      curve(ctx, xs + 6, ys + 4, xt + 120, (ys + yt) / 2 - 10, xt + 8, yt - 8, C.ours, 3, a2, { dash: [8, 5] });
      tag(ctx, "x₃(t) = … + 0.6 · x₁(t−2) + …", xt + 30, (ys + yt) / 2 - 4, 18, C.ours, { alpha: a2, family: MATH, stroke: C.ours });
      tag(ctx, "the mixture does not write this rule", xt + 30, (ys + yt) / 2 + 30, 15, C.red, { alpha: a3 * blink(T, 1.6) });
    }
  };

  /* ================================================================ 4. explainability */
  const R4 = rng(29);
  const XA = series(40, (i) => Math.sin(i / 3.2) + 0.15 * (R4() - 0.5));
  const XB = series(40, (i) => 0.8 * Math.cos(i / 4.6 + 0.4) + 0.2 * (R4() - 0.5));
  const XY = series(40, (i) => 0.6 * (XA[i - 2] || 0) - 0.4 * (XB[i - 4] || 0) + 0.12 * (R4() - 0.5));
  const COLS = 12;
  const R5 = rng(41), R6 = rng(43);
  const SAL_G = [0, 1, 2].map((r) => series(COLS, (k) => clamp(0.08 + 0.9 * Math.pow(R5(), 2.4) + (k > 9 ? 0.3 : 0) + (r === 2 && k === 11 ? 0.4 : 0))));
  const SAL_GI = [0, 1, 2].map((r) => series(COLS, (k) => clamp(0.08 + 0.9 * Math.pow(R6(), 2.0) + (r === 0 && k > 6 && k < 9 ? 0.5 : 0))));

  const heat = (ctx, x, y, cell, sal, color, a, title, labels) => {
    text(ctx, title, x, y - 10, 17, color, { weight: 700, alpha: a });
    sal.forEach((row, r) => {
      text(ctx, labels[r], x - 10, y + r * cell + cell / 2 + 5, 14, C.muted, { weight: 700, align: "right", alpha: a });
      row.forEach((v, k) => {
        const shown = clamp(a * (COLS + 4) - (COLS - 1 - k));
        ctx.globalAlpha = shown;
        ctx.fillStyle = "#fff"; ctx.fillRect(x + k * cell, y + r * cell, cell - 2, cell - 2);
        ctx.globalAlpha = shown * (0.1 + 0.85 * v); ctx.fillStyle = color;
        ctx.fillRect(x + k * cell, y + r * cell, cell - 2, cell - 2);
        ctx.globalAlpha = 1;
      });
    });
  };

  DRAW.xai = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    const rows = [{ ys: XA, n: "A", c: C.blue }, { ys: XB, n: "B", c: C.teal }, { ys: XY, n: "Y", c: C.purple }];
    const hx = 30, hw = 430, rh = 76, top = 30;
    text(ctx, "history", hx, 18, 15, C.muted, { weight: 700 });
    rows.forEach((r, i) => {
      const y = top + i * (rh + 14);
      box(ctx, hx, y, hw, rh, { r: 8 });
      plot(ctx, r.ys, hx, y, hw, rh, r.c, P(0, 0, 1.2), 2);
      text(ctx, r.n, hx - 12, y + rh / 2 + 6, 17, r.c, { weight: 700, align: "center" });
    });
    // last 12 observations, the ones the maps score
    const xk0 = xAt(40 - COLS, 40, hx, hw) - 6;
    ctx.globalAlpha = 0.5 * P(1, 0, 0.5); ctx.strokeStyle = C.ours; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
    ctx.strokeRect(xk0, top - 6, hx + hw - xk0 + 2, 3 * rh + 2 * 14 + 12); ctx.setLineDash([]); ctx.globalAlpha = 1;
    const am = P(0, 1.0, 1.6);
    box(ctx, 520, 110, 150, 110, { fill: C.psoft, stroke: C.purple, lw: 2.4, r: 14, alpha: am });
    text(ctx, "model", 595, 160, 19, C.purple, { weight: 700, align: "center", alpha: am });
    text(ctx, "(Chronos-2)", 595, 184, 14, C.muted, { align: "center", alpha: am });
    arrow(ctx, hx + hw + 10, 165, 512, 165, C.muted, 2, am);
    arrow(ctx, 678, 165, 722, 165, C.muted, 2, P(0, 1.5, 1.9));
    const af = P(0, 1.8, 2.2);
    circle(ctx, 736, 165, 10, { fill: C.purple, alpha: af });
    text(ctx, "forecast", 736, 198, 15, C.purple, { weight: 700, align: "center", alpha: af });
    text(ctx, "of Y(t+1)", 736, 216, 15, C.purple, { weight: 700, align: "center", alpha: af });
    // two attribution methods, two different answers
    const mx = 860, cell = 26;
    heat(ctx, mx, 40, cell, SAL_G, C.ours, P(1, 0, 1.4), "Gradient", ["A", "B", "Y"]);
    heat(ctx, mx, 180, cell, SAL_GI, C.blue, P(1, 1.0, 2.4), "Gradient × input", ["A", "B", "Y"]);
    text(ctx, "last 12 observations of each channel", mx, 290, 13, C.muted, { alpha: P(1, 1.0, 2.4) });
    // no reference
    const aq = P(2, 0, 0.8);
    if (aq > 0) {
      text(ctx, "True relationships", mx, 330, 17, C.ink, { weight: 700, alpha: aq });
      for (let r = 0; r < 3; r++) for (let k = 0; k < COLS; k++) {
        ctx.globalAlpha = aq; ctx.fillStyle = C.grey; ctx.fillRect(mx + k * cell, 340 + r * cell, cell - 2, cell - 2); ctx.globalAlpha = 1;
      }
      text(ctx, "?", mx + (COLS * cell) / 2, 400, 54, C.ours, { weight: 800, align: "center", alpha: aq * blink(T) });
      box(ctx, 30, 340, 760, 90, { fill: "#fffaf6", stroke: C.ours, dash: [7, 5], r: 12, alpha: P(2, 0.5, 1.2) });
      text(ctx, "Which method is right?", 54, 376, 21, C.ours, { weight: 750, alpha: P(2, 0.5, 1.2) });
      text(ctx, "In real data, the relationships that generated Y are unknown: there is no reference.", 54, 408, 18, C.ink, { alpha: P(2, 0.5, 1.2) });
    }
  };

  /* ================================================================ 5. the idea: equation first */
  const RI = rng(9), GI = gauss(rng(13));
  const I1 = series(90, (i) => Math.sin(i / 5) + 0.5 * Math.sin(i / 13) + 0.1 * (RI() - 0.5));
  const I2 = (() => { const x = [0.2, -0.1]; for (let i = 2; i < 90; i++) x.push(0.6 * x[i - 1] + 0.3 * I1[i - 2] * 2 + 0.12 * GI()); return x; })();

  DRAW.ideia = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    const a0 = P(0, 0, 0.8);
    box(ctx, 0, 30, 400, 300, { fill: "#fffaf6", stroke: C.ours, lw: 2.4, r: 14, alpha: a0 });
    text(ctx, "① write the equation", 20, 64, 18, C.ours, { weight: 750, alpha: a0 });
    text(ctx, "x₂(t) = 0.6·x₂(t−1) + 0.3·x₁(t−2) + ε", 20, 116, 23, C.ink, { family: MATH, alpha: P(0, 0.5, 1.2) });
    const chips = [["variables", "x₁, x₂", C.purple], ["lags", "1, 2", C.teal], ["operations", "+, ·", C.blue]];
    chips.forEach(([k, v, c], i) => {
      const a = P(0, 1.2 + i * 0.3, 1.6 + i * 0.3), y = 160 + i * 52;
      text(ctx, k, 20, y + 24, 16, C.muted, { weight: 600, alpha: a });
      const w = measure(ctx, v, 18, 700) + 24;
      box(ctx, 130, y, w, 36, { fill: "#fff", stroke: c, r: 8, alpha: a });
      text(ctx, v, 142, y + 25, 18, c, { weight: 700, alpha: a });
    });
    // generate the series
    const a1 = P(1, 0, 0.5);
    arrow(ctx, 410, 180, 500, 180, C.ink, 2.4, a1);
    text(ctx, "② generate", 455, 168, 15, C.ink, { weight: 700, align: "center", alpha: a1 });
    [[I1, 70, C.purple, "x₁"], [I2, 190, C.teal, "x₂"]].forEach(([ys, y, c, n]) => {
      box(ctx, 510, y, 310, 100, { r: 8, alpha: a1 });
      plot(ctx, ys, 510, y, 310, 100, c, P(1, 0.4, 2.2), 2);
      tag(ctx, n, 520, y + 22, 15, c, { alpha: a1 });
    });
    // two outputs
    const a2 = P(2, 0, 0.6), a3 = P(2, 0.6, 1.2);
    box(ctx, 900, 50, 300, 110, { fill: C.bsoft, stroke: C.blue, lw: 2.4, r: 14, alpha: a2 });
    text(ctx, "data to train", 1050, 96, 20, C.blue, { weight: 750, align: "center", alpha: a2 });
    text(ctx, "the forecasting model", 1050, 124, 17, C.blue, { align: "center", alpha: a2 });
    arrow(ctx, 828, 150, 890, 110, C.blue, 2.4, a2);
    box(ctx, 900, 210, 300, 120, { fill: C.psoft, stroke: C.purple, lw: 2.4, r: 14, alpha: a3 });
    text(ctx, "record of the relationships", 1050, 244, 20, C.purple, { weight: 750, align: "center", alpha: a3 });
    if (a3 > 0) {
      circle(ctx, 990, 292, 17, { fill: "#fff", stroke: C.purple, alpha: a3 });
      text(ctx, "x₁", 990, 299, 16, C.purple, { weight: 700, align: "center", alpha: a3 });
      circle(ctx, 1110, 292, 17, { fill: "#fff", stroke: C.teal, alpha: a3 });
      text(ctx, "x₂", 1110, 299, 16, C.teal, { weight: 700, align: "center", alpha: a3 });
      arrow(ctx, 1009, 292, 1090, 292, C.ours, 2.2, a3);
      tag(ctx, "lag 2", 1050, 286, 13, C.ours, { align: "center", alpha: a3 });
      curve(ctx, 1124, 280, 1170, 262, 1127, 304, C.teal, 2, a3);
      text(ctx, "lag 1", 1160, 322, 13, C.teal, { weight: 700, alpha: a3 });
    }
    curve(ctx, 200, 334, 560, 400, 896, 300, C.purple, 2.2, a3, { dash: [7, 5] });
  };

  /* ================================================================ 7. sampling the equation: the tree */
  const TN = [
    { kind: "op", label: "+", x: 860, y: 90, d: 0 },
    { kind: "op", label: "×", x: 720, y: 180, d: 1 },
    { kind: "op", label: "×", x: 1000, y: 180, d: 1 },
    { kind: "coef", label: "0.5", x: 660, y: 280, d: 2 },
    { kind: "lag", label: "x(t−1)", x: 780, y: 280, d: 2 },
    { kind: "coef", label: "0.3", x: 930, y: 280, d: 2 },
    { kind: "op", label: "×", x: 1070, y: 280, d: 2 },
    { kind: "lag", label: "x(t−2)", x: 1010, y: 380, d: 3 },
    { kind: "lag", label: "x(t−4)", x: 1130, y: 380, d: 3 },
  ];
  const TE = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6], [6, 7], [6, 8]];

  DRAW.arvore = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    text(ctx, "a simple equation", 20, 112, 16, C.muted, { weight: 600 });
    const eqA = P(0, 0, 0.6), eqBody = "x(t) = 0.5·x(t−1) + 0.3·x(t−2)·x(t−4) + ";
    text(ctx, eqBody, 20, 150, 25, C.ink, { family: MATH, alpha: eqA });
    // step 3: the error term ε is singled out
    const a3 = P(3, 0, 0.6), ex = 20 + measure(ctx, eqBody, 25, 400, MATH);
    if (a3 > 0) circle(ctx, ex + 8, 142, 16, { fill: C.osoft, stroke: C.ours, lw: 2.6, alpha: a3 });
    text(ctx, "ε", ex, 150, 25, a3 > 0.5 ? C.ours : C.ink, { family: MATH, weight: a3 > 0.5 ? 700 : 400, alpha: eqA });
    text(ctx, "and the tree that represents it  →", 20, 196, 16, C.muted, { weight: 600, alpha: P(0, 0.6, 1.0) });
    const shown = (n) => P(0, 0.6 + n.d * 0.45, 1.0 + n.d * 0.45);
    treeEdges(ctx, TN, TE, shown);
    const hl = s >= 2 ? "op" : s === 1 ? "leaf" : null;
    TN.forEach((n) => treeNode(ctx, n, shown(n), hl === "leaf" ? n.kind : hl));
    // legend
    const a1 = P(1, 0, 0.6), a2 = P(2, 0, 0.6);
    const leg = (y, draw, title, desc, a) => {
      if (a <= 0) return;
      draw(y, a);
      text(ctx, title, 92, y + 8, 19, C.ink, { weight: 700, alpha: a });
      text(ctx, desc, 92, y + 32, 15, C.muted, { alpha: a });
    };
    leg(250, (y, a) => { box(ctx, 20, y - 12, 56, 30, { fill: C.bsoft, stroke: C.blue, r: 7, alpha: a }); text(ctx, "0.5", 48, y + 9, 15, C.blue, { weight: 700, align: "center", alpha: a }); },
      "leaves: coefficients", "sampled numbers", a1);
    leg(318, (y, a) => { box(ctx, 14, y - 12, 68, 30, { fill: C.tsoft, stroke: C.teal, r: 7, alpha: a }); text(ctx, "x(t−1)", 48, y + 9, 14, C.teal, { weight: 700, align: "center", alpha: a }); },
      "leaves: lagged observations", "which variable, with which lag", a1);
    leg(390, (y, a) => { circle(ctx, 48, y, 18, { fill: C.osoft, stroke: C.ours, lw: 2.6, alpha: a }); text(ctx, "×", 48, y + 7, 19, C.ink, { weight: 700, align: "center", alpha: a }); },
      "other nodes: operations", "sum, product, …", a2);
    // step 3: why the error ε is needed: without it, different equations produce identical data
    if (a3 > 0) {
      const y0 = 430;
      box(ctx, 14, y0, 1176, 68, { fill: C.osoft, stroke: C.ours, lw: 2.2, r: 12, alpha: a3 });
      text(ctx, "Why the error ε is needed", 32, y0 + 22, 17, C.ours, { weight: 750, alpha: a3 });
      text(ctx, "Without ε, different equations give exactly the same data: x(t) = x(t−1) + 1 and x(t) = x(t−2) + 2.", 32, y0 + 42, 14, C.ink, { alpha: a3 });
      text(ctx, "With ε, each equation leaves its own trace, so the data identify the equation.", 32, y0 + 60, 14, C.ink, { alpha: a3 });
      const [A0, B0, A1, B1] = ARV_EPS;
      [["without ε: identical", A0, B0, 700], ["with ε: different", A1, B1, 950]].forEach(([lab, ya, yb, x]) => {
        const lo = Math.min(...ya, ...yb), hi = Math.max(...ya, ...yb);
        text(ctx, lab, x + 110, y0 + 16, 13, C.ours, { weight: 700, align: "center", alpha: a3 });
        plot(ctx, ya, x, y0 + 19, 220, 47, C.blue, a3, 2.2, { lo, hi, alpha: a3 });
        plot(ctx, yb, x, y0 + 19, 220, 47, C.ours, a3, 1.8, { lo, hi, alpha: a3, dash: [5, 4] });
      });
    }
  };
  // x(t) = x(t−1) + 1 and x(t) = x(t−2) + 2 from the same start (0, 1), without and with ε
  const ARV_EPS = (() => {
    const G = gauss(rng(11)), n = 26, a0 = [0, 1], b0 = [0, 1], a1 = [0, 1], b1 = [0, 1];
    for (let i = 2; i < n; i++) {
      a0.push(a0[i - 1] + 1); b0.push(b0[i - 2] + 2);
      a1.push(a1[i - 1] + 1 + 2.6 * G()); b1.push(b1[i - 2] + 2 + 2.6 * G());
    }
    return [a0, b0, a1, b1];
  })();

  /* ================================================================ 8. sampling and executing is not enough */
  const EXP = (() => {
    const G = gauss(rng(21)), x = [0.4, -0.6, 0.8, -0.3], y = x.slice();
    let boom = -1;
    for (let i = 4; i < 110; i++) {
      const n = 0.3 * G();
      y.push(0.44 * (0.8 * y[i - 1] + 0.5 * Math.tanh(y[i - 2]) * Math.tanh(y[i - 4])) + n);
      if (boom < 0) {
        const v = 0.8 * x[i - 1] + 0.5 * x[i - 2] * x[i - 4] + n;
        x.push(v);
        if (!isFinite(v) || Math.abs(v) > 1e6) boom = i;
      }
    }
    return { x, y, boom };
  })();

  /** Plot with a y axis that rescales as the values grow (the explosion squashes the past). */
  const growPlot = (ctx, ys, n, x, y, w, h, nTot, color) => {
    let m = 1.2;
    for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(ys[i]) * 1.1);
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, y + h / 2); ctx.lineTo(x + w, y + h / 2); ctx.stroke();
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const px = x + (i / (nTot - 1)) * w, py = y + h / 2 - (ys[i] / m) * (h / 2 - 8);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.strokeStyle = color; ctx.lineWidth = 2.2; ctx.lineJoin = "round"; ctx.stroke();
    return m;
  };
  const sci = (m) => (m < 100 ? m.toFixed(1) : "10" + String(Math.round(Math.log10(m))).split("").map((d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+d]).join(""));

  DRAW.explosao = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    // feedback loop
    const bx = 20, bw = 340;
    box(ctx, bx, 80, bw, 54, { fill: "#fff", stroke: C.teal, r: 10 });
    text(ctx, "history: x(t−1), x(t−2), …", bx + bw / 2, 114, 17, C.teal, { weight: 700, align: "center" });
    box(ctx, bx, 180, bw, 54, { fill: C.osoft, stroke: C.ours, r: 10 });
    text(ctx, "sampled equation", bx + bw / 2, 214, 17, C.ours, { weight: 700, align: "center" });
    box(ctx, bx + 90, 280, 160, 54, { fill: C.bsoft, stroke: C.blue, r: 10 });
    text(ctx, "new value x(t)", bx + bw / 2, 314, 17, C.blue, { weight: 700, align: "center" });
    arrow(ctx, bx + bw / 2, 138, bx + bw / 2, 176, C.muted, 2);
    arrow(ctx, bx + bw / 2, 238, bx + bw / 2, 276, C.muted, 2);
    curve(ctx, bx + 254, 307, bx + bw + 70, 200, bx + bw + 4, 107, C.ours, 2.6, 1);
    tag(ctx, "fed back", bx + bw + 38, 200, 14, C.ours, { align: "center" });
    tag(ctx, "as input", bx + bw + 38, 222, 14, C.ours, { align: "center" });
    if (!STATIC) {
      const u = (T * 0.5) % 1, q = 1 - u;
      const px = q * q * (bx + 254) + 2 * q * u * (bx + bw + 70) + u * u * (bx + bw + 4);
      const py = q * q * 307 + 2 * q * u * 200 + u * u * 107;
      circle(ctx, px, py, 6, { fill: C.ours });
    }
    // the series
    const gx = 470, gy = 70, gw = 700, gh = 300, nTot = EXP.boom + 4;
    box(ctx, gx - 10, gy - 10, gw + 20, gh + 20, { r: 10 });
    text(ctx, "example:  x(t) = 0.8·x(t−1) + 0.5·x(t−2)·x(t−4) + ε", gx + 4, gy + 16, 18, C.ink, { family: MATH });
    const n = Math.max(2, Math.round((EXP.boom + 1) * P(0, 0.3, 5.5)));
    const m = growPlot(ctx, EXP.x, Math.min(n, EXP.x.length), gx, gy + 24, gw, gh - 30, nTot, C.ink);
    tag(ctx, "axis scale: ±" + sci(m), gx + gw - 6, gy + 16, 14, m > 50 ? C.red : C.muted, { align: "right" });
    if (n >= EXP.boom) {
      tag(ctx, `exploded at step ${EXP.boom}: |x| > 10⁶`, gx + gw - 6, gy + gh - 14, 17, C.red, { align: "right", stroke: C.red });
    }
    if (n >= EXP.boom) {
      const ix = gx + 10, iy = gy + 40, iw = 330, ih = 110, k = EXP.boom - 6;
      box(ctx, ix, iy, iw, ih, { r: 8, fill: "#fff", stroke: C.grid });
      text(ctx, `zoom on the first ${k} steps: looks normal`, ix + 10, iy + 20, 13, C.muted, { weight: 700 });
      plot(ctx, EXP.x.slice(0, k), ix, iy + 24, iw, ih - 28, C.ink, 1, 1.6);
    }
    if (s >= 1) tag(ctx, "series unusable for training", gx + 14, gy + gh - 14, 16, C.red, { alpha: P(1, 0, 0.6) });
  };

  /* ================================================================ 9. stability control */
  DRAW.estabilidade = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    // before / after, same equation and same noise
    const pa = P(0, 0.2, 2.5);
    const nTot = EXP.boom + 4;
    box(ctx, 2, 4, 578, 150, { r: 10, stroke: "#f1c9c9" });
    text(ctx, "without control", 16, 28, 16, C.red, { weight: 700 });
    ctx.save(); rrect(ctx, 2, 4, 578, 150, 10); ctx.clip();
    growPlot(ctx, EXP.x, Math.max(2, Math.round(EXP.boom * pa)), 12, 34, 556, 116, nTot, "#d08c8c");
    ctx.restore();
    box(ctx, 620, 4, 578, 150, { r: 10, stroke: C.teal });
    text(ctx, "same relationship and same noise, with control", 634, 28, 16, C.teal, { weight: 700 });
    plot(ctx, EXP.y.slice(0, nTot), 630, 38, 560, 112, C.teal, pa, 2.2, { lo: -2, hi: 2 });
  };

  /* ================================================================ 10. multivariate generation */
  const FAM = ["ks", "eq", "eq", "ks", "eq", "ks"];
  const RM = rng(77), GM = gauss(rng(78));
  // three visibly different KernelSynth-style patterns: periodic, trend + seasonality, smooth slow wander
  const MV_KS = {
    0: (k) => Math.sin(2 * Math.PI * k / 12) + 0.05 * (RM() - 0.5),
    3: (k) => 0.045 * k + 0.35 * Math.sin(2 * Math.PI * k / 7) + 0.05 * (RM() - 0.5),
    5: (k) => 0.9 * Math.exp(-((k - 18) ** 2) / 90) - 0.8 * Math.exp(-((k - 42) ** 2) / 60) + 0.3 * Math.sin(k / 9),
  };
  const MV = FAM.map((f, i) => f === "ks"
    ? series(60, MV_KS[i])
    : (() => { const x = [0.3, -0.2, 0.1]; for (let k = 3; k < 60; k++) x.push(0.55 * x[k - 1] - 0.3 * x[k - 3] + 0.3 * GM()); return x; })());
  // dependencies of the equation channels: own past always; some read others (sources may be KernelSynth channels)
  const DEPS = { 1: [0], 2: [], 4: [1, 3] };

  DRAW.multivariado = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    text(ctx, "6 channels per system: each is KernelSynth (prob. 0.5) or follows an equation", 0, 18, 16, C.muted, { weight: 600 });
    FAM.forEach((f, i) => {
      const y = 36 + i * 70, a = P(0, i * 0.15, i * 0.15 + 0.4);
      const settle = P(0, 0.6 + i * 0.2, 0.9 + i * 0.2);
      const show = settle >= 1 ? f : (Math.floor((STATIC ? 0 : T) * 8 + i) % 2 ? "ks" : "eq");
      text(ctx, `x${sub(i + 1)}`, 18, y + 36, 19, C.ink, { weight: 700, align: "center", alpha: a });
      const ks = show === "ks";
      box(ctx, 42, y + 12, 130, 34, { fill: ks ? C.grey : C.osoft, stroke: ks ? C.muted : C.ours, r: 8, alpha: a });
      text(ctx, ks ? "KernelSynth" : "equation", 107, y + 35, 16, ks ? C.muted : C.ours, { weight: 700, align: "center", alpha: a });
      // every channel keeps a window of the same length; equation channels also generated a start that is discarded
      const bx = 252, bw = 264, ys = MV[i], cut = Math.round(ys.length * 0.22), lo = Math.min(...ys), hi = Math.max(...ys);
      box(ctx, bx, y + 4, bw, 54, { r: 8, alpha: a });
      if (ks) plot(ctx, ys, bx, y + 4, bw, 54, C.muted, settle, 1.8);
      else {
        plot(ctx, ys.slice(cut - 1), bx, y + 4, bw, 54, C.ours, settle, 1.8, { lo, hi });
        if (settle > 0) {
          const dx = 186, dw = bx - dx - 4, dy = y + 4, dh = 54;
          ctx.save(); ctx.globalAlpha = settle;
          rrect(ctx, dx, dy, dw, dh, 7); ctx.clip();
          ctx.fillStyle = "#f4f2ec"; ctx.fillRect(dx, dy, dw, dh);
          ctx.strokeStyle = "#d3cfc3"; ctx.lineWidth = 1.1;
          for (let k = -dh; k < dw; k += 9) { ctx.beginPath(); ctx.moveTo(dx + k, dy + dh); ctx.lineTo(dx + k + dh, dy); ctx.stroke(); }
          ctx.restore();
          plot(ctx, ys.slice(0, cut), dx, dy, dw, dh, C.ours, settle, 1.4, { lo, hi, alpha: 0.35 * settle, pad: 4 });
          text(ctx, "✂", bx - 2, y + 2, 15, C.muted, { align: "center", alpha: settle });
        }
      }
    });
    // dependency graph
    const gx = 600, nodes = [[680, 90], [860, 60], [1040, 90], [680, 230], [860, 260], [1040, 230]].map(([x, y]) => [x + 0, y]);
    const a1 = P(1, 0, 0.6);
    if (a1 > 0) {
      text(ctx, "what each equation channel reads from", gx, 18, 16, C.muted, { weight: 600, alpha: a1 });
      Object.entries(DEPS).forEach(([to, from], k) => from.forEach((fr, j) => {
        const [x1, y1] = nodes[fr], [x2, y2] = nodes[+to];
        const ang = Math.atan2(y2 - y1, x2 - x1), d = 26;
        arrow(ctx, x1 + d * Math.cos(ang), y1 + d * Math.sin(ang), x2 - d * Math.cos(ang), y2 - d * Math.sin(ang), C.ours, 2.4, P(1, 0.4 + k * 0.3 + j * 0.15, 0.9 + k * 0.3 + j * 0.15));
      }));
      nodes.forEach(([x, y], i) => {
        const ks = FAM[i] === "ks";
        if (!ks) curve(ctx, x + 14, y - 18, x + 52, y - 46, x + 22, y + 6, C.ours, 1.8, a1, { alpha: 0.8 });
        circle(ctx, x, y, 22, { fill: ks ? C.grey : C.osoft, stroke: ks ? C.muted : C.ours, lw: 2.4, alpha: a1 });
        text(ctx, `x${sub(i + 1)}`, x, y + 7, 18, ks ? C.muted : C.ours, { weight: 700, align: "center", alpha: a1 });
      });
      const al = P(1, 1.2, 1.8);
      tag(ctx, "x₃: only its own past (Jacobian or Heaps)", 1040, 140, 13, C.ink, { align: "center", alpha: al, weight: 600 });
      tag(ctx, "x₅: reads x₂ and x₄ (Shao–Wu)", 860, 310, 13, C.ink, { align: "center", alpha: al, weight: 600 });
      tag(ctx, "sources can be KernelSynth channels", 680, 290, 13, C.muted, { align: "center", alpha: al, weight: 600 });
    }
    // topologies
    const a2 = P(2, 0, 0.6);
    if (a2 > 0) {
      const tops = [["no external dependencies", []], ["chain", [[0, 1], [1, 2], [2, 3]]], ["general relationships", [[0, 2], [3, 1], [1, 3], [2, 0], [1, 2]]]];
      tops.forEach(([name, ed], k) => {
        const x = 600 + k * 200, y = 340, a = P(2, k * 0.35, k * 0.35 + 0.5);
        box(ctx, x, y, 188, 120, { r: 10, alpha: a, fill: k === 2 ? "#fffaf6" : "#fff", stroke: k === 2 ? C.ours : C.grid });
        text(ctx, name, x + 94, y + 24, 14, C.ink, { weight: 700, align: "center", alpha: a });
        const pts = [0, 1, 2, 3].map((i) => [x + 30 + i * 43, y + 80]);
        ed.forEach(([i, j]) => {
          const [x1, y1] = pts[i], [x2, y2] = pts[j];
          const up = i < j ? -1 : 1;
          curve(ctx, x1 + 6 * Math.sign(x2 - x1), y1 + up * 10, (x1 + x2) / 2, y1 + up * (18 + 10 * Math.abs(j - i)), x2 - 6 * Math.sign(x2 - x1), y2 + up * 10, C.ours, 1.6, a, { dash: [4, 3] });
        });
        pts.forEach(([px, py]) => circle(ctx, px, py, 10, { fill: "#fff", stroke: C.ink, lw: 1.8, alpha: a }));
      });
    }
  };

  /* ================================================================ 11. a small system */
  DRAW.sistema = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    const N1 = [90, 100], N2 = [340, 100], N3 = [215, 290];
    const hl = P(1, 0, 0.6) * (s === 1 ? blink(T, 2) : 1);
    // edges
    arrow(ctx, N1[0] + 30, N1[1], N2[0] - 30, N2[1], s >= 1 ? C.ours : C.ink, s >= 1 ? 3.6 : 2.2);
    tag(ctx, "lag 3", (N1[0] + N2[0]) / 2, N1[1] - 10, 15, s >= 1 ? C.ours : C.ink, { align: "center" });
    arrow(ctx, N2[0] - 16, N2[1] + 26, N3[0] + 18, N3[1] - 26, C.ink, 2.2);
    tag(ctx, "lag 1", 300, 210, 15, C.ink, { align: "center" });
    curve(ctx, N2[0] + 18, N2[1] - 20, N2[0] + 80, N2[1] - 50, N2[0] + 26, N2[1] + 10, C.teal, 2, 1);
    text(ctx, "lag 1", N2[0] + 70, N2[1] + 26, 14, C.teal, { weight: 700 });
    curve(ctx, N3[0] - 18, N3[1] + 20, N3[0] - 80, N3[1] + 50, N3[0] - 26, N3[1] - 10, C.purple, 2, 1);
    text(ctx, "lag 2", N3[0] - 110, N3[1] + 50, 14, C.purple, { weight: 700 });
    box(ctx, N1[0] - 30, N1[1] - 26, 60, 52, { fill: C.grey, stroke: C.muted, r: 10 });
    text(ctx, "x₁", N1[0], N1[1] + 7, 20, C.muted, { weight: 700, align: "center" });
    text(ctx, "KernelSynth", N1[0], N1[1] + 48, 13, C.muted, { weight: 600, align: "center" });
    circle(ctx, N2[0], N2[1], 28, { fill: C.tsoft, stroke: C.teal, lw: 2.6 });
    text(ctx, "x₂", N2[0], N2[1] + 7, 20, C.teal, { weight: 700, align: "center" });
    circle(ctx, N3[0], N3[1], 28, { fill: C.psoft, stroke: C.purple, lw: 2.6 });
    text(ctx, "x₃", N3[0], N3[1] + 7, 20, C.purple, { weight: 700, align: "center" });
    // equations, drawn piecewise so one term can be highlighted
    const ex = 500, f = 23;
    text(ctx, "x₁(t):  sampled by KernelSynth", ex, 60, 21, C.muted, { family: MATH });
    const parts2 = [["x₂(t) = 0.6·x₂(t−1) + ", C.ink], ["0.3·x₁(t−3)", s >= 1 ? C.ours : C.ink], [" + ε₂", C.ink]];
    let cx = ex, termX = 0, termW = 0;
    parts2.forEach(([p, c], i) => {
      const w = measure(ctx, p, f, 400, MATH);
      if (i === 1) {
        termX = cx; termW = w;
        if (s >= 1) { ctx.globalAlpha = 0.9 * hl; rrect(ctx, cx - 5, 92, w + 10, 36, 6); ctx.fillStyle = C.osoft; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = C.ours; ctx.stroke(); ctx.globalAlpha = 1; }
      }
      text(ctx, p, cx, 118, f, c, { family: MATH, weight: i === 1 && s >= 1 ? 700 : 400 });
      cx += w;
    });
    text(ctx, "x₃(t) = 0.5·x₃(t−2) − 0.4·x₂(t−1) + ε₃", ex, 170, f, C.ink, { family: MATH });
    if (s >= 1) curve(ctx, (N1[0] + N2[0]) / 2 + 30, N1[1] - 22, 400, 40, termX + termW / 2, 90, C.ours, 2, P(1, 0.3, 1.0), { dash: [5, 4] });
    // synchronous update
    const a2 = P(2, 0, 0.5);
    if (a2 > 0) {
      const gx = 560, gy = 240, cw = 64, ch = 52, cols = 6; // t−5 … t−1, then t
      text(ctx, "update: all channels read the same history up to t−1", gx - 60, gy - 14, 16, C.ink, { weight: 700, alpha: a2 });
      const rowC = [C.muted, C.teal, C.purple], rowN = ["x₁", "x₂", "x₃"];
      for (let r = 0; r < 3; r++) {
        text(ctx, rowN[r], gx - 20, gy + r * ch + 34, 17, rowC[r], { weight: 700, align: "center", alpha: a2 });
        for (let c = 0; c < cols; c++) {
          const isNew = c === cols - 1;
          const x = gx + c * cw, y = gy + r * ch;
          box(ctx, x + 3, y + 4, cw - 6, ch - 8, { r: 6, fill: isNew ? "#fff" : "#f4f2ec", stroke: isNew ? C.ours : C.grid, dash: isNew ? [5, 4] : [], alpha: a2, lw: 1.6 });
        }
      }
      for (let c = 0; c < cols; c++) text(ctx, c === cols - 1 ? "t" : `t−${cols - 1 - c}`, gx + c * cw + cw / 2, gy + 3 * ch + 18, 14, c === cols - 1 ? C.ours : C.muted, { weight: 700, align: "center", alpha: a2 });
      // reads: x₂ ← x₂(t−1), x₁(t−3); x₃ ← x₃(t−2), x₂(t−1)
      const cell = (r, lag) => [gx + (cols - 1 - lag) * cw + cw / 2, gy + r * ch + ch / 2];
      const reads = [[1, 0, 3, C.ours], [1, 1, 1, C.teal], [2, 2, 2, C.purple], [2, 1, 1, C.purple]];
      const ar = P(2, 0.5, 1.6);
      reads.forEach(([to, from, lag, c], k) => {
        const [x1, y1] = cell(from, lag), [x2, y2] = cell(to, 0);
        circle(ctx, x1, y1, 6, { fill: c, alpha: ar });
        curve(ctx, x1 + 6, y1, (x1 + x2) / 2, Math.min(y1, y2) - 18 - 6 * k, x2 - 14, y2, c, 1.8, ar, { alpha: 0.9 });
      });
      // all new values appear together
      const an = P(2, 1.8, 2.3);
      for (let r = 0; r < 3; r++) {
        const [x, y] = cell(r, 0);
        circle(ctx, x, y, 11, { fill: rowC[r], alpha: an });
      }
      tag(ctx, "← the three new values enter together", gx + cols * cw - 8, gy + 3 * ch + 46, 15, C.ours, { alpha: an, align: "right" });
    }
  };

  /* ================================================================ 12. canonical form */
  const small = (ctx, nodes, edges, a) => {
    treeEdges(ctx, nodes, edges, () => a);
    nodes.forEach((n) => treeNode(ctx, n, a, null));
  };
  const mul = (cx, cy, l, r) => [
    { kind: "op", label: "×", x: cx, y: cy },
    Object.assign({ x: cx - 62, y: cy + 82 }, l),
    Object.assign({ x: cx + 62, y: cy + 82 }, r),
  ];
  const K2 = { kind: "coef", label: "2" }, XL = { kind: "lag", label: "x(t−1)" };

  DRAW.canonica = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    // the fork: the same equation goes two ways
    box(ctx, 2, 6, 198, 46, { fill: C.osoft, stroke: C.ours, r: 10 });
    text(ctx, "equation", 100, 36, 18, C.ours, { weight: 750, align: "center" });
    arrow(ctx, 204, 22, 300, 14, C.muted, 1.8);
    arrow(ctx, 204, 40, 300, 50, C.ours, 2.4);
    text(ctx, "execute → series for training", 310, 20, 16, C.muted, { weight: 600 });
    text(ctx, "represent → auxiliary supervision target", 310, 56, 16, C.ours, { weight: 750 });
    // two trees that compute the same thing
    const a0 = P(0, 0.3, 1.0);
    small(ctx, mul(170, 140, K2, XL), [[0, 1], [0, 2]], a0);
    small(ctx, mul(470, 140, XL, K2), [[0, 1], [0, 2]], P(0, 0.6, 1.3));
    text(ctx, "2 · x(t−1)", 170, 290, 20, C.ink, { family: MATH, align: "center", alpha: a0 });
    text(ctx, "x(t−1) · 2", 470, 290, 20, C.ink, { family: MATH, align: "center", alpha: P(0, 0.6, 1.3) });
    const an = P(0, 1.4, 2.0);
    text(ctx, "≠", 320, 200, 44, C.red, { weight: 800, align: "center", alpha: an });
    text(ctx, "same function, different structures", 320, 330, 16, C.red, { weight: 700, align: "center", alpha: an });
    text(ctx, "supervision would penalize a valid rewrite", 320, 352, 15, C.muted, { align: "center", alpha: an });
    // canonical form
    const a1 = P(1, 0, 0.9), a1b = P(1, 0.8, 1.4);
    curve(ctx, 195, 116, 520, 30, 782, 190, C.ours, 2.2, a1);
    curve(ctx, 560, 205, 680, 215, 782, 222, C.ours, 2.2, a1);
    box(ctx, 790, 160, 400, 110, { fill: C.osoft, stroke: C.ours, lw: 2.6, r: 14, alpha: a1b });
    text(ctx, "canonical form", 990, 192, 17, C.ours, { weight: 750, align: "center", alpha: a1b });
    text(ctx, "2·x(t−1)", 990, 236, 30, C.ink, { family: MATH, align: "center", alpha: a1b });
    text(ctx, "a single representation for equivalent expressions", 990, 296, 15, C.ink, { weight: 600, align: "center", alpha: a1b });
    // a second example
    const a2 = P(2, 0, 0.8);
    if (a2 > 0) {
      box(ctx, 0, 384, W, 74, { fill: "#fff", r: 12, alpha: a2 });
      text(ctx, "x(t−3) + x(t−1)", 30, 429, 21, C.ink, { family: MATH, alpha: a2 });
      text(ctx, "x(t−1) + x(t−3)", 260, 429, 21, C.ink, { family: MATH, alpha: a2 });
      arrow(ctx, 450, 421, 560, 421, C.ours, 2.2, P(2, 0.4, 1.0));
      text(ctx, "x(t−1) + x(t−3)", 580, 429, 21, C.ours, { family: MATH, weight: 700, alpha: P(2, 0.8, 1.2) });
      text(ctx, "terms and factors in fixed order; equal terms summed", 800, 428, 16, C.muted, { alpha: P(2, 0.8, 1.2) });
    }
  };

  /* ================================================================ 13. teacher */
  const VEC_T = [0.9, 0.2, 0.65, 0.35, 0.8, 0.1, 0.55, 0.4];
  const VEC_P = [0.8, 0.3, 0.6, 0.45, 0.7, 0.2, 0.5, 0.5];
  const vec = (ctx, x, y, v, color, a) => v.forEach((u, i) => {
    box(ctx, x + i * 26, y, 22, 34, { r: 4, fill: "#fff", stroke: color, lw: 1.4, alpha: a });
    ctx.globalAlpha = a * (0.15 + 0.85 * u); ctx.fillStyle = color; ctx.fillRect(x + i * 26 + 2, y + 2, 18, 30); ctx.globalAlpha = 1;
  });
  const RT = rng(61);
  const TW = [series(60, (i) => Math.sin(i / 4) + 0.1 * (RT() - 0.5)), series(60, (i) => 0.7 * Math.cos(i / 6) + 0.15 * (RT() - 0.5))];

  DRAW.teacher = (ctx, s, t, W, H, T) => {
    const P = phaser(s, t);
    // top: how the teacher is trained (encoder → vector → decoder → canonical form);
    // from step 1 on only the frozen encoder is used, and the decoder dims
    const a0 = P(0, 0, 0.6), a1 = P(0, 0.6, 1.2), a2 = P(0, 1.2, 1.8), a3 = P(0, 1.8, 2.4), a4 = P(0, 2.4, 3.0);
    const use = P(1, 0, 0.6), dD = 1 - 0.65 * use;
    box(ctx, 0, 10, 300, 120, { fill: "#fffaf6", stroke: C.ours, r: 12, alpha: a0 });
    text(ctx, "equation, written any way", 16, 38, 16, C.ours, { weight: 750, alpha: a0 });
    text(ctx, "x₂(t−1)·□ + x₁(t−3)·□", 16, 78, 21, C.ink, { family: MATH, alpha: a0 });
    text(ctx, "structure, without coefficients", 16, 114, 14, C.muted, { alpha: a0 });
    arrow(ctx, 306, 70, 346, 70, C.muted, 2.2, a1);
    box(ctx, 352, 22, 190, 96, { fill: C.psoft, stroke: C.purple, lw: 2.6, r: 14, alpha: a1 });
    text(ctx, "teacher", 447, 54, 21, C.purple, { weight: 750, align: "center", alpha: a1 });
    text(ctx, "encoder", 447, 78, 15, C.purple, { align: "center", alpha: a1 });
    text(ctx, "🔒 frozen", 447, 104, 14, C.purple, { weight: 700, align: "center", alpha: use });
    arrow(ctx, 548, 70, 588, 70, C.muted, 2.2, a2);
    vec(ctx, 594, 53, VEC_T.slice(0, 6), C.purple, a2);
    text(ctx, "target vector", 672, 42, 15, C.purple, { weight: 700, align: "center", alpha: a2 });
    arrow(ctx, 756, 70, 796, 70, C.muted, 2.2, a3, { alpha: dD });
    box(ctx, 802, 22, 170, 96, { fill: "#fff", stroke: C.purple, lw: 2.2, dash: [7, 5], r: 14, alpha: a3 * dD });
    text(ctx, "decoder", 887, 56, 21, C.purple, { weight: 750, align: "center", alpha: a3 * dD });
    text(ctx, "used only in training", 887, 84, 14, C.muted, { align: "center", alpha: a3 * dD });
    arrow(ctx, 978, 70, 1004, 70, C.muted, 2.2, a4, { alpha: dD });
    text(ctx, "canonical form", 1010, 42, 14, C.ours, { weight: 750, alpha: a4 * dD });
    text(ctx, "□·x₁(t−3)", 1010, 72, 19, C.ink, { family: MATH, alpha: a4 * dD });
    text(ctx, "+ □·x₂(t−1)", 1010, 100, 19, C.ink, { family: MATH, alpha: a4 * dD });
    // bottom: the forecasting model with two heads
    const b0 = P(1, 0, 0.6);
    box(ctx, 0, 200, 380, 170, { r: 12, alpha: b0 });
    text(ctx, "series generated by this equation", 18, 228, 16, C.ink, { weight: 700, alpha: b0 });
    TW.forEach((ys, i) => { plot(ctx, ys, 10, 236 + i * 64, 360, 60, [C.teal, C.purple][i], P(1, 0.2, 1.0), 1.8); });
    const b1 = P(1, 0.5, 1.0);
    arrow(ctx, 386, 285, 446, 285, C.muted, 2.2, b1);
    box(ctx, 452, 222, 230, 126, { fill: C.bsoft, stroke: C.blue, lw: 2.6, r: 14, alpha: b1 });
    text(ctx, "Chronos-2", 567, 278, 21, C.blue, { weight: 750, align: "center", alpha: b1 });
    text(ctx, "shared encoder", 567, 304, 15, C.blue, { align: "center", alpha: b1 });
    const b2 = P(1, 1.0, 1.6);
    arrow(ctx, 688, 250, 748, 230, C.muted, 2.2, b2);
    box(ctx, 756, 196, 200, 62, { fill: "#fff", stroke: C.blue, r: 10, alpha: b2 });
    text(ctx, "forecasting head", 856, 222, 16, C.blue, { weight: 700, align: "center", alpha: b2 });
    text(ctx, "→ future values", 856, 246, 14, C.blue, { align: "center", alpha: b2 });
    // auxiliary head and the target
    const c0 = P(2, 0, 0.6), c1 = P(2, 0.6, 1.2), c2 = P(2, 1.2, 1.8);
    arrow(ctx, 688, 320, 748, 330, C.muted, 2.2, c0);
    box(ctx, 756, 300, 200, 56, { fill: "#fff", stroke: C.purple, r: 10, alpha: c0 });
    text(ctx, "auxiliary head", 856, 334, 16, C.purple, { weight: 700, align: "center", alpha: c0 });
    arrow(ctx, 962, 328, 984, 328, C.muted, 2, c1);
    vec(ctx, 990, 311, VEC_P, C.purple, c1);
    text(ctx, "predicted vector", 1094, 370, 14, C.purple, { weight: 700, align: "center", alpha: c1 });
    if (c2 > 0) {
      curve(ctx, 672, 96, 1180, 240, 1094, 304, C.purple, 2.4, c2, { dash: [7, 5] });
      tag(ctx, "move toward the target", 1010, 142, 15, C.purple, { alpha: c2 });
    }
  };

  /* ================================================================ 14. studies */
  DRAW.estudoA = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    const a = P(1, 0, 1.6);
    [["LMC-Synth", C.muted], ["OURS", C.ours]].forEach(([n, c], r) => {
      const y = 18 + r * 64;
      text(ctx, n, 0, y + 28, 16, c, { weight: 700 });
      const k = Math.round(14 * a);
      for (let i = 0; i < k; i++) box(ctx, 110 + i * 27, y + 8, 22, 30, { r: 4, fill: r ? C.osoft : C.grey, stroke: c, lw: 1.2 });
    });
    const b = P(1, 1.5, 2.0);
    text(ctx, "= same number of updates", 110, 146, 15, C.ink, { weight: 700, alpha: b });
  };
  DRAW.estudoB = (ctx, s, t, W, H) => {
    // 10 h of active time; the waiting is drawn as one block at the end (thesis: 11.84% vs 0.64%)
    const P = phaser(s, t);
    const a = P(2, 0, 2.0);
    const x0 = 110, w = 380;
    const ends = [];
    [["LMC-Synth", C.muted, 0.1184], ["OURS", C.ours, 0.0064]].forEach(([n, c, wait], r) => {
      const y = 12 + r * 56, tw = w * (1 - wait);
      ends.push(x0 + tw);
      text(ctx, n, 0, y + 28, 16, c, { weight: 700 });
      box(ctx, x0, y + 8, w, 30, { r: 5, fill: "#fff", stroke: C.grid, lw: 1.2 });
      ctx.save(); rrect(ctx, x0, y + 8, w * a, 30, 5); ctx.clip();
      ctx.fillStyle = r ? C.osoft : C.grey; ctx.fillRect(x0, y + 8, tw, 30);
      ctx.fillStyle = "#cfcabd"; ctx.fillRect(x0 + tw, y + 8, w - tw, 30);
      ctx.restore();
      text(ctx, "training", x0 + 12, y + 29, 14, c, { weight: 600, alpha: a });
      if (r === 0) text(ctx, "waiting", x0 + tw + (w - tw) / 2, y + 29, 12, C.ink, { align: "center", alpha: clamp(a * 3 - 2) });
      // waiting time in minutes: share of the 600 min budget (11.84% -> 71.0 min, 0.64% -> 3.8 min)
      text(ctx, `waiting: ${(wait * 600).toFixed(1)} min`, x0 + w, y + 3, 13, r ? C.ours : C.ink, { weight: 700, align: "right", alpha: clamp(a * 3 - 2) });
      text(ctx, "10 h", x0 + w + 8, y + 29, 16, C.ink, { weight: 700 });
    });
    // the speedup in waiting for data (thesis: 11.84% / 0.64% ≈ 18×)
    const b = P(2, 1.9, 2.5);
    if (b > 0) text(ctx, `speedup in waiting for data: ${(0.1184 / 0.0064).toFixed(1)}×`, x0 + w / 2, 136, 16, C.ours, { weight: 750, align: "center", alpha: b });
  };

  /* ================================================================ 17. conclusion */
  DRAW.conclusao = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    const a = P(0, 0, 0.6);
    box(ctx, 0, 40, 260, 76, { fill: C.osoft, stroke: C.ours, lw: 2.6, r: 14, alpha: a });
    text(ctx, "generator", 130, 72, 21, C.ours, { weight: 750, align: "center", alpha: a });
    text(ctx, "equation first", 130, 98, 15, C.ours, { align: "center", alpha: a });
    const outs = [["series for training", C.blue, 10], ["equations for supervision", C.purple, 56], ["equations to evaluate explanations", C.teal, 102]];
    outs.forEach(([n, c, y], i) => {
      const b = P(0, 0.5 + i * 0.35, 0.9 + i * 0.35);
      curve(ctx, 266, 78, 330, y + 20, 400, y + 20, c, 2.2, b);
      box(ctx, 406, y, 420, 40, { fill: "#fff", stroke: c, r: 10, alpha: b });
      text(ctx, n, 426, y + 27, 18, c, { weight: 700, alpha: b });
    });
  };

  /* ================================================================ 18. possibilities */
  const RC = rng(91);
  // computed once: a static, harder third level (more components, fixed jitter) instead of noise redrawn every frame
  const FUT_LV = (() => {
    const jit = Array.from({ length: 40 }, () => RC() - 0.5);
    return [
      series(40, (i) => Math.sin(i / 4)),
      series(40, (i) => Math.sin(i / 4) + 0.5 * Math.sin(i / 1.7)),
      series(40, (i) => Math.sin(i / 4) * Math.cos(i / 2.3) + 0.45 * Math.sin(i / 1.1) + 0.3 * Math.sin(i / 0.7 + 1)
        + 0.25 * Math.sign(Math.sin(i / 6)) + 0.25 * jit[i]),
    ];
  })();
  DRAW.futCurriculum = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    const a = P(0, 0, 1.6);
    const lv = FUT_LV;
    lv.forEach((ys, i) => { const b = clamp(a * 3 - i); box(ctx, 6 + i * 112, 8, 100, 64, { r: 6, alpha: b }); plot(ctx, ys, 6 + i * 112, 8, 100, 64, C.ours, b, 1.6); });
    arrow(ctx, 10, 96, 330, 96, C.muted, 2, a);
    text(ctx, "easy → hard, over training", 170, 116, 13, C.muted, { align: "center", alpha: a });
  };
  /* symbolic recovery: the vector the auxiliary head predicts is today only a training target; passing it through
   * the teacher's decoder (dropped after training) would give an explicit equation, read from the series alone.
   * Fragment 1: the generator kept the true equation, so the recovered one can be checked term by term. */
  DRAW.futSimbolica = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    const a0 = P(0, 0, 0.5), a1 = P(0, 0.4, 0.9), a2 = P(0, 0.8, 1.3), a3 = P(0, 1.2, 1.7), a4 = P(0, 1.6, 2.1);
    const yc = 78;
    // 1. only the series go in
    box(ctx, 0, 14, 170, 128, { r: 12, alpha: a0 });
    text(ctx, "only the series", 85, 38, 15, C.ink, { weight: 700, align: "center", alpha: a0 });
    TW.forEach((ys, i) => plot(ctx, ys.slice(0, 40), 10, 46 + i * 46, 150, 42, [C.teal, C.purple][i], a0, 1.6));
    // 2. the pretrained model with its auxiliary head
    arrow(ctx, 176, yc, 206, yc, C.muted, 2.2, a1);
    box(ctx, 212, 30, 168, 96, { fill: C.bsoft, stroke: C.blue, lw: 2.4, r: 14, alpha: a1 });
    text(ctx, "Chronos-2", 296, 66, 19, C.blue, { weight: 750, align: "center", alpha: a1 });
    text(ctx, "+ auxiliary head", 296, 92, 14, C.blue, { align: "center", alpha: a1 });
    // 3. the predicted vector: what exists today
    arrow(ctx, 386, yc, 414, yc, C.muted, 2.2, a2);
    vec(ctx, 420, yc - 17, VEC_P.slice(0, 5), C.purple, a2);
    text(ctx, "predicted vector", 485, 48, 14, C.purple, { weight: 700, align: "center", alpha: a2 });
    tag(ctx, "today: a training target only", 485, 128, 12, C.muted, { align: "center", alpha: a2 });
    // 4. the new step: decode it
    arrow(ctx, 556, yc, 584, yc, C.ours, 2.6, a3);
    box(ctx, 590, 30, 150, 96, { fill: "#fff", stroke: C.purple, lw: 2.4, dash: [7, 5], r: 14, alpha: a3 });
    text(ctx, "teacher", 665, 62, 18, C.purple, { weight: 750, align: "center", alpha: a3 });
    text(ctx, "decoder", 665, 84, 18, C.purple, { weight: 750, align: "center", alpha: a3 });
    tag(ctx, "new step", 665, 112, 12, C.ours, { align: "center", alpha: a3 });
    // 5. the explicit equation
    arrow(ctx, 746, yc, 774, yc, C.ours, 2.6, a4);
    box(ctx, 780, 22, 218, 112, { fill: "#fffaf6", stroke: C.ours, lw: 2.6, r: 14, alpha: a4 });
    text(ctx, "recovered equation", 889, 48, 15, C.ours, { weight: 750, align: "center", alpha: a4 });
    text(ctx, "x₃(t) = □·x₁(t−3)", 794, 82, 18, C.ink, { family: MATH, alpha: a4 });
    text(ctx, "+ □·x₂(t−1)", 852, 110, 18, C.ink, { family: MATH, alpha: a4 });
    text(ctx, "□ = coefficient, estimated afterwards", 998, 156, 12, C.muted, { align: "right", alpha: a4 * (1 - P(1, 0, 0.3)) });
    // fragment 1: check it against the equation the generator kept
    const b0 = P(1, 0, 0.5), b1 = P(1, 0.4, 0.9), b2 = P(1, 0.9, 1.4);
    box(ctx, 780, 196, 218, 112, { fill: C.tsoft, stroke: C.teal, lw: 2.6, r: 14, alpha: b0 });
    text(ctx, "true equation", 889, 222, 15, C.teal, { weight: 750, align: "center", alpha: b0 });
    text(ctx, "kept by the generator", 889, 240, 12, C.teal, { align: "center", alpha: b0 });
    text(ctx, "x₃(t) = 0.42·x₁(t−3)", 794, 268, 18, C.ink, { family: MATH, alpha: b0 });
    text(ctx, "+ 0.12·x₂(t−1)", 852, 294, 18, C.ink, { family: MATH, alpha: b0 });
    arrow(ctx, 889, 165, 889, 140, C.ink, 2.2, b1);
    arrow(ctx, 889, 165, 889, 190, C.ink, 2.2, b1);
    tag(ctx, "compare", 870, 171, 14, C.ink, { align: "right", alpha: b1 });
    const checks = ["same terms?  ✓", "same lags?  ✓", "same channels?  ✓"];
    checks.forEach((c, i) => text(ctx, c, 760, 222 + i * 30, 16, C.teal, { weight: 700, align: "right", alpha: clamp(b2 * 3 - i) }));
    text(ctx, "a direct test: did the model", 0, 266, 17, C.ink, { weight: 700, alpha: b2 });
    text(ctx, "learn the generating mechanism?", 0, 290, 17, C.ink, { weight: 700, alpha: b2 });
  };
  DRAW.futXai = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    const a = P(0, 0, 1.4);
    const n = [[40, 50, "A"], [170, 50, "B"], [300, 50, "Y"]];
    arrow(ctx, 62, 50, 146, 50, C.ink, 2, clamp(a * 2));
    arrow(ctx, 192, 50, 276, 50, C.ink, 2, clamp(a * 2 - 0.4));
    curve(ctx, 50, 72, 170, 128, 290, 72, C.ours, 2, clamp(a * 2 - 0.8), { dash: [5, 4] });
    n.forEach(([x, y, l]) => { circle(ctx, x, y, 20, { fill: "#fff", stroke: C.teal, lw: 2, alpha: Math.min(1, a * 2) }); text(ctx, l, x, y + 6, 16, C.teal, { weight: 700, align: "center", alpha: Math.min(1, a * 2) }); });
    tag(ctx, "indirect effect", 170, 104, 13, C.ours, { align: "center", alpha: clamp(a * 2 - 1) });
  };


  /* regime switching: one channel alternates between two known equations; the switch points (and the
   * rule that triggers them) are part of the ground truth. Fragment 1 shows the switching logic. */
  const REG = (() => {
    const G = gauss(rng(57)), x = [0.2, 0.1], reg = ["A", "A"];
    for (let i = 2; i < 100; i++) {
      const r = i >= 40 && i < 70 ? "B" : "A";
      reg.push(r);
      x.push(r === "A" ? 0.9 * x[i - 1] + 0.18 * G() : -0.6 * x[i - 1] + 0.3 * x[i - 2] + 0.3 * G());
    }
    return { x, reg };
  })();
  DRAW.futRegime = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    const N = 100, x0 = 30, pw = 940, py = 30, ph = 120, sw = pw / N;
    const lo = Math.min(...REG.x), hi = Math.max(...REG.x);
    const a0 = P(0, 0, 0.6), aL = P(0, 0.3, 2.2), aS = P(0, 2.0, 2.6), aR = P(1, 0, 0.8);
    // regime backgrounds
    [[0, 40, "A"], [40, 70, "B"], [70, 100, "A"]].forEach(([i0, i1, r]) => {
      const A = r === "A";
      box(ctx, x0 + i0 * sw, py - 14, (i1 - i0) * sw, ph + 26, { r: 6, lw: 1, fill: A ? "#eef3fd" : "#fdf1e7", stroke: A ? "#c9d6f5" : "#f3cfb2", alpha: a0 });
      text(ctx, "regime " + r, x0 + (i0 + i1) / 2 * sw, py + 2, 14, A ? C.blue : C.ours, { weight: 700, align: "center", alpha: a0 });
    });
    // the series, colored by the equation that produced each step
    const n = Math.max(2, Math.floor(N * aL));
    for (let i = 1; i < n; i++) {
      const xa = x0 + (i - 0.5) * sw, xb = x0 + (i + 0.5) * sw;
      const ya = yAt(REG.x[i - 1], lo, hi, py + 8, ph, 8), yb = yAt(REG.x[i], lo, hi, py + 8, ph, 8);
      ctx.strokeStyle = REG.reg[i] === "A" ? C.blue : C.ours; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke();
    }
    // known switch points
    [40, 70].forEach((i) => {
      const x = x0 + i * sw;
      ctx.globalAlpha = aS; ctx.setLineDash([5, 4]); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(x, py - 14); ctx.lineTo(x, py + ph + 12); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      tag(ctx, "switch at t = " + i, x, py + ph + 30, 13, C.ink, { align: "center", alpha: aS });
    });
    // the two equations
    const ey = 196;
    box(ctx, x0, ey, 400, 40, { r: 9, fill: C.bsoft, stroke: C.blue, alpha: a0 });
    text(ctx, "A:  x(t) = 0.9·x(t−1) + ε", x0 + 16, ey + 27, 19, C.ink, { family: MATH, alpha: a0 });
    box(ctx, x0 + 430, ey, 510, 40, { r: 9, fill: C.osoft, stroke: C.ours, alpha: a0 });
    text(ctx, "B:  x(t) = −0.6·x(t−1) + 0.3·x(t−2) + ε", x0 + 446, ey + 27, 19, C.ink, { family: MATH, alpha: a0 });
    // the switching logic
    text(ctx, "switching logic:  if condition(t) then A else B   (a fixed time, a threshold on another channel, …)", x0 + pw / 2, ey + 76, 16, C.purple, { weight: 700, align: "center", alpha: aR });
  };

  /* fourth possibility: adaptive patching. 64 context steps in four 16-step patches; the known
   * dependencies (lags 3, 7 and 20 of the next value) fall in two patches, which split into 4-step
   * patches on the first fragment. */
  const PATCH_SER = series(64, (i) => Math.sin(i / 5) + 0.45 * Math.sin(i / 2.1 + 0.6) + 0.2 * Math.cos(i / 1.3));
  DRAW.futPatch = (ctx, s, t, W, H) => {
    const P = phaser(s, t);
    const N = 64, x0 = 30, pw = 840, sw = pw / N, py = 24, ph = 110, by = 168, bh = 46;
    const lo = Math.min(...PATCH_SER), hi = Math.max(...PATCH_SER);
    const sx = (i) => x0 + (i + 0.5) * sw, syv = (i) => yAt(PATCH_SER[i], lo, hi, py, ph, 8);
    const a0 = P(0, 0, 1.0), a1 = P(0, 0.8, 1.6);
    // the series and the value to predict
    ctx.globalAlpha = a0; ctx.beginPath();
    PATCH_SER.forEach((v, i) => (i ? ctx.lineTo(sx(i), syv(i)) : ctx.moveTo(sx(i), syv(i))));
    ctx.strokeStyle = C.blue; ctx.lineWidth = 2.2; ctx.lineJoin = "round"; ctx.stroke(); ctx.globalAlpha = 1;
    const tx = x0 + pw + 70, ty = py + ph / 2;
    circle(ctx, tx, ty, 9, { fill: C.osoft, stroke: C.ours, lw: 2.4, alpha: a0 });
    text(ctx, "x(t)", tx, ty - 18, 16, C.ours, { weight: 700, align: "center", alpha: a0, family: MATH });
    // known dependencies
    const deps = [3, 7, 20];
    deps.forEach((l, j) => {
      const i = N - l, b = P(0, 1.0 + 0.25 * j, 1.6 + 0.25 * j);
      curve(ctx, sx(i), syv(i), (sx(i) + tx) / 2, py - 18 - 10 * j, tx - 10, ty - 4, C.ours, 1.8, b, { dash: [5, 4] });
      circle(ctx, sx(i), syv(i), 5.5, { fill: C.ours, alpha: b });
      tag(ctx, "t−" + l, sx(i), by - 8, 12, C.ours, { align: "center", alpha: b });
    });
    // patches: fixed 16 steps; on the fragment, the ones holding a dependency split into 4-step patches
    const split = P(1, 0, 1.0), hit = (k) => deps.some((l) => Math.floor((N - l) / 16) === k);
    for (let k = 0; k < 4; k++) {
      const x = x0 + k * 16 * sw, w = 16 * sw, on = hit(k);
      if (!on || split < 1) box(ctx, x + 3, by, w - 6, bh, { r: 8, fill: C.bsoft, stroke: C.blue, lw: 1.8, alpha: a0 * (on ? 1 - split : 1) });
      if (!on && split > 0.5) text(ctx, "16", x + w / 2, by + 29, 15, C.blue, { weight: 700, align: "center", alpha: a0 });
      if (!on && split <= 0.5) text(ctx, "16 steps", x + w / 2, by + 29, 15, C.blue, { weight: 700, align: "center", alpha: a0 });
      if (on && split <= 0.5) text(ctx, "16 steps", x + w / 2, by + 29, 15, C.blue, { weight: 700, align: "center", alpha: a0 * (1 - 2 * split) });
      if (on && split > 0) for (let q = 0; q < 4; q++) {
        const xq = x + q * 4 * sw;
        box(ctx, xq + 2, by, 4 * sw - 4, bh, { r: 6, fill: C.osoft, stroke: C.ours, lw: 1.8, alpha: split });
        text(ctx, "4", xq + 2 * sw, by + 29, 14, C.ours, { weight: 700, align: "center", alpha: split });
      }
    }
    // caption
    const c0 = a1 * (1 - split), c1 = split;
    text(ctx, "today: each token joins 16 steps, both those that matter and those that do not", 450, by + bh + 38, 16, C.muted, { align: "center", alpha: c0 });
    text(ctx, "with known dependencies: break only the relevant patches into smaller ones", 450, by + bh + 38, 16, C.ours, { weight: 700, align: "center", alpha: c1 });
  };

  /* ================================================================ pipeline: the overall diagram
   * One drawing, six moments (data-stage): base → estab → gerar → sup → canon → teacher.
   * Box positions never move, so js/demo_zoom.js can zoom into them (see PIPE_BOX).
   */
  const PIPE_BOX = {
    A: [2, 220, 200, 120], B: [250, 220, 190, 120], C: [490, 220, 230, 120], D: [770, 220, 190, 120], E: [1008, 220, 190, 120],
    F: [250, 50, 190, 110], G: [490, 50, 230, 110], Hd: [1008, 50, 190, 110],
  };
  const miniTree = (ctx, cx, cy, a) => {
    const pts = [[0, 0], [-34, 22], [34, 22], [-50, 44], [-18, 44], [18, 44], [50, 44]];
    [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6]].forEach(([i, j]) => {
      ctx.globalAlpha = a; ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(cx + pts[i][0], cy + pts[i][1]); ctx.lineTo(cx + pts[j][0], cy + pts[j][1]); ctx.stroke(); ctx.globalAlpha = 1;
    });
    pts.forEach(([x, y], i) => i < 3
      ? circle(ctx, cx + x, cy + y, 6, { fill: "#fff", stroke: C.ink, lw: 1.6, alpha: a })
      : box(ctx, cx + x - 6, cy + y - 6, 12, 12, { r: 3, fill: i % 2 ? C.tsoft : C.bsoft, stroke: i % 2 ? C.teal : C.blue, lw: 1.4, alpha: a }));
  };
  const PIPE_SER = [series(70, (i) => Math.sin(i / 4) + 0.3 * Math.sin(i / 1.7)), series(70, (i) => 0.8 * Math.cos(i / 6) + 0.25 * Math.sin(i / 2.3)), series(70, (i) => Math.sin(i / 9) * 0.9 + 0.2 * Math.cos(i))];
  const PIPE_TXT = {
    base: "A sampled equation generates a series; the model learns to forecast that series' future.",
    estab: "Problem: some equations explode. Solution: a stability control before generating.",
    gerar: "Now, the same path with several channels in the same system.",
    sup: "The equation that generated the series could also be a training target. But how to represent it?",
    canon: "Computing the canonical form is iterative (expand, sort, sum): the time varies from equation to equation.",
    teacher: "An encoder (teacher) replaces this step: standardized time, and the vector becomes a target for an auxiliary head.",
  };

  DRAW.pipeline = (ctx, s, t, W, H, T, d) => {
    const stage = (d && d.stage) || "base";
    const order = ["base", "estab", "gerar", "sup", "canon", "teacher"], k = order.indexOf(stage);
    const fresh = (a, b) => ease(seg(t, a, b));          // animates on entering this slide
    const built = d && d.built === "1";               // a repeat of the base overview: already drawn
    const intro = (a, b) => (k === 0 && !built ? fresh(a, b) : 1); // the base diagram only builds once
    const focus = { base: null, estab: "B", gerar: "C", sup: null, canon: "F", teacher: "F" }[stage];
    const pb = (name, title, sub, col, soft, a, o = {}) => {
      const [x, y, w, h] = PIPE_BOX[name], on = focus === name;
      if (a <= 0) return;
      if (on) { ctx.globalAlpha = 0.25 * a * blink(T, 1.6); rrect(ctx, x - 7, y - 7, w + 14, h + 14, 16); ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = 1; }
      const sc = o.grow === undefined ? 1 : o.grow;
      ctx.save(); ctx.translate(x + w / 2, y + h / 2); ctx.scale(sc, sc); ctx.translate(-(x + w / 2), -(y + h / 2));
      box(ctx, x, y, w, h, { fill: soft, stroke: col, lw: on ? 3.2 : 2.2, r: 14, alpha: a });
      text(ctx, title, x + w / 2, y + 28, 18, col, { weight: 750, align: "center", alpha: a });
      if (sub) text(ctx, sub, x + w / 2, y + h - 14, 14, C.muted, { align: "center", alpha: a });
      ctx.restore();
    };
    const mid = (n) => { const [x, y, w, h] = PIPE_BOX[n]; return [x + w / 2, y + h / 2]; };
    const R = (n) => PIPE_BOX[n][0] + PIPE_BOX[n][2], L = (n) => PIPE_BOX[n][0], yM = 280;

    // ---- main row
    const aA = intro(0, 0.5), aC = intro(0.7, 1.2), aD = intro(1.4, 1.9), aE = intro(2.0, 2.5);
    pb("A", "sample equation", "one equation per channel", C.ours, C.osoft, aA);
    miniTree(ctx, 102, 256, aA);
    const hasB = k >= 1, gB = k === 1 ? fresh(0.3, 1.2) : hasB ? 1 : 0;
    if (gB > 0) {
      arrow(ctx, R("A") + 4, yM, L("B") - 4, yM, C.muted, 2, 1, { alpha: gB });
      pb("B", "stability", null, C.ours, "#fff4ec", gB, { grow: 0.4 + 0.6 * gB });
      text(ctx, "control", 345, 270, 18, C.ours, { weight: 750, align: "center", alpha: gB });
      text(ctx, "Shao–Wu · Jacobian", 345, 300, 13, C.muted, { align: "center", alpha: gB });
      text(ctx, "Heaps", 345, 318, 13, C.muted, { align: "center", alpha: gB });
      arrow(ctx, R("B") + 4, yM, L("C") - 4, yM, C.muted, 2, 1, { alpha: gB });
    }
    if (gB < 1) arrow(ctx, R("A") + 4, yM, L("C") - 4, yM, C.muted, 2, aC, { alpha: 1 - gB });
    pb("C", "generate series", null, C.blue, C.bsoft, aC);
    const nCh = k >= 2 ? 3 : 1, gC = k === 2 ? fresh(0.3, 1.0) : 1;
    for (let i = 0; i < nCh; i++) {
      const a = i === 0 ? aC : aC * gC;
      plot(ctx, PIPE_SER[i], 500, nCh === 1 ? 252 : 254 + i * 27, 210, nCh === 1 ? 80 : 30, [C.blue, C.teal, C.purple][i], a, 1.8, { alpha: a });
    }
    arrow(ctx, R("C") + 4, yM, L("D") - 4, yM, C.muted, 2, aD);
    pb("D", "Chronos-2", "encoder", C.blue, "#fff", aD);
    arrow(ctx, R("D") + 4, yM, L("E") - 4, yM, C.muted, 2, aE);
    pb("E", "forecasting", "predicts the future", C.blue, "#fff", aE);
    text(ctx, "head", 1103, 278, 18, C.blue, { weight: 750, align: "center", alpha: aE });

    // ---- the equation as a target
    if (k === 3) {
      const a = fresh(0.3, 1.3), q = fresh(1.2, 1.8);
      curve(ctx, 102, 216, 102, 100, L("F") - 4, 100, C.ours, 2.4, a, { dash: [7, 5] });
      box(ctx, 250, 50, 470, 110, { fill: "#fffaf6", stroke: C.ours, dash: [7, 5], r: 14, alpha: q });
      text(ctx, "the equation as a target?", 485, 92, 20, C.ours, { weight: 750, align: "center", alpha: q });
      text(ctx, "2·x(t−1)  or  x(t−1)·2  ?", 485, 128, 19, C.ink, { family: MATH, align: "center", alpha: q });
      text(ctx, "?", 1103, 118, 54, C.ours, { weight: 800, align: "center", alpha: q * blink(T) });
    }
    if (k >= 4) {
      // the iterative canonicalizer (canon), replaced by the teacher (teacher)
      const a1 = k === 4 ? fresh(0.2, 0.8) : 1;
      const out = k === 5 ? fresh(0.7, 1.4) : 0, inn = k === 5 ? fresh(1.0, 1.7) : 0;
      curve(ctx, 102, 216, 102, 100, L("F") - 4, 100, C.ours, 2.4, a1);
      const ai = a1 * (1 - out);
      if (ai > 0) {
        pb("F", "canonical form", null, C.ours, C.osoft, ai, { grow: 1 - 0.5 * out });
        // a turning loop and the step it is on
        const cx = 282, cy = 118, ang = T * 3;
        ctx.globalAlpha = ai; ctx.strokeStyle = C.ours; ctx.lineWidth = 2.6;
        ctx.beginPath(); ctx.arc(cx, cy, 15, ang, ang + 1.6 * Math.PI); ctx.stroke();
        const ex = cx + 15 * Math.cos(ang + 1.6 * Math.PI), ey = cy + 15 * Math.sin(ang + 1.6 * Math.PI), tg = ang + 1.6 * Math.PI + Math.PI / 2;
        ctx.fillStyle = C.ours; ctx.beginPath(); ctx.moveTo(ex + 6 * Math.cos(tg), ey + 6 * Math.sin(tg));
        ctx.lineTo(ex + 6 * Math.cos(tg + 2.3), ey + 6 * Math.sin(tg + 2.3)); ctx.lineTo(ex + 6 * Math.cos(tg - 2.3), ey + 6 * Math.sin(tg - 2.3)); ctx.fill(); ctx.globalAlpha = 1;
        const step = Math.floor(T * 1.5) % 3;
        ["expand", "sort", "sum"].forEach((w, i) => text(ctx, w, 312, 102 + i * 18, 14, i === step ? C.ours : C.muted, { weight: i === step ? 750 : 400, alpha: ai }));
      }
      if (inn > 0) {
        pb("F", "teacher", "frozen encoder", C.purple, C.psoft, inn, { grow: 0.5 + 0.5 * inn });
        vec(ctx, 267, 88, VEC_T.slice(0, 6), C.purple, inn);
      }
      // time per equation: uneven for the loop, the same for the encoder
      const ab = k === 4 ? fresh(0.8, 1.6) : 1, m = k === 5 ? fresh(1.2, 2.0) : 0;
      text(ctx, m > 0.5 ? "time per equation: standardized" : "time per equation: varies (up to ~155 µs in tests)", 500, 68, 15, m > 0.5 ? C.purple : C.ours, { weight: 700, alpha: ab });
      [14, 46, 22, 70, 30, 58].forEach((h, i) => {
        const x = 504 + i * 34, hu = h * ab, he = 30;
        if (m < 1) box(ctx, x, 150 - hu, 22, hu, { r: 3, fill: C.osoft, stroke: C.ours, lw: 1.4, alpha: ab * (1 - m) });
        if (m > 0) box(ctx, x, 150 - he, 22, he, { r: 3, fill: C.psoft, stroke: C.purple, lw: 1.4, alpha: m });
      });
      // worst case measured for the iterative canonicalizer (experiments/canonicalization/01_reference.ipynb)
      if (k === 5) text(ctx, "iterative canonicalization: up to ~155 µs per equation in tests", 605, 182, 13, C.muted, { align: "center", alpha: ab });
      // the drawback of the canonical form as a target: generating it needs a decoder (replaced by the vector head)
      const dIn = k === 4 ? fresh(1.8, 2.4) : 1, dOut = k === 5 ? fresh(2.2, 2.8) : 0, ad = dIn * (1 - dOut);
      if (ad > 0) {
        const [x, y, w, h] = PIPE_BOX.Hd;
        arrow(ctx, 865, 216, 1010, 166, C.red, 2, ad, { dash: [6, 4] });
        box(ctx, x, y, w, h, { fill: "#fdecec", stroke: C.red, lw: 2.4, r: 14, dash: [7, 5], alpha: ad });
        text(ctx, "needs a decoder", x + w / 2 - 8, y + 30, 18, C.red, { weight: 750, align: "center", alpha: ad });
        text(ctx, "writes the form token", x + w / 2, y + 60, 14, C.muted, { align: "center", alpha: ad });
        text(ctx, "by token: extra model", x + w / 2, y + 78, 14, C.muted, { align: "center", alpha: ad });
        circle(ctx, x + w - 16, y + 16, 11, { fill: C.red, stroke: C.red, lw: 1, alpha: ad });
        text(ctx, "\u2715", x + w - 16, y + 21, 13, "#fff", { weight: 800, align: "center", alpha: ad });
      }
      if (k === 5) {
        const a3 = fresh(2.0, 2.6), a4 = fresh(2.5, 3.1);
        curve(ctx, 345, 46, 700, -10, L("Hd") - 4, 80, C.purple, 2.2, a3, { dash: [7, 5] });
        tag(ctx, "target vector", 868, 40, 14, C.purple, { align: "center", alpha: a3 });
        arrow(ctx, 865, 216, 1010, 166, C.muted, 2, a4);
        pb("Hd", "auxiliary head", "predicts the vector", C.purple, "#fff", a4);
      }
    }
    // caption
    const ac = k === 0 && !built ? fresh(2.6, 3.1) : k === 0 ? 1 : fresh(0.4, 0.9);
    box(ctx, 2, 372, 1196, 52, { fill: "#f4f2ec", stroke: "#e4e1d8", r: 12, alpha: ac });
    text(ctx, PIPE_TXT[stage], 24, 405, 18, C.ink, { weight: 600, alpha: ac });
  };

  /* ------------------------------------------------------------------ driver */
  const items = [...document.querySelectorAll("canvas.anim")].map((el) => ({
    el, sec: el.closest("section"), draw: DRAW[el.dataset.draw], w: +el.dataset.w, h: +el.dataset.h,
  })).filter((it) => it.draw && it.sec);
  items.forEach((it) => { it.ctx = setup(it.el, it.w, it.h); it.s = -1; it.t0 = 0; });

  const tick = (now) => {
    const cur = window.Reveal && Reveal.getCurrentSlide && Reveal.getCurrentSlide();
    items.forEach((it) => {
      if (!POSTER && cur !== it.sec) { it.s = -1; return; }
      const s = POSTER ? +(it.el.dataset.step || 0) : it.sec.querySelectorAll(".fragment.visible").length;
      if (s !== it.s) { it.s = s; it.t0 = now; }
      const t = STATIC ? 99 : (now - it.t0) / 1000;
      it.ctx.clearRect(0, 0, it.w, it.h);
      // data-scale: draw a small drawing enlarged (logical size = data-w/h divided by the scale)
      const sc = +(it.el.dataset.scale || 1);
      it.ctx.save(); it.ctx.scale(sc, sc);
      it.draw(it.ctx, s, t, it.w / sc, it.h / sc, STATIC ? 0.4 : now / 1000, it.el.dataset);
      it.ctx.restore();
    });
    if (!POSTER) requestAnimationFrame(tick); // the poster is drawn once

  };
  requestAnimationFrame(tick);
})();
