/* Slide "metric": how the comparison metric is computed, step by step.
 *
 * Steps 0-3 use an illustrative hourly series (a daily cycle whose amplitude changes from day to day),
 * so that repeating yesterday makes visible errors. Steps 4-5 use real numbers: the per-channel ratios
 * of our Study A checkpoint (the p = 0.50 run) at Ibirapuera, 2019, whose geometric mean is the 0.9265
 * cell of the comparison table (outputs/prior_baseline/preliminary_selection_2019.json).
 */
(function () {
  const Z = window.ZC;
  if (!Z) return;
  const { col, seg, ease, text, box, arrow, chips } = Z;
  const W = 1200, H = 500;
  const NAIVE = col.teal, MODEL = col.ours;

  // ---- illustrative channel: 96 h known, 96 h to forecast ----
  const N = 192, NOW = 96;
  const DAY_AMP = [1.0, 0.75, 1.2, 1.35, 0.85, 1.1, 0.8, 1.0];
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5);
  const cycle = (t) => Math.sin((2 * Math.PI * (t - 9)) / 24);
  const truth = Array.from({ length: N }, (_, t) => 30 + 15 * DAY_AMP[Math.floor(t / 24)] * cycle(t) + 3 * rnd());
  const naive = truth.map((v, t) => (t < NOW ? null : truth[NOW - 24 + ((t - NOW) % 24)]));
  // a reasonable but imperfect forecast: the mean daily cycle, slightly late
  const model = truth.map((v, t) => (t < NOW ? null : 30 + 13 * cycle(t - 1.3)));
  const mae = (f) => {
    let s = 0;
    for (let t = NOW; t < N; t++) s += Math.abs(f[t] - truth[t]);
    return s / (N - NOW);
  };
  const MAE_N = mae(naive), MAE_M = mae(model), RATIO = MAE_M / MAE_N;

  // ---- real per-channel ratios: ours, Study A, Ibirapuera 2019 ----
  const CH = [
    ["O₃", "ppbv", 0.972249], ["NO", "ppbv", 1.005251], ["NO₂", "ppbv", 0.874557],
    ["CO", "ppmv", 0.920186], ["PM₂.₅", "µg/m³", 0.868185],
  ];
  const GEO = Math.exp(CH.reduce((s, c) => s + Math.log(c[2]), 0) / CH.length);

  // ---- plot frame for steps 0-3 ----
  const PX = 70, PW = 760, PY = 70, PH = 300, LO = 5, HI = 58;
  const X = (t) => PX + (t / (N - 1)) * PW, Y = (v) => PY + PH - ((v - LO) / (HI - LO)) * PH;

  function series(ctx, arr, from, to, color, lw, dash) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    let started = false;
    for (let t = from; t < to; t++) {
      if (arr[t] === null) continue;
      started ? ctx.lineTo(X(t), Y(arr[t])) : ctx.moveTo(X(t), Y(arr[t]));
      started = true;
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function errorBars(ctx, arr, color, f) {
    const last = NOW + Math.floor((N - NOW) * f);
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.35;
    ctx.lineWidth = 3;
    for (let t = NOW; t < last; t++) {
      ctx.beginPath();
      ctx.moveTo(X(t), Y(truth[t]));
      ctx.lineTo(X(t), Y(arr[t]));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  function frame(ctx) {
    ctx.fillStyle = "#f6f4ee";
    ctx.fillRect(X(NOW), PY, PX + PW - X(NOW), PH);
    ctx.strokeStyle = col.line;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(PX, PY, PW, PH);
    for (let d = 1; d < 8; d++) {
      ctx.strokeStyle = d === 4 ? col.ink : col.line;
      ctx.lineWidth = d === 4 ? 2 : 1;
      ctx.setLineDash(d === 4 ? [] : [3, 4]);
      ctx.beginPath(); ctx.moveTo(X(d * 24), PY); ctx.lineTo(X(d * 24), PY + PH); ctx.stroke();
    }
    ctx.setLineDash([]);
    text(ctx, "now", X(NOW), PY - 8, 14, col.ink, { align: "center", weight: 700 });
    text(ctx, "96 h known (context)", (PX + X(NOW)) / 2, PY + PH + 24, 15, col.muted, { align: "center" });
    text(ctx, "96 h to forecast", (X(NOW) + PX + PW) / 2, PY + PH + 24, 15, col.muted, { align: "center" });
    text(ctx, "one channel, e.g. ozone (illustrative)", PX, PY - 8, 14, col.muted);
  }
  function legend(ctx, items, y) {
    items.forEach(([label, color, dash], i) => {
      const x = PX + 8 + i * 210, yy = y;
      ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.setLineDash(dash || []);
      ctx.beginPath(); ctx.moveTo(x, yy); ctx.lineTo(x + 28, yy); ctx.stroke(); ctx.setLineDash([]);
      text(ctx, label, x + 36, yy + 5, 14.5, col.ink);
    });
  }
  function maeBox(ctx, y, label, value, color, alpha) {
    ctx.globalAlpha = alpha;
    box(ctx, 870, y, 310, 76, { stroke: color, lw: 2.2 });
    text(ctx, label, 886, y + 26, 15.5, color, { weight: 700 });
    text(ctx, `MAE = mean of |forecast − truth|`, 886, y + 48, 14, col.muted);
    text(ctx, `= ${value.toFixed(2)}`, 886, y + 68, 16, col.ink, { weight: 700 });
    ctx.globalAlpha = 1;
  }

  // ---- steps ----
  function stepSeries(ctx, step, p) {
    frame(ctx);
    const reveal = step === 0 ? ease(seg(p, 0, 0.7)) : 1;
    series(ctx, truth, 0, NOW, col.ink, 2.2);
    series(ctx, truth, NOW, NOW + Math.floor((N - NOW) * reveal), col.ink, 2.2, step === 0 ? [] : [1, 0]);
    const items = [["truth", col.ink]];
    if (step >= 1) {
      // copy the last known day forward, one day at a time
      const f = step === 1 ? ease(seg(p, 0.1, 0.8)) : 1;
      if (step === 1 && f < 1) {
        ctx.fillStyle = "rgba(15,118,110,0.12)";
        ctx.fillRect(X(NOW - 24), PY, X(NOW) - X(NOW - 24), PH);
        text(ctx, "last 24 h", X(NOW - 12), PY + 18, 13.5, NAIVE, { align: "center", weight: 700 });
      }
      series(ctx, naive, NOW, NOW + Math.floor((N - NOW) * f), NAIVE, 2.4, [7, 5]);
      items.push(["repeat the last 24 h", NAIVE, [7, 5]]);
      if (step >= 2) errorBars(ctx, naive, NAIVE, step === 2 ? ease(seg(p, 0.05, 0.45)) : 1);
    }
    if (step >= 2) {
      const f = step === 2 ? ease(seg(p, 0.4, 0.75)) : 1;
      series(ctx, model, NOW, NOW + Math.floor((N - NOW) * f), MODEL, 2.6);
      errorBars(ctx, model, MODEL, step === 2 ? ease(seg(p, 0.55, 0.95)) : 1);
      items.push(["our model's forecast", MODEL]);
    }
    legend(ctx, items, PY + PH + 50);

    // right column
    if (step === 0) {
      ctx.globalAlpha = ease(seg(p, 0.5, 0.9));
      box(ctx, 870, 110, 310, 150, { stroke: col.line });
      Z.wrap(ctx, "Zero-shot: the model sees only the 96 known hours of every channel and forecasts the next 96.", 886, 142, 280, 24, 16, col.ink);
      ctx.globalAlpha = 1;
    }
    if (step === 1) {
      ctx.globalAlpha = ease(seg(p, 0.4, 0.9));
      box(ctx, 870, 110, 310, 170, { stroke: NAIVE, lw: 2.2 });
      Z.wrap(ctx, "The reference: tomorrow looks like today. Repeat the last 24 hours over the whole horizon (24-hour seasonal naive).", 886, 142, 280, 24, 16, col.ink);
      ctx.globalAlpha = 1;
    }
    if (step >= 2) {
      maeBox(ctx, 80, "Reference error", MAE_N, NAIVE, step === 2 ? ease(seg(p, 0.3, 0.5)) : 1);
      maeBox(ctx, 168, "Model error", MAE_M, MODEL, step === 2 ? ease(seg(p, 0.8, 1)) : 1);
    }
    if (step === 3) {
      const a = ease(seg(p, 0.1, 0.5));
      ctx.globalAlpha = a;
      box(ctx, 870, 262, 310, 112, { stroke: col.ink, lw: 2.6, fill: "#fffdf7" });
      text(ctx, "ratio for this channel", 886, 288, 15, col.muted, { weight: 600 });
      text(ctx, `${MAE_M.toFixed(2)} / ${MAE_N.toFixed(2)} = ${RATIO.toFixed(2)}`, 886, 322, 26, col.ink, { weight: 800 });
      text(ctx, `${Math.round((1 - RATIO) * 100)}% less error than repeating yesterday`, 886, 352, 14.5, MODEL, { weight: 700 });
      ctx.globalAlpha = ease(seg(p, 0.5, 0.9));
      Z.wrap(ctx, "In the evaluation each MAE averages all 96 hours of every daily origin of the evaluation period (255 at Ibirapuera, 2019).", 870, 398, 310, 18, 13, col.muted);
      ctx.globalAlpha = 1;
    }
  }

  // log-scale bars around 1, for steps 4-5
  const BX = 120, BW = 620, BY = 70, BH = 300, RLO = 0.8, RHI = 1.1;
  const BYv = (r) => BY + BH - ((Math.log(r) - Math.log(RLO)) / (Math.log(RHI) - Math.log(RLO))) * BH;
  function bars(ctx, step, p) {
    // axis
    ctx.strokeStyle = col.line; ctx.lineWidth = 1;
    [0.8, 0.9, 1.0, 1.1].forEach((r) => {
      ctx.setLineDash(r === 1 ? [] : [3, 4]);
      ctx.strokeStyle = r === 1 ? col.ink : col.line;
      ctx.lineWidth = r === 1 ? 2 : 1;
      ctx.beginPath(); ctx.moveTo(BX, BYv(r)); ctx.lineTo(BX + BW, BYv(r)); ctx.stroke();
      text(ctx, r.toFixed(1), BX - 10, BYv(r) + 5, 14, r === 1 ? col.ink : col.muted, { align: "right", weight: r === 1 ? 700 : 400 });
    });
    ctx.setLineDash([]);
    text(ctx, "worse ↑", BX + BW + 12, BYv(1.04), 14, col.muted);
    text(ctx, "better ↓", BX + BW + 12, BYv(0.96), 14, col.muted);
    text(ctx, "MAE ratio, log scale", BX - 60, BY - 14, 14, col.muted);
    const slot = BW / CH.length;
    CH.forEach(([name, unit, r], i) => {
      const g = step === 4 ? ease(seg(p, 0.08 + i * 0.12, 0.3 + i * 0.12)) : 1;
      const x = BX + i * slot + slot * 0.22, w = slot * 0.56;
      const y1 = BYv(1), y2 = y1 + (BYv(r) - y1) * g;
      ctx.fillStyle = r < 1 ? MODEL : "#9ca3af";
      ctx.globalAlpha = step === 5 ? 0.45 : 0.9;
      ctx.fillRect(x, Math.min(y1, y2), w, Math.abs(y2 - y1));
      ctx.globalAlpha = 1;
      text(ctx, name, x + w / 2, BY + BH + 24, 17, col.ink, { align: "center", weight: 700 });
      text(ctx, unit, x + w / 2, BY + BH + 44, 13.5, col.muted, { align: "center" });
      if (g > 0.95) text(ctx, r.toFixed(3), x + w / 2, r < 1 ? y2 + 18 : y2 - 7, 14, col.ink, { align: "center", weight: 600 });
    });
  }
  function stepChannels(ctx, step, p) {
    bars(ctx, step, p);
    if (step === 4) {
      ctx.globalAlpha = ease(seg(p, 0.55, 0.9));
      box(ctx, 890, 110, 290, 190, { stroke: col.line });
      Z.wrap(ctx, "Same ratio for every channel of the dataset. Units differ (ppbv, ppmv, µg/m³), but each ratio has none.", 906, 142, 260, 24, 16, col.ink);
      text(ctx, "Real values: our Study A model,", 906, 250, 13.5, col.muted);
      text(ctx, "Ibirapuera 2019.", 906, 268, 13.5, col.muted);
      ctx.globalAlpha = 1;
    }
    if (step === 5) {
      const a = ease(seg(p, 0.05, 0.4));
      const y = BYv(1) + (BYv(GEO) - BYv(1)) * a;
      ctx.strokeStyle = col.ink; ctx.lineWidth = 3; ctx.setLineDash([10, 6]);
      ctx.beginPath(); ctx.moveTo(BX, y); ctx.lineTo(BX + BW, y); ctx.stroke(); ctx.setLineDash([]);
      text(ctx, GEO.toFixed(4), BX + BW + 12, y + 6, 20, col.ink, { weight: 800 });
      ctx.globalAlpha = ease(seg(p, 0.35, 0.7));
      box(ctx, 860, 100, 320, 220, { stroke: col.ink, lw: 2.4, fill: "#fffdf7" });
      text(ctx, "geometric mean over channels", 876, 128, 15, col.muted, { weight: 600 });
      text(ctx, "(r₁ · r₂ · r₃ · r₄ · r₅)^(1/5)", 876, 162, 21, col.ink, { weight: 700, family: Z.MATH });
      text(ctx, `= ${GEO.toFixed(4)}`, 876, 198, 26, MODEL, { weight: 800 });
      Z.wrap(ctx, "One number per dataset: the cell “Ours, Study A, Ibirapuera” of the table. Datasets are never pooled.", 876, 234, 290, 22, 14.5, col.ink);
      ctx.globalAlpha = 1;
    }
  }
  function stepAdvantages(ctx, p) {
    const a = ease(seg(p, 0.05, 0.5));
    ctx.globalAlpha = a;
    text(ctx, "Why this metric", W / 2, 190, 20, col.muted, { align: "center", weight: 600 });
    const line = "No units  ·  one scale for every channel and dataset  ·  below 1 beats repeating yesterday  ·  a 2× gain and a 2× loss cancel";
    let size = 22;
    while (size > 12 && Z.measure(ctx, line, size, 700) > W - 60) size -= 0.5;
    text(ctx, line, W / 2, 250, size, col.ink, { align: "center", weight: 700 });
    ctx.globalAlpha = ease(seg(p, 0.45, 0.9));
    ctx.strokeStyle = MODEL; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(W / 2 - 160, 276); ctx.lineTo(W / 2 + 160, 276); ctx.stroke();
    ctx.globalAlpha = 1;
  }

  const STAGES = ["one channel", "reference", "errors", "ratio", "all channels", "one number"];
  const NARR = [
    ["How the score is computed", "one window of one channel"],
    ["The reference: repeat yesterday", "the 24-hour seasonal naive needs no training"],
    ["Measure both errors", "mean absolute error over the 96 forecast hours"],
    ["Divide: model error over reference error", "below 1 means the model beats repeating yesterday"],
    ["Do it for every channel", "each ratio is unit-free"],
    ["Combine with the geometric mean", "one score per dataset"],
    ["The metric in one line", ""],
  ];
  Z.mount({
    id: "metric", W, H,
    foot: "Steps 1–4: illustrative hourly series. Steps 5–6: real per-channel ratios of our Study A checkpoint (p = 0.50 run) on the 255 Ibirapuera origins of 2019; their geometric mean is the 0.9265 cell of the comparison tables. Metric definition: report Section “Synthetic generators as forecasting priors”, paragraph Metrics and decision rule.",
    steps: NARR.map(([narr, sub]) => ({ narr, sub, dur: 3600 })),
    paint(ctx, step, p) {
      if (step < 6) chips(ctx, STAGES, step, 8);
      if (step <= 3) stepSeries(ctx, step, p);
      else if (step <= 5) stepChannels(ctx, step, p);
      else stepAdvantages(ctx, p);
    },
  });
})();
