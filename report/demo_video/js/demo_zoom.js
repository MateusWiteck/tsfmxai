/* Zoom between overview slides and their detail slides (▶ = zoom).
 *
 *   problemas ▶ lmc → falta ▶ problemas-volta ▶ xai           (motivation and the two research gaps)
 *   pipe-base ▶ multivariado ▶ pipe-base-volta ▶ arvore → explosao ▶ pipe-estab ▶ estabilidade ▶ pipe-gerar → pipe-sup
 *   ▶ canonica ▶ pipe-teacher ▶ teacher                    (pipeline: overview, then one box at a time)
 * Going backwards plays the same zooms in reverse. Zoom in: the old slide grows around the panel and
 * fades while the new slide grows out of the panel. Zoom out: the old slide shrinks into the panel while
 * the new slide comes back from the enlarged panel. Deep links and ?static show the slides directly.
 */
(function () {
  if (!window.Reveal || /[?&]static\b/.test(location.search)) return;
  const DUR = 750, EASE = "cubic-bezier(.3,.7,.25,1)";
  // [overview slide, detail slide, panel]: going forward from the overview zooms into the panel; going
  // forward from the detail back to the overview zooms out into it. Each rule also works backwards.
  const LINKS = [
    // motivation → research gaps
    ["problemas", "lmc", "left", "in"], ["problemas-volta", "falta", "left", "out"],
    ["problemas-volta", "xai", "right", "in"],
    // pipeline: overview ↔ one box at a time
    ["pipe-base", "multivariado", "C", "in"], ["pipe-base-volta", "multivariado", "C", "out"],
    ["pipe-base-volta", "arvore", "A", "in"], ["pipe-estab", "explosao", "A", "out"],
    ["pipe-estab", "estabilidade", "B", "in"], ["pipe-gerar", "estabilidade", "B", "out"],
    ["pipe-sup", "canonica", "Q", "in"], ["pipe-canon", "canonica", "Q", "out"],
    ["pipe-teacher", "teacher", "T", "in"],
  ];
  // "in": overview → detail is a zoom in (and detail → overview, going back, a zoom out).
  // "out": detail → overview is a zoom out (and overview → detail, going back, a zoom in).
  const RULES = [];
  LINKS.forEach(([ov, det, panel, dir]) => {
    if (dir === "in") { RULES.push([ov, det, "from", panel, "in"]); RULES.push([det, ov, "to", panel, "out"]); }
    else { RULES.push([det, ov, "to", panel, "out"]); RULES.push([ov, det, "from", panel, "in"]); }
  });


  const content = (sec) => sec.querySelector(".canvas");
  // Rendered px per CSS px of the slide (Reveal scales the whole deck).
  const scaleOf = (el) => el.getBoundingClientRect().width / el.offsetWidth || 1;
  /** Transform (in the element's own px) that maps the element's rect c onto the rect p. */
  const into = (el, c, p) => {
    const k = scaleOf(el), s = p.width / c.width;
    const dx = (p.left + p.width / 2 - (c.left + c.width / 2)) / k, dy = (p.top + p.height / 2 - (c.top + c.height / 2)) / k;
    return `translate(${dx}px, ${dy}px) scale(${s})`;
  };
  /** Transform that enlarges the element so that its sub-rect p fills the element's rect c. */
  const outOf = (el, c, p) => {
    const k = scaleOf(el), s = c.width / p.width;
    const dx = -s * (p.left + p.width / 2 - (c.left + c.width / 2)) / k, dy = -s * (p.top + p.height / 2 - (c.top + c.height / 2)) / k;
    return `translate(${dx}px, ${dy}px) scale(${s})`;
  };

  /** Keep the slide we are leaving on screen, under the new one, for the length of the zoom. */
  const holdVisible = (sec) => {
    const keep = sec.getAttribute("style");
    Object.assign(sec.style, { display: "block", visibility: "visible", opacity: "1", zIndex: "0", pointerEvents: "none" });
    sec.removeAttribute("hidden"); sec.removeAttribute("aria-hidden");
    return () => { if (keep === null) sec.removeAttribute("style"); else sec.setAttribute("style", keep); };
  };

  let running = [];
  const stopAll = () => { running.forEach((f) => f()); running = []; };

  Reveal.on("slidechanged", (e) => {
    stopAll();
    const from = e.previousSlide, to = e.currentSlide;
    if (!from || !to) return;
    const rule = RULES.find(([a, b]) => a === from.id && b === to.id);
    if (!rule) return;
    const [, , holder, side, kind] = rule;
    const restore = holdVisible(from);
    const panelSlide = holder === "from" ? from : to;
    const panel = panelSlide.querySelector(".zsrc." + side);
    const oldC = content(from), newC = content(to);
    if (!panel || !oldC || !newC) { restore(); return; }
    const p = panel.getBoundingClientRect(), co = oldC.getBoundingClientRect(), cn = newC.getBoundingClientRect();
    to.style.zIndex = "1";
    const anims = [];
    if (kind === "in") {
      anims.push(oldC.animate(
        [{ transform: "none", opacity: 1 }, { opacity: 1, offset: 0.45 }, { transform: outOf(oldC, co, p), opacity: 0 }],
        { duration: DUR, easing: EASE, fill: "forwards" }));
      anims.push(newC.animate(
        [{ transform: into(newC, cn, p), opacity: 0 }, { opacity: 0, offset: 0.35 }, { transform: "none", opacity: 1 }],
        { duration: DUR, easing: EASE }));
    } else {
      anims.push(oldC.animate(
        [{ transform: "none", opacity: 1 }, { opacity: 0.9, offset: 0.5 }, { transform: into(oldC, co, p), opacity: 0 }],
        { duration: DUR, easing: EASE, fill: "forwards" }));
      anims.push(newC.animate(
        [{ transform: outOf(newC, cn, p), opacity: 0 }, { opacity: 0.6, offset: 0.4 }, { transform: "none", opacity: 1 }],
        { duration: DUR, easing: EASE }));
    }
    const done = () => { anims.forEach((a) => a.cancel()); restore(); to.style.zIndex = ""; };
    running.push(done);
    anims[1].onfinish = () => { running = running.filter((f) => f !== done); done(); };
  });
})();
