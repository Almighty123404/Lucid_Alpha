/* Lucid Alpha Lab — core: API client, DOM helper, router, charts, gate ledger,
   job tracking and the extension points other modules (agents) plug into.

   Extension points (stable, documented in fastexp/web/README.md):
     Lab.registerView(name, renderFn)      add or replace a #/name route
     Lab.on(event, fn) / Lab.emit(event)    'job:update', 'run:finished', 'route'
     Lab.askAgent({persona, goal, context}) open the Agents view pre-filled
     Lab.api(path, {method, body})          JSON fetch against the local server
*/
(function () {
  "use strict";

  const Lab = (window.Lab = window.Lab || {});
  const views = {};
  const listeners = {};

  // ------------------------------------------------------------------ events
  Lab.on = function (ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); return () => Lab.off(ev, fn); };
  Lab.off = function (ev, fn) { listeners[ev] = (listeners[ev] || []).filter((f) => f !== fn); };
  Lab.emit = function (ev, data) { (listeners[ev] || []).slice().forEach((f) => { try { f(data); } catch (e) { console.error(e); } }); };

  // ------------------------------------------------------------------ api
  Lab.api = async function (path, opts) {
    opts = opts || {};
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.body !== undefined) {
      if (opts.body instanceof FormData) init.body = opts.body;
      else { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
    }
    const res = await fetch(path, init);
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const msg = (data && (data.error || (data.detail && JSON.stringify(data.detail)))) || res.statusText;
      const err = new Error(msg);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  };

  // ------------------------------------------------------------------ dom
  function h(tag, attrs) {
    const el = tag === "frag" ? document.createDocumentFragment() : document.createElement(tag);
    if (attrs && tag !== "frag") {
      for (const k in attrs) {
        const v = attrs[k];
        if (v === undefined || v === null || v === false) continue;
        if (k === "class") el.className = v;
        else if (k === "text") el.textContent = v;
        else if (k === "html") el.innerHTML = v;
        else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
        else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
        else if (v === true) el.setAttribute(k, "");
        else el.setAttribute(k, v);
      }
    }
    for (let i = 2; i < arguments.length; i++) append(el, arguments[i]);
    return el;
  }
  function append(el, c) {
    if (c === null || c === undefined || c === false) return;
    if (Array.isArray(c)) { c.forEach((x) => append(el, x)); return; }
    el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  Lab.h = h;
  Lab.svg = function (tag, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs || {}) if (attrs[k] !== undefined && attrs[k] !== null) el.setAttribute(k, attrs[k]);
    for (let i = 2; i < arguments.length; i++) if (arguments[i]) el.appendChild(arguments[i]);
    return el;
  };

  // ------------------------------------------------------------------ format
  const fmt = (Lab.fmt = {
    n(v, d) {
      if (v === null || v === undefined || v === "" || Number.isNaN(v)) return "–";
      if (typeof v !== "number") return String(v);
      return v.toLocaleString(undefined, { minimumFractionDigits: d === undefined ? 2 : d, maximumFractionDigits: d === undefined ? 2 : d });
    },
    pct(v, d) { return v === null || v === undefined ? "–" : fmt.n(v, d === undefined ? 2 : d) + "%"; },
    signed(v, d) { if (typeof v !== "number") return fmt.n(v, d); return (v > 0 ? "+" : v < 0 ? "−" : "") + fmt.n(Math.abs(v), d); },
    when(iso) {
      if (!iso) return "–";
      const t = typeof iso === "number" ? new Date(iso * 1000) : new Date(iso);
      if (isNaN(t)) return String(iso);
      return t.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    },
    label(key) {
      const map = {
        sharpe: "Sharpe", fitness: "Fitness", turnover_pct: "Turnover", returns_pct: "Returns",
        returns_geo_pct: "Geometric returns", drawdown_pct: "Max drawdown", margin_bps: "Margin",
        weight_concentration_pct: "Weight concentration", cost_drag_pct: "Cost drag",
        returns_net_pct: "Returns after costs", turnover: "Turnover", weight_concentration: "Weight concentration",
        subuniverse_sharpe: "Sub-universe Sharpe", self_correlation: "Self-correlation",
      };
      return map[key] || key.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
    },
    unit(key) {
      if (/_pct$/.test(key)) return "%";
      if (/_bps$/.test(key)) return " bps";
      return "";
    },
    metric(key, v) {
      if (typeof v !== "number") return fmt.n(v);
      return fmt.n(v, 2) + fmt.unit(key);
    },
  });

  Lab.status = function (s) { return h("span", { class: "status " + (s || ""), text: titleCase(s || "unknown") }); };
  function titleCase(s) { return s.charAt(0) + s.slice(1).toLowerCase(); }

  Lab.empty = function (title, body, action) {
    return h("div", { class: "empty" }, h("h3", { text: title }), body ? h("p", { html: body }) : null, action || null);
  };
  Lab.errorBox = function (err) {
    return h("div", { class: "notice", role: "alert" }, "Couldn't load this view: " + (err && err.message ? err.message : err) + ". Check that ", h("code", { text: "python -m fastexp.server" }), " is running, then reload.");
  };

  // ------------------------------------------------------------------ router
  Lab.registerView = function (name, fn) { views[name] = fn; };
  Lab.go = function (hash) { if (location.hash === hash) render(); else location.hash = hash; };
  Lab.route = function () {
    const raw = location.hash.replace(/^#\/?/, "") || "studio";
    const [path, query] = raw.split("?");
    const parts = path.split("/").filter(Boolean);
    const params = Object.fromEntries(new URLSearchParams(query || ""));
    return { name: parts[0] || "studio", args: parts.slice(1), params };
  };

  let renderToken = 0;
  async function render() {
    const r = Lab.route();
    const view = document.getElementById("view");
    const token = ++renderToken;
    document.querySelectorAll(".nav-group a").forEach((a) => {
      const target = a.getAttribute("href").replace(/^#\//, "");
      if (target === r.name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    document.getElementById("nav").classList.remove("open");
    Lab.emit("route", r);
    const fn = views[r.name] || views.notfound;
    view.innerHTML = "";
    try {
      const out = await fn(r, view);
      if (token !== renderToken) return;
      if (out) { view.innerHTML = ""; view.appendChild(out); }
    } catch (e) {
      console.error(e);
      if (token === renderToken) { view.innerHTML = ""; view.appendChild(Lab.errorBox(e)); }
    }
    if (token === renderToken) document.getElementById("main").focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  Lab.render = render;

  Lab.pageHead = function (title, lede, actions) {
    document.title = title + " – Lucid Alpha Web Studio";
    return h("header", { class: "page-head" },
      h("div", null, h("h1", { text: title }), lede ? h("p", { html: lede }) : null),
      actions ? h("div", { class: "head-actions" }, actions) : null);
  };

  // ------------------------------------------------------------------ tooltip
  const tip = () => document.getElementById("tip");
  Lab.showTip = function (container, x, y, html) {
    const t = tip();
    const box = container.getBoundingClientRect();
    t.innerHTML = html;
    t.classList.remove("hidden");
    t.style.left = box.left + window.scrollX + x + "px";
    t.style.top = box.top + window.scrollY + y + "px";
  };
  Lab.hideTip = function () { tip().classList.add("hidden"); };

  // ------------------------------------------------------------------ charts
  const C = (Lab.colors = { s1: "#1F45C8", s2: "#D2691E", s3: "#17734A", neg: "#B42318", ink: "#17212A", grey: "#7B878F" });

  function niceTicks(lo, hi, n) {
    if (!(hi > lo)) { hi = lo + 1; }
    const span = hi - lo;
    const step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
    const err = (n * step0) / span;
    const step = step0 * (err <= 0.15 ? 10 : err <= 0.35 ? 5 : err <= 0.75 ? 2 : 1);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  function tableView(headers, rows) {
    return h("details", { class: "table-view" }, h("summary", { text: "Show as table" }),
      h("div", { class: "table-wrap" }, h("table", null,
        h("thead", null, h("tr", null, headers.map((x, i) => h("th", { class: i ? "num" : "", text: x })))),
        h("tbody", null, rows.map((r) => h("tr", null, r.map((c, i) => h("td", { class: i ? "num" : "", text: c }))))))));
  }

  /* Line chart. opts: {x: [labels], series: [{name, values, color}], yFormat, height,
     refs: [{y, label}], area: bool}. Crosshair + tooltip; table view; legend for >=2. */
  Lab.lineChart = function (opts) {
    const W = opts.width || 760, H = opts.height || 240, m = { t: 14, r: 16, b: 26, l: 52 };
    const x = opts.x || [];
    const S = opts.series.filter((s) => s.values && s.values.length);
    const wrap = h("div", { class: "chart" });
    if (!x.length || !S.length) { wrap.appendChild(h("p", { class: "muted small", text: "No data in this series." })); return wrap; }
    if (S.length > 1) wrap.appendChild(h("div", { class: "legend" }, S.map((s) => h("span", null, h("i", { style: { background: s.color } }), s.name))));
    let lo = Infinity, hi = -Infinity;
    S.forEach((s) => s.values.forEach((v) => { if (typeof v === "number") { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
    (opts.refs || []).forEach((r) => { lo = Math.min(lo, r.y); hi = Math.max(hi, r.y); });
    if (opts.zero !== false) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const pad = (hi - lo) * 0.06 || 1; lo -= pad; hi += pad;
    const ticks = niceTicks(lo, hi, 5);
    lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
    const X = (i) => m.l + (i / Math.max(x.length - 1, 1)) * (W - m.l - m.r);
    const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const yf = opts.yFormat || ((v) => fmt.n(v, 1));
    const svg = Lab.svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "Line chart" });
    const grid = Lab.svg("g", { class: "grid" });
    const axis = Lab.svg("g", { class: "axis" });
    ticks.forEach((t) => {
      grid.appendChild(Lab.svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
      const tx = Lab.svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }); tx.textContent = yf(t); axis.appendChild(tx);
    });
    // x ticks: first of each year if dates, else ~6 evenly spaced
    const isDate = typeof x[0] === "string" && /^\d{4}-\d{2}/.test(x[0]);
    let xt = [];
    if (isDate) { let prev = ""; x.forEach((d, i) => { const yr = d.slice(0, 4); if (yr !== prev) { xt.push(i); prev = yr; } }); }
    else { const k = Math.max(1, Math.round(x.length / 6)); for (let i = 0; i < x.length; i += k) xt.push(i); }
    xt.forEach((i) => { const tx = Lab.svg("text", { x: X(i), y: H - 6, "text-anchor": i === 0 ? "start" : "middle" }); tx.textContent = isDate ? x[i].slice(0, 4) : x[i]; axis.appendChild(tx); });
    svg.appendChild(grid);
    if (lo < 0 && hi > 0) svg.appendChild(Lab.svg("line", { class: "zero", x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0) }));
    (opts.refs || []).forEach((r) => {
      svg.appendChild(Lab.svg("line", { class: "ref", x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y) }));
      const t = Lab.svg("text", { x: W - m.r, y: Y(r.y) - 5, "text-anchor": "end", fill: "#4F5C65", "font-size": 11 }); t.textContent = r.label; svg.appendChild(t);
    });
    S.forEach((s) => {
      let d = "", pen = false;
      s.values.forEach((v, i) => { if (typeof v !== "number") { pen = false; return; } d += (pen ? "L" : "M") + X(i).toFixed(1) + " " + Y(v).toFixed(1); pen = true; });
      if (opts.area && S.length === 1) {
        const a = d + `L${X(s.values.length - 1)} ${Y(Math.max(lo, Math.min(0, hi)))}L${X(0)} ${Y(Math.max(lo, Math.min(0, hi)))}Z`;
        svg.appendChild(Lab.svg("path", { d: a, fill: s.color, opacity: 0.1 }));
      }
      svg.appendChild(Lab.svg("path", { class: "line", d, stroke: s.color }));
    });
    svg.appendChild(axis);
    const hair = Lab.svg("line", { class: "hair", y1: m.t, y2: H - m.b, visibility: "hidden" });
    const dots = S.map((s) => Lab.svg("circle", { class: "dot", r: 4.5, fill: s.color, visibility: "hidden" }));
    svg.appendChild(hair); dots.forEach((d) => svg.appendChild(d));
    const hit = Lab.svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
    svg.appendChild(hit);
    function move(ev) {
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const i = Math.max(0, Math.min(x.length - 1, Math.round(((px - m.l) / (W - m.l - m.r)) * (x.length - 1))));
      hair.setAttribute("x1", X(i)); hair.setAttribute("x2", X(i)); hair.setAttribute("visibility", "visible");
      let html = `<div><b>${x[i]}</b></div>`;
      S.forEach((s, k) => {
        const v = s.values[i];
        if (typeof v === "number") { dots[k].setAttribute("cx", X(i)); dots[k].setAttribute("cy", Y(v)); dots[k].setAttribute("visibility", "visible"); }
        html += `<div><span class="k" style="background:${s.color}"></span>${s.name}: ${typeof v === "number" ? yf(v) : "–"}</div>`;
      });
      const sx = (X(i) / W) * r.width;
      Lab.showTip(wrap, sx, ((m.t + 10) / H) * r.height, html);
    }
    function leave() { hair.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); Lab.hideTip(); }
    hit.addEventListener("pointermove", move); hit.addEventListener("pointerleave", leave);
    wrap.appendChild(svg);
    if (opts.table !== false) {
      const step = Math.max(1, Math.floor(x.length / 60));
      const rows = []; for (let i = 0; i < x.length; i += step) rows.push([x[i]].concat(S.map((s) => (typeof s.values[i] === "number" ? yf(s.values[i]) : "–"))));
      wrap.appendChild(tableView(["Date"].concat(S.map((s) => s.name)), rows));
    }
    return wrap;
  };

  /* Column chart with a zero baseline; negative bars take the second colour.
     opts: {labels, values, yFormat, refs:[{y,label}], posColor, negColor} */
  Lab.columnChart = function (opts) {
    const W = opts.width || 760, H = opts.height || 200, m = { t: 18, r: 16, b: 26, l: 52 };
    const L = opts.labels, V = opts.values;
    const wrap = h("div", { class: "chart" });
    if (!L || !L.length) { wrap.appendChild(h("p", { class: "muted small", text: "No data." })); return wrap; }
    let lo = Math.min(0, ...V.filter((v) => typeof v === "number")), hi = Math.max(0, ...V.filter((v) => typeof v === "number"));
    (opts.refs || []).forEach((r) => { lo = Math.min(lo, r.y); hi = Math.max(hi, r.y); });
    const ticks = niceTicks(lo, hi * 1.08 || 1, 4); lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
    const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const band = (W - m.l - m.r) / L.length, bw = Math.min(24, band * 0.6);
    const yf = opts.yFormat || ((v) => fmt.n(v, 2));
    const svg = Lab.svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "Column chart" });
    const g = Lab.svg("g", { class: "grid" }), ax = Lab.svg("g", { class: "axis" });
    ticks.forEach((t) => { g.appendChild(Lab.svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) })); const tx = Lab.svg("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end" }); tx.textContent = yf(t); ax.appendChild(tx); });
    svg.appendChild(g);
    svg.appendChild(Lab.svg("line", { class: "zero", x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0) }));
    (opts.refs || []).forEach((r) => {
      svg.appendChild(Lab.svg("line", { class: "ref", x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y) }));
      const t = Lab.svg("text", { x: W - m.r, y: Y(r.y) - 5, "text-anchor": "end", fill: "#4F5C65", "font-size": 11 }); t.textContent = r.label; svg.appendChild(t);
    });
    L.forEach((lab, i) => {
      const v = V[i]; const cx = m.l + band * (i + 0.5);
      const tx = Lab.svg("text", { x: cx, y: H - 6, "text-anchor": "middle" }); tx.textContent = lab; ax.appendChild(tx);
      if (typeof v !== "number") return;
      const y0 = Y(0), y1 = Y(v), top = Math.min(y0, y1), hgt = Math.max(1, Math.abs(y1 - y0)), r = Math.min(4, hgt);
      const col = v >= 0 ? (opts.posColor || C.s1) : (opts.negColor || C.neg);
      // rounded data-end, square at the baseline
      const x0 = cx - bw / 2, x1 = cx + bw / 2;
      const d = v >= 0
        ? `M${x0} ${y0}V${top + r}Q${x0} ${top} ${x0 + r} ${top}H${x1 - r}Q${x1} ${top} ${x1} ${top + r}V${y0}Z`
        : `M${x0} ${y0}V${y1 - r}Q${x0} ${y1} ${x0 + r} ${y1}H${x1 - r}Q${x1} ${y1} ${x1} ${y1 - r}V${y0}Z`;
      const bar = Lab.svg("path", { d, fill: col });
      svg.appendChild(bar);
      const lbl = Lab.svg("text", { x: cx, y: v >= 0 ? top - 5 : y1 + 13, "text-anchor": "middle", fill: "#17212A", "font-size": 11.5, "font-weight": 600 }); lbl.textContent = yf(v); svg.appendChild(lbl);
      const hit = Lab.svg("rect", { x: cx - band / 2, y: m.t, width: band, height: H - m.t - m.b, fill: "transparent" });
      hit.addEventListener("pointermove", () => { const rr = svg.getBoundingClientRect(); Lab.showTip(wrap, (cx / W) * rr.width, (top / H) * rr.height, `<b>${lab}</b><br>${opts.name || "Value"}: ${yf(v)}`); });
      hit.addEventListener("pointerleave", Lab.hideTip);
      svg.appendChild(hit);
    });
    svg.appendChild(ax);
    wrap.appendChild(svg);
    wrap.appendChild(tableView(["Label", opts.name || "Value"], L.map((l, i) => [l, yf(V[i])])));
    return wrap;
  };

  /* Scatter of predicted vs real with the y = x reference. */
  Lab.scatter = function (opts) {
    const W = 420, H = 300, m = { t: 14, r: 16, b: 36, l: 52 };
    const P = opts.points.filter((p) => typeof p.x === "number" && typeof p.y === "number");
    const wrap = h("div", { class: "chart" });
    if (!P.length) { wrap.appendChild(h("p", { class: "muted small", text: "No paired records for this metric yet." })); return wrap; }
    let lo = Math.min(...P.map((p) => Math.min(p.x, p.y)), 0), hi = Math.max(...P.map((p) => Math.max(p.x, p.y)));
    const t = niceTicks(lo, hi, 5); lo = Math.min(lo, t[0]); hi = Math.max(hi, t[t.length - 1]);
    const X = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r), Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const svg = Lab.svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "Scatter" });
    const g = Lab.svg("g", { class: "grid" }), ax = Lab.svg("g", { class: "axis" });
    t.forEach((v) => {
      g.appendChild(Lab.svg("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }));
      const a = Lab.svg("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }); a.textContent = fmt.n(v, 1); ax.appendChild(a);
      const b = Lab.svg("text", { x: X(v), y: H - 20, "text-anchor": "middle" }); b.textContent = fmt.n(v, 1); ax.appendChild(b);
    });
    const xl = Lab.svg("text", { x: (W + m.l) / 2, y: H - 3, "text-anchor": "middle" }); xl.textContent = opts.xLabel || "Simulator"; ax.appendChild(xl);
    svg.appendChild(g);
    svg.appendChild(Lab.svg("line", { class: "ref", x1: X(lo), y1: Y(lo), x2: X(hi), y2: Y(hi) }));
    const rl = Lab.svg("text", { x: X(hi) - 4, y: Y(hi) + 14, "text-anchor": "end", fill: "#4F5C65", "font-size": 11 }); rl.textContent = "Sim = real"; svg.appendChild(rl);
    svg.appendChild(ax);
    P.forEach((p) => {
      const c = Lab.svg("circle", { class: "dot", cx: X(p.x), cy: Y(p.y), r: 5.5, fill: C.s1 });
      c.addEventListener("pointermove", () => { const r = svg.getBoundingClientRect(); Lab.showTip(wrap, (X(p.x) / W) * r.width, (Y(p.y) / H) * r.height, `<b>${p.label || ""}</b><br>Simulator ${fmt.n(p.x)}, real ${fmt.n(p.y)}`); });
      c.addEventListener("pointerleave", Lab.hideTip);
      svg.appendChild(c);
    });
    wrap.appendChild(svg);
    wrap.appendChild(tableView(["Record", "Simulator", "Real"], P.map((p) => [p.label || "", fmt.n(p.x), fmt.n(p.y)])));
    return wrap;
  };

  // ------------------------------------------------------------------ gate ledger
  const GATE_ORDER = ["sharpe", "fitness", "turnover", "weight_concentration", "subuniverse_sharpe", "self_correlation"];
  const GATE_COPY = {
    sharpe: "Annualised Sharpe of daily PnL",
    fitness: "Sharpe × √(|returns| / max(turnover, 12.5%))",
    turnover: "Mean gross traded weight per day",
    weight_concentration: "Largest single-name weight",
    subuniverse_sharpe: "Sharpe on the liquid sub-universe",
    self_correlation: "Max |corr| with reference alphas, 4Y",
  };
  function firstNum(s) { const m = String(s || "").match(/-?\d+(\.\d+)?/g); return m ? m.map(Number) : []; }

  function gateGeometry(key, g) {
    const v = typeof g.value === "number" ? g.value : 0;
    const nums = firstNum(g.requirement);
    const op = (String(g.requirement || "").trim().match(/^(<=|>=|<|>)/) || [""])[0];
    let lo = 0, hi, thr = nums[0], band = null, thrLabel = (op ? op + " " : "") + (nums[0] !== undefined ? nums[0] : "");
    if (key === "turnover") { band = [nums[0] || 1, nums[1] || 70]; hi = Math.max(100, v * 1.1); thr = null; thrLabel = null; }
    else if (key === "weight_concentration") { hi = Math.max(20, v * 1.2); }
    else if (key === "self_correlation") { hi = 1; }
    else { hi = Math.max((thr || 1) * 2, v * 1.15, 0.5); lo = Math.min(0, v * 1.15); }
    return { v, lo, hi, thr, band, thrLabel };
  }

  /* gates: {name: {value, requirement, pass}}; opts: {pending, verdict, compact} */
  Lab.gateLedger = function (gates, opts) {
    opts = opts || {};
    const keys = GATE_ORDER.filter((k) => gates && gates[k]).concat(Object.keys(gates || {}).filter((k) => !GATE_ORDER.includes(k)));
    const list = h("div", { class: "ledger", role: "list", "aria-label": "Promotion gates" });
    const names = keys.length ? keys : GATE_ORDER;
    names.forEach((k) => {
      const g = (gates && gates[k]) || null;
      const state = !g ? "pending" : g.pass ? "pass" : "fail";
      const row = h("div", { class: "gate " + state, role: "listitem" });
      row.appendChild(h("div", { class: "gate-name" }, fmt.label(k), h("small", { text: GATE_COPY[k] || "" })));
      const track = h("div", { class: "gate-track", "aria-hidden": "true" });
      track.appendChild(h("div", { class: "gate-rail" }));
      if (g) {
        const geo = gateGeometry(k, g);
        const pos = (x) => (100 * (Math.max(geo.lo, Math.min(geo.hi, x)) - geo.lo) / (geo.hi - geo.lo)).toFixed(2) + "%";
        if (geo.band) track.appendChild(h("div", { class: "gate-band", style: { left: pos(geo.band[0]), width: `calc(${pos(geo.band[1])} - ${pos(geo.band[0])})` } }));
        if (geo.thr !== null && geo.thr !== undefined) track.appendChild(h("div", { class: "gate-thresh", style: { left: pos(geo.thr) } }, h("span", { text: "need " + geo.thrLabel, title: g.requirement })));
        if (geo.band) track.appendChild(h("div", { class: "gate-thresh", style: { left: pos(geo.band[0]), borderLeftStyle: "solid", borderColor: "transparent" } }, h("span", { text: "pass band " + g.requirement, title: g.requirement })));
        const marker = h("div", { class: "gate-marker", style: { left: opts.animate ? pos(geo.lo) : pos(geo.v) } });
        track.appendChild(marker);
        track.appendChild(h("div", { class: "gate-val", style: { left: pos(geo.v) }, text: fmt.n(g.value, k === "turnover" || k === "weight_concentration" ? 1 : 2) + (k === "turnover" || k === "weight_concentration" ? "%" : "") }));
        if (opts.animate) requestAnimationFrame(() => requestAnimationFrame(() => { marker.style.left = pos(geo.v); }));
      } else {
        track.appendChild(h("div", { class: "gate-val faint", style: { left: "0", transform: "none" }, text: "waiting for a run" }));
      }
      row.appendChild(track);
      row.appendChild(h("div", { class: "gate-out" }, g ? Lab.status(g.pass ? "PASS" : "FAIL") : h("span", { class: "faint small", text: "–" })));
      list.appendChild(row);
    });
    if (opts.verdict) {
      const n = keys.filter((k) => gates[k].pass).length;
      list.appendChild(h("div", { class: "ledger-verdict" }, Lab.status(opts.verdict), h("strong", { text: `${n} of ${keys.length} gates passed` }),
        opts.verdict === "BLOCKED" ? h("span", { class: "muted small", text: "Gates passed but promotion controls blocked it." }) : null));
    }
    return list;
  };

  // ------------------------------------------------------------------ jobs
  const jobs = (Lab.jobs = {});
  Lab.watchJob = function (jobId, meta) {
    const job = jobs[jobId] = Object.assign(jobs[jobId] || { id: jobId, logs: [], status: "QUEUED", run_ids: [] }, meta || {});
    if (job.ws) return job;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    let ws;
    try { ws = new WebSocket(`${proto}://${location.host}/api/v1/ws/logs/${jobId}`); } catch (e) { pollJob(job); return job; }
    job.ws = ws;
    if (job.status === "QUEUED") job.status = "RUNNING";
    ws.onmessage = (m) => {
      const e = JSON.parse(m.data);
      if (e.level === "PING") return;
      if (e.done) {
        job.status = e.status; job.run_ids = e.run_ids || [];
        Lab.emit("job:update", job);
        Lab.emit("job:finished", job);
        (job.run_ids || []).forEach((r) => Lab.emit("run:finished", { run_id: r, job }));
        return;
      }
      job.logs.push(e);
      Lab.emit("job:update", job);
    };
    ws.onerror = () => pollJob(job);
    ws.onclose = () => { job.ws = null; if (!["PASS", "FAIL", "BLOCKED", "ERROR", "STOPPED", "DONE"].includes(job.status)) pollJob(job); };
    Lab.emit("job:update", job);
    return job;
  };
  async function pollJob(job) {
    if (job.polling) return; job.polling = true;
    for (let i = 0; i < 900; i++) {
      try {
        const s = await Lab.api(`/api/v1/jobs/${job.id}`);
        job.status = s.status; job.run_ids = s.run_ids || [];
        Lab.emit("job:update", job);
        if (["PASS", "FAIL", "BLOCKED", "ERROR", "STOPPED", "DONE"].includes(s.status)) { Lab.emit("job:finished", job); (job.run_ids || []).forEach((r) => Lab.emit("run:finished", { run_id: r, job })); break; }
      } catch (e) { break; }
      await new Promise((r) => setTimeout(r, 2000));
    }
    job.polling = false;
  }
  Lab.stopJob = (id) => Lab.api("/api/v1/runs/stop", { method: "POST", body: { job_id: id } });

  /* A live console bound to one job; re-renders as logs arrive. */
  Lab.consoleFor = function (job) {
    const pre = h("pre", { class: "console", "aria-live": "polite" });
    function paint() {
      pre.innerHTML = "";
      if (!job || !job.logs.length) { pre.appendChild(h("span", { class: "faint", text: job ? "Starting…" : "Output from a run appears here as it happens." })); return; }
      job.logs.slice(-400).forEach((e) => {
        let cls = "l-" + e.level;
        if (/\|\s*PASS\b|DECISION : PASS/.test(e.text)) cls = "l-PASS";
        else if (/\|\s*FAIL\b|DECISION : BLOCKED/.test(e.text)) cls = "l-FAIL";
        pre.appendChild(h("span", { class: cls, text: e.text + "\n" }));
      });
      pre.scrollTop = pre.scrollHeight;
    }
    paint();
    const off = Lab.on("job:update", (j) => { if (job && j.id === job.id) paint(); if (!document.body.contains(pre)) off(); });
    return pre;
  };

  // ------------------------------------------------------------------ agent hook
  Lab.pendingAgentRequest = null;
  Lab.askAgent = function (req) {
    Lab.pendingAgentRequest = req || {};
    Lab.go("#/agents");
  };

  // ------------------------------------------------------------------ shell
  async function refreshCounts() {
    const conn = document.getElementById("conn");
    try {
      const o = await Lab.api("/api/v1/lab/overview");
      conn.className = "conn ok"; conn.textContent = "Local server connected";
      document.getElementById("versions").textContent = `Gate version ${o.gate_version}, config ${o.config_version}`;
      const set = (k, v) => { const el = document.querySelector(`[data-count="${k}"]`); if (el) el.textContent = v ? v : ""; };
      set("runs", o.runs); set("rounds", o.competition_rounds); set("trials", o.trials); set("calib", o.calibration_records); set("risks", o.open_risks);
      Lab.overview = o;
    } catch (e) {
      conn.className = "conn bad"; conn.textContent = "Server not reachable";
    }
  }
  Lab.refreshCounts = refreshCounts;

  Lab.start = function () {
    window.addEventListener("hashchange", render);
    document.getElementById("nav-toggle").addEventListener("click", (e) => {
      const nav = document.getElementById("nav"); const open = nav.classList.toggle("open");
      e.currentTarget.setAttribute("aria-expanded", String(open));
    });
    Lab.on("job:finished", refreshCounts);
    refreshCounts();
    render();
  };
})();
