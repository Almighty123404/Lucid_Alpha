/* Lucid Alpha Lab — page views. Each view returns a DOM node (or renders into
   the container it is given). Everything shown is read from the artifacts the
   engine already writes; nothing here recomputes a gate. */
(function () {
  "use strict";
  const { h, fmt } = Lab;
  const C = Lab.colors;

  const DEFAULTS = { dataset: "synthetic", mode: "fast_gate", seed: 11, universe: "TOP3000", neutralization: "INDUSTRY", truncation: 0.1, decay: 4, include_private: false };
  const UNIVERSES = ["TOP3000", "TOP1000", "TOP500", "TOP200"];
  const NEUTRALIZATIONS = ["NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "COUNTRY", "EXCHANGE"];
  const STAGES = [
    ["Parse", "fastexpr"], ["Universe", "liquidity slice"], ["Pasteurize", "NaN handling"], ["Neutralize", "group demean"],
    ["Decay, truncate", "smooth and cap"], ["Delay", "strict lag"], ["Book", "normalise"], ["PnL", "raw, cost, HF"], ["Gates", "frozen v1"],
  ];

  const state = (Lab.state = Lab.state || {
    expr: "rank(ts_zscore(close, 120))",
    params: Object.assign({}, DEFAULTS),
    batch: "",
    activeJob: null,
    lastRun: null,
    sessionJobs: [],
  });

  const sel = (id, options, value, onchange, labels) =>
    h("select", { id, onchange: (e) => onchange(e.target.value) }, options.map((o, i) => h("option", { value: o, selected: String(o) === String(value) ? true : null, text: labels ? labels[i] : o })));

  function field(label, control, hint) { return h("label", { class: "field" }, h("span", { text: label }), control, hint ? h("small", { text: hint }) : null); }

  async function loadOps() {
    if (!Lab._ops) Lab._ops = Lab.api("/api/v1/operators");
    return Lab._ops;
  }

  // ======================================================================
  // Studio
  // ======================================================================
  Lab.registerView("studio", async function () {
    const root = h("div");
    root.appendChild(Lab.pageHead("Studio",
      "Write an alpha expression, choose the simulation settings and run it through the frozen promotion gates. Every run writes the same artifact folder as the command line."));

    // pipeline strip
    const strip = h("div", { class: "pipeline", "aria-label": "Simulation pipeline stages" }, STAGES.map(([a, b]) => h("div", { class: "stage" }, h("b", { text: a }), b)));
    root.appendChild(strip);

    const left = h("div"), right = h("div");
    root.appendChild(h("div", { class: "grid-2" }, left, right));

    // --- editor sheet
    const lint = h("div", { class: "lint", "aria-live": "polite" });
    const editorHost = h("div", { id: "editor" });
    const fallback = h("textarea", { id: "editor-fallback", class: "code hidden", spellcheck: "false", "aria-label": "Alpha expression" });
    const tplRow = h("div", { class: "templates", "aria-label": "Templates" });
    const editorSheet = h("section", { class: "sheet" },
      h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Expression" }), h("p", { text: "Multi-statement scripts work too: a = ts_mean(returns, 20); rank(a)" })),
        h("button", { class: "btn quiet", onclick: () => Lab.go("#/operators"), text: "Operator reference" })),
      tplRow, h("div", { class: "editor-wrap" }, editorHost, fallback), lint);
    left.appendChild(editorSheet);

    Lab.api("/api/v1/templates").then((d) => {
      (d.templates || []).forEach((t) => tplRow.appendChild(h("button", { class: "chip", title: t.desc + "\n" + t.expr, onclick: () => setExpr(t.expr), text: t.name })));
    }).catch(() => {});

    let editor = null;
    function getExpr() { return editor ? editor.getValue() : fallback.value; }
    function setExpr(v) { state.expr = v; if (editor) editor.setValue(v); else fallback.value = v; scheduleLint(); }
    fallback.value = state.expr;
    fallback.addEventListener("input", () => { state.expr = fallback.value; scheduleLint(); });
    mountMonaco(editorHost, fallback, state.expr, (ed) => { editor = ed; ed.onDidChangeModelContent(() => { state.expr = ed.getValue(); scheduleLint(); }); });

    let lintTimer = null, lintOk = false;
    function scheduleLint() { clearTimeout(lintTimer); lintTimer = setTimeout(runLint, 350); }
    async function runLint() {
      const expr = getExpr().trim();
      lint.innerHTML = "";
      strip.children[0].className = "stage";
      if (!expr) { lintOk = false; lint.appendChild(h("span", { class: "faint", text: "Write an expression or pick a template." })); return; }
      try {
        const r = await Lab.api("/api/v1/lab/parse", { method: "POST", body: { expression: expr } });
        if (!r.ok) { lintOk = false; lint.appendChild(h("span", { class: "err", text: r.error })); strip.children[0].className = "stage lit-fail"; return; }
        lintOk = true;
        strip.children[0].className = "stage lit";
        [h("span", { class: "ok", text: "Parses" }),
          h("span", { class: "muted", text: `${r.node_count} nodes` }),
          r.family ? h("span", { class: "muted", text: `family: ${r.family}` }) : null,
          r.fields.length ? h("span", { class: "muted", text: "fields: " + r.fields.join(", ") }) : null,
          r.dimension_issues && r.dimension_issues.length ? h("span", { class: "err", text: "units: " + r.dimension_issues.join("; ") }) : null].forEach((n) => n && lint.appendChild(n));
      } catch (e) { lintOk = true; lint.appendChild(h("span", { class: "faint", text: "Server-side check unavailable; the run will report any parse error." })); }
    }
    runLint();

    // --- settings sheet
    const p = state.params;
    const truncOut = h("output", { class: "muted", text: fmt.n(p.truncation, 2) });
    const privWarn = h("p", { class: "notice small" + (p.include_private ? "" : " hidden"), text: "The raw expression will be written to provenance.json. Only use this for an access-controlled output folder." });
    const settings = h("section", { class: "sheet" },
      h("div", { class: "sheet-head" }, h("h2", { text: "Settings" }), h("button", { class: "btn quiet small", onclick: () => { state.params = Object.assign({}, DEFAULTS); Lab.render(); }, text: "Reset to defaults" })),
      h("div", { class: "form-grid" },
        field("Dataset", sel("p-dataset", ["synthetic", "real"], p.dataset, (v) => (p.dataset = v), ["Synthetic, seeded, 1,000 names", "Real market via yfinance, 200 names"])),
        field("Execution lens", sel("p-mode", ["fast_gate", "high_fidelity"], p.mode, (v) => (p.mode = v), ["Fast Gate (the gate path)", "High-Fidelity (adds cost diagnostics)"]), "High-Fidelity never changes gate outcomes."),
        field("Universe", sel("p-universe", UNIVERSES, p.universe, (v) => (p.universe = v))),
        field("Neutralization", sel("p-neut", NEUTRALIZATIONS, p.neutralization, (v) => (p.neutralization = v))),
        field("Truncation", h("div", null, h("input", { type: "range", min: 0.01, max: 0.25, step: 0.01, value: p.truncation, "aria-label": "Truncation", oninput: (e) => { p.truncation = +e.target.value; truncOut.textContent = fmt.n(p.truncation, 2); } }), truncOut), "Max weight per name before normalisation."),
        field("Decay", h("input", { type: "number", min: 0, step: 1, value: p.decay, oninput: (e) => (p.decay = +e.target.value) }), "Linear decay window in days."),
        field("Seed", h("input", { type: "number", min: 0, step: 1, value: p.seed, oninput: (e) => (p.seed = +e.target.value) }), "Same seed and code give the same panel."),
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: p.include_private ? true : null, onchange: (e) => { p.include_private = e.target.checked; privWarn.classList.toggle("hidden", !p.include_private); } }),
          h("span", null, h("b", { text: "Keep the raw expression" }), h("br"), h("span", { class: "muted small", text: "Off by default: artifacts store only a SHA-256 hash." })))),
      privWarn,
      h("div", { class: "btn-row", style: { marginTop: "14px" } },
        h("button", { class: "btn primary", id: "btn-run", onclick: () => run(), text: "Run simulation" }),
        h("button", { class: "btn", onclick: () => Lab.askAgent({ persona: "optimizer", goal: "Improve this alpha until it passes every gate without loosening any threshold.", context: { expression: getExpr().trim() } }), text: "Ask an agent to improve it" })));
    left.appendChild(settings);

    // --- batch sheet
    const batchArea = h("textarea", { class: "code", rows: 5, spellcheck: "false", placeholder: "rank(ts_zscore(close, 120))\n-ts_zscore(returns, 21)\nrank(volume / ts_mean(volume, 20))", "aria-label": "Batch expressions" });
    batchArea.value = state.batch;
    batchArea.addEventListener("input", () => (state.batch = batchArea.value));
    const fileIn = h("input", { type: "file", accept: ".txt,.jsonl", class: "sr-only", id: "batch-file" });
    const drop = h("div", { class: "dropzone" }, "Drop a .txt file (one expression per line) or a .jsonl file here, or ", h("label", { for: "batch-file", class: "link", style: { color: "var(--cobalt)", cursor: "pointer", textDecoration: "underline" }, text: "choose a file" }), ".", fileIn);
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) uploadBatch(f); });
    fileIn.addEventListener("change", () => { if (fileIn.files[0]) uploadBatch(fileIn.files[0]); });
    left.appendChild(h("section", { class: "sheet" },
      h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Batch" }), h("p", { text: "Each expression gets its own run with the settings above." })),
        h("button", { class: "btn", onclick: () => runBatch(), text: "Run batch" })),
      batchArea, h("div", { style: { marginTop: "10px" } }, drop)));

    // --- right: verdict, jobs, console
    const verdictBox = h("section", { class: "sheet" });
    const jobsBox = h("div", { class: "jobs" });
    const consoleHost = h("div");
    right.append(verdictBox,
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "This session's jobs" })), jobsBox),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Live output" })), consoleHost));

    function paintStrip(job) {
      const kids = Array.from(strip.children);
      if (!job) return;
      const running = !["PASS", "FAIL", "BLOCKED", "ERROR", "STOPPED", "DONE"].includes(job.status);
      kids.forEach((k, i) => {
        if (i === 0) { k.className = "stage lit"; return; }
        if (running) k.className = "stage active";
        else if (job.status === "ERROR" || job.status === "STOPPED") k.className = i === kids.length - 1 ? "stage lit-fail" : "stage";
        else k.className = i === kids.length - 1 ? "stage lit-" + job.status.toLowerCase() : "stage lit";
      });
    }

    async function paintVerdict() {
      verdictBox.innerHTML = "";
      const run = state.lastRun;
      verdictBox.appendChild(h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Gate ledger" }),
        h("p", { text: run ? `Latest run, scored on the ${windowText(run.manifest)}. Each mark sits on its gate's scale; dashed lines are the frozen thresholds.` : "Run an expression to see where it lands against each frozen threshold." })),
        run ? h("a", { class: "btn small", href: `#/runs/${run.run_id}`, text: "Open full run" }) : null));
      if (!run) { verdictBox.appendChild(Lab.gateLedger(null)); return; }
      const un = unevaluated(run.manifest); if (un) verdictBox.appendChild(un);
      verdictBox.appendChild(Lab.gateLedger(run.gates, { verdict: run.manifest.status, animate: run.fresh }));
      run.fresh = false;
      const m = run.summary.metrics || {}, x = run.summary.extra || {};
      verdictBox.appendChild(h("div", { class: "stats", style: { marginTop: "14px" } },
        stat("In-sample returns", fmt.pct(m.returns_pct)), stat("In-sample drawdown", fmt.pct(m.drawdown_pct)), stat("Margin", fmt.n(m.margin_bps, 1) + " bps"),
        stat("Deflated Sharpe", x.dsr !== undefined ? fmt.n(x.dsr, 2) : "–", x.n_trials ? `${x.n_trials} trials logged` : "no lineage yet"),
        stat("Expected-real Sharpe", fmt.n(x.expected_real_sharpe), "after calibration bias")));
      verdictBox.appendChild(h("div", { class: "btn-row", style: { marginTop: "12px" } },
        h("a", { class: "btn small", href: `/reports/${run.run_id}/dashboard.html`, target: "_blank", rel: "noopener", text: "Interactive dashboard" }),
        h("a", { class: "btn small", href: `/reports/${run.run_id}/report.html`, target: "_blank", rel: "noopener", text: "Offline report" }),
        h("button", { class: "btn small", onclick: () => Lab.askAgent({ persona: "auditor", goal: "Audit this run: explain which gates failed, why, and whether the evidence survives the selection controls.", context: { run_id: run.run_id } }), text: "Ask an agent to audit it" })));
    }

    function paintJobs() {
      jobsBox.innerHTML = "";
      if (!state.sessionJobs.length) { jobsBox.appendChild(h("p", { class: "muted small", text: "Nothing queued yet." })); return; }
      state.sessionJobs.slice().reverse().forEach((id) => {
        const j = Lab.jobs[id]; if (!j) return;
        const running = !["PASS", "FAIL", "BLOCKED", "ERROR", "STOPPED", "DONE"].includes(j.status);
        jobsBox.appendChild(h("div", { class: "job" },
          h("div", null, h("b", { text: j.label || j.kind }), " ", Lab.status(j.status), h("div", { class: "job-meta", text: `${j.kind} started ${fmt.when(j.started)}${j.run_ids && j.run_ids.length ? `, ${j.run_ids.length} run${j.run_ids.length > 1 ? "s" : ""}` : ""}` })),
          h("div", { class: "job-actions" },
            h("button", { class: "btn quiet small", onclick: () => { state.activeJob = id; paintConsole(); }, text: "Show output" }),
            running ? h("button", { class: "btn quiet small danger", onclick: () => Lab.stopJob(id), text: "Stop" }) : null,
            (j.run_ids || []).slice(0, 1).map((r) => h("a", { class: "btn quiet small", href: `#/runs/${r}`, text: "Open run" })))));
      });
    }
    function paintConsole() { consoleHost.innerHTML = ""; consoleHost.appendChild(Lab.consoleFor(state.activeJob ? Lab.jobs[state.activeJob] : null)); }

    async function loadRun(runId, fresh) {
      try { const d = await Lab.api(`/api/v1/lab/runs/${runId}`); d.fresh = fresh; state.lastRun = d; paintVerdict(); } catch (e) { /* run dir may be gone */ }
    }

    function track(resp, label, kind) {
      const job = Lab.watchJob(resp.job_id, { label, kind, started: Date.now() / 1000 });
      state.sessionJobs.push(job.id); state.activeJob = job.id;
      paintJobs(); paintConsole(); paintStrip(job);
    }

    async function run() {
      const expr = getExpr().trim();
      if (!expr) { lint.innerHTML = ""; lint.appendChild(h("span", { class: "err", text: "Write an expression first." })); return; }
      try {
        const r = await Lab.api("/api/v1/simulate", { method: "POST", body: Object.assign({ expression: expr }, p) });
        track(r, expr.length > 48 ? expr.slice(0, 46) + "…" : expr, "simulate");
      } catch (e) { lint.innerHTML = ""; lint.appendChild(h("span", { class: "err", text: "Couldn't start the run: " + e.message })); }
    }
    async function runBatch() {
      const exprs = batchArea.value.split("\n").map((s) => s.trim()).filter(Boolean);
      if (!exprs.length) { batchArea.focus(); return; }
      try { const r = await Lab.api("/api/v1/batch", { method: "POST", body: Object.assign({ expressions: exprs }, p) }); track(r, `Batch of ${exprs.length}`, "batch"); }
      catch (e) { alertInline(e); }
    }
    async function uploadBatch(file) {
      const fd = new FormData(); fd.append("file", file);
      Object.entries(p).forEach(([k, v]) => fd.append(k, String(v)));
      try { const r = await Lab.api("/api/v1/batch/upload", { method: "POST", body: fd }); track(r, file.name, "batch"); }
      catch (e) { alertInline(e); }
    }
    function alertInline(e) { consoleHost.innerHTML = ""; consoleHost.appendChild(h("div", { class: "notice", role: "alert", text: "Couldn't start the batch: " + e.message })); }

    const offs = [
      Lab.on("job:update", (j) => { if (state.sessionJobs.includes(j.id)) { paintJobs(); if (j.id === state.activeJob) paintStrip(j); } }),
      Lab.on("job:finished", (j) => { if (j.id === state.activeJob && j.run_ids && j.run_ids.length) loadRun(j.run_ids[j.run_ids.length - 1], true); }),
    ];
    Lab.on("route", function once() { offs.forEach((f) => f()); Lab.off("route", once); });

    paintJobs(); paintConsole(); paintVerdict();
    if (state.activeJob && Lab.jobs[state.activeJob]) paintStrip(Lab.jobs[state.activeJob]);
    return root;
  });

  function stat(label, value, note) { return h("div", { class: "stat" }, h("div", { class: "stat-label", text: label }), h("div", { class: "stat-value", text: value }), note ? h("div", { class: "stat-note", text: note }) : null); }
  Lab.stat = stat;

  function mountMonaco(host, fallback, value, ready) {
    const useFallback = () => { host.classList.add("hidden"); fallback.classList.remove("hidden"); };
    if (!window.MONACO_BASE) return useFallback();
    const boot = () => {
      window.require.config({ paths: { vs: window.MONACO_BASE } });
      window.require(["vs/editor/editor.main"], async () => {
        const monaco = window.monaco;
        if (!Lab._monacoLang) {
          Lab._monacoLang = true;
          monaco.languages.register({ id: "fastexpr" });
          monaco.languages.setMonarchTokensProvider("fastexpr", { tokenizer: { root: [[/[a-z_][a-z0-9_]*(?=\s*\()/, "keyword"], [/[a-zA-Z_][\w]*/, "identifier"], [/\d+(\.\d+)?/, "number"], [/[-+*/^<>=!&|?:]/, "operator"]] } });
          const ops = await loadOps();
          monaco.languages.registerCompletionItemProvider("fastexpr", {
            provideCompletionItems: (model, pos) => {
              const w = model.getWordUntilPosition(pos);
              const range = { startLineNumber: pos.lineNumber, endLineNumber: pos.lineNumber, startColumn: w.startColumn, endColumn: w.endColumn };
              const sugg = (ops.operators || []).map((o) => ({ label: o.name, kind: monaco.languages.CompletionItemKind.Function, detail: o.sig, documentation: o.doc, insertText: o.name, range }));
              (ops.fields || []).concat(ops.vector_fields || [], ops.groups || []).forEach((f) => sugg.push({ label: f, kind: monaco.languages.CompletionItemKind.Field, insertText: f, range }));
              return { suggestions: sugg };
            },
          });
          monaco.languages.registerHoverProvider("fastexpr", {
            provideHover: (model, pos) => {
              const w = model.getWordAtPosition(pos); if (!w) return null;
              const o = (ops.operators || []).find((x) => x.name === w.word);
              return o ? { contents: [{ value: "`" + o.sig + "`" }, { value: o.doc }] } : null;
            },
          });
          monaco.editor.defineTheme("bench", { base: "vs", inherit: true, rules: [{ token: "keyword", foreground: "1F45C8", fontStyle: "bold" }, { token: "number", foreground: "A34E12" }, { token: "operator", foreground: "4F5C65" }], colors: { "editor.background": "#FFFFFF", "editor.lineHighlightBackground": "#F2F5F3" } });
        }
        if (!document.body.contains(host)) return;
        const ed = monaco.editor.create(host, { value, language: "fastexpr", theme: "bench", minimap: { enabled: false }, fontFamily: "IBM Plex Mono, monospace", fontSize: 14, lineNumbers: "off", scrollBeyondLastLine: false, wordWrap: "on", automaticLayout: true, padding: { top: 10 } });
        ready(ed);
      }, useFallback);
    };
    if (window.require && window.require.config) return boot();
    const s = document.createElement("script");
    s.src = window.MONACO_BASE + "/loader.js";
    s.onload = boot; s.onerror = useFallback;
    const t = setTimeout(() => { if (!window.monaco) useFallback(); }, 6000);
    s.addEventListener("load", () => clearTimeout(t));
    document.head.appendChild(s);
    useFallback(); // show the plain editor until Monaco is ready
    const reveal = setInterval(() => { if (host.querySelector(".monaco-editor")) { host.classList.remove("hidden"); fallback.classList.add("hidden"); clearInterval(reveal); } }, 150);
    setTimeout(() => clearInterval(reveal), 8000);
  }

  // ======================================================================
  // Runs
  // ======================================================================
  Lab.registerView("runs", async function (r) {
    if (r.args[0]) return runDetail(r.args[0]);
    const root = h("div");
    const data = await Lab.api("/api/v1/runs");
    const runs = data.runs || [];
    root.appendChild(Lab.pageHead("Runs", "Every artifact folder under <code>reports/runs</code>, newest first. Pick two to compare them.",
      h("a", { class: "btn primary", href: "#/studio", text: "New run" })));
    if (!runs.length) { root.appendChild(Lab.empty("No runs yet", "Runs from the Studio, the SDK and <code>python -m fastexp.cli simulate</code> all land here.", h("a", { class: "btn primary", href: "#/studio", text: "Open the Studio" }))); return root; }
    let filter = "ALL", q = "";
    const chosen = new Set();
    const cmpBtn = h("button", { class: "btn", disabled: true, onclick: () => { const [a, b] = Array.from(chosen); Lab.go(`#/compare?a=${a}&b=${b}`); }, text: "Compare selected" });
    const seg = h("div", { class: "seg", role: "group", "aria-label": "Filter by status" });
    ["ALL", "PASS", "FAIL", "BLOCKED", "ERROR"].forEach((s) => seg.appendChild(h("button", { "aria-pressed": String(s === filter), onclick: (e) => { filter = s; seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); paint(); }, text: s === "ALL" ? "All" : s.charAt(0) + s.slice(1).toLowerCase() })));
    const search = h("input", { type: "search", placeholder: "Filter by run ID or expression hash", style: { maxWidth: "320px" }, oninput: (e) => { q = e.target.value.trim().toLowerCase(); paint(); } });
    const tbody = h("tbody");
    root.appendChild(h("section", { class: "sheet" },
      h("div", { class: "sheet-head" }, h("div", { class: "btn-row" }, seg, search), cmpBtn),
      h("div", { class: "table-wrap" }, h("table", null,
        h("thead", null, h("tr", null, h("th", null, h("span", { class: "sr-only", text: "Select" })), ["Run", "Status", "Lens", "Dataset", "Seed", "Created", "Expression hash"].map((x) => h("th", { text: x })))),
        tbody))));
    function paint() {
      tbody.innerHTML = "";
      runs.filter((x) => (filter === "ALL" || x.status === filter) && (!q || (x.run_id + x.expression_hash).toLowerCase().includes(q))).forEach((x) => {
        const cb = h("input", { type: "checkbox", "aria-label": "Select " + x.run_id, checked: chosen.has(x.run_id) ? true : null, onclick: (e) => e.stopPropagation(), onchange: (e) => {
          if (e.target.checked) { chosen.add(x.run_id); if (chosen.size > 2) { chosen.delete(Array.from(chosen)[0]); paint(); } } else chosen.delete(x.run_id);
          cmpBtn.disabled = chosen.size !== 2;
        } });
        tbody.appendChild(h("tr", { class: "clickable", onclick: () => Lab.go(`#/runs/${x.run_id}`) },
          h("td", null, cb), h("td", null, h("a", { href: `#/runs/${x.run_id}`, onclick: (e) => e.stopPropagation(), text: x.run_id })), h("td", null, Lab.status(x.status)),
          h("td", { text: x.mode === "high_fidelity" ? "High-Fidelity" : "Fast Gate" }), h("td", { class: "code small", text: (x.dataset_id || "").slice(0, 10) }),
          h("td", { class: "num", text: x.seed }), h("td", { text: fmt.when(x.created_at) }),
          h("td", null, h("code", { text: x.expression_hash }), x.private_data ? h("span", { class: "tag", style: { marginLeft: "6px" }, text: "raw kept" }) : null)));
      });
      if (!tbody.children.length) tbody.appendChild(h("tr", null, h("td", { colspan: 8, class: "muted", text: "No runs match this filter." })));
    }
    paint();
    return root;
  });

  async function runDetail(runId) {
    const root = h("div");
    const [d, s] = await Promise.all([Lab.api(`/api/v1/lab/runs/${runId}`), Lab.api(`/api/v1/lab/runs/${runId}/series`)]);
    const man = d.manifest, sum = d.summary, m = sum.metrics || {}, x = sum.extra || {};
    root.appendChild(h("p", { class: "small" }, h("a", { href: "#/runs", text: "Runs" }), " / ", runId));
    root.appendChild(Lab.pageHead(runId,
      `${man.mode === "high_fidelity" ? "High-Fidelity" : "Fast Gate"} lens on dataset <code>${(man.dataset_id || "").slice(0, 12)}</code>, seed ${man.seed}, created ${fmt.when(man.created_at)}.`,
      [Lab.status(man.status),
        h("a", { class: "btn", href: `/reports/${runId}/dashboard.html`, target: "_blank", rel: "noopener", text: "Interactive dashboard" }),
        h("a", { class: "btn", href: `#/compare?a=${runId}`, text: "Compare with another run" }),
        h("button", { class: "btn", onclick: () => Lab.askAgent({ persona: "auditor", goal: "Audit this run: explain which gates failed, why, and whether the evidence survives the selection controls.", context: { run_id: runId } }), text: "Ask an agent to audit it" })]));

    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Promotion gates" }), h("p", { text: "Scored on the " + windowText(man) + "." }))), unevaluated(man), Lab.gateLedger(d.gates, { verdict: man.status, animate: true })),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Headline numbers" }), h("p", { text: "In-sample, the same " + windowText(man) + " the gates use. Full-sample results are in the period and yearly tables below." }))),
        h("div", { class: "stats" },
          Object.keys(m).map((k) => stat(fmt.label(k), fmt.metric(k, m[k])))),
        h("div", { class: "stats", style: { marginTop: "12px" } },
          stat("Deflated Sharpe", x.dsr !== undefined ? fmt.n(x.dsr) : "–", x.n_trials ? `${x.n_trials} trials in lineage` : "no trial lineage"),
          stat("Expected-real Sharpe", fmt.n(x.expected_real_sharpe), "calibration-adjusted"),
          stat("Expected-real fitness", fmt.n(x.expected_real_fitness)),
          stat("Expected-real turnover", fmt.pct(x.expected_real_turnover, 1))))));

    // Equity
    const eq = s.equity || {};
    const eqSeries = [{ name: "Raw PnL", values: eq.raw_equity, color: C.s1 }, { name: "After linear costs", values: eq.cost_equity, color: C.s2 }];
    Object.keys(eq).filter((k) => /equity/.test(k) && !["raw_equity", "cost_equity"].includes(k)).forEach((k) => eqSeries.push({ name: fmt.label(k), values: eq[k], color: C.s3 }));
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Cumulative PnL" }), h("p", { text: `Full sample, as a fraction of invested book (book / 2). Gates only see the ${windowText(man)}. The cost line is a reporting lens; it never feeds a gate.` }))),
      Lab.lineChart({ x: eq.date, series: eqSeries, yFormat: (v) => fmt.n(v * 100, 1) + "%", label: "Cumulative PnL" })));

    const dd = s.drawdown || {}, ex = s.exposures || {};
    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Drawdown" })),
        Lab.lineChart({ x: eq.date, series: [{ name: "Drawdown", values: drawdownPoints(eq.raw_equity), color: C.neg }], area: true, yFormat: (v) => fmt.n(v, 1) + " pts", height: 220, width: 480, label: "Drawdown" }),
        h("p", { class: "muted small", text: "Distance below the running peak of cumulative raw PnL, in percentage points of invested book." })),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Exposure" })),
        Lab.lineChart({ x: ex.date, series: [{ name: "Long", values: ex.long, color: C.s1 }, { name: "Short", values: ex.short, color: C.s2 }, { name: "Net", values: ex.net, color: C.ink }], yFormat: (v) => fmt.n(v, 2), height: 220, width: 480, label: "Exposure" }),
        h("p", { class: "muted small", text: `Fraction of book. ${fmt.n(lastNum(ex.active_names), 0)} active names on the last day; peak single-name weight ${fmt.pct(m.weight_concentration_pct)}.` }))));

    const yearly = sum.yearly || [];
    const periods = sum.periods || {};
    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Sharpe by year" }), h("p", { text: "Dashed line is the 1.25 Sharpe gate." }))),
        Lab.columnChart({ labels: yearly.map((y) => String(y.year)), values: yearly.map((y) => y.sharpe), refs: [{ y: 1.25, label: "Gate 1.25" }], name: "Sharpe", width: 480 }),
        yearly.some((y) => y.thin_coverage) ? h("p", { class: "notice small", text: "Some years have thin long/short coverage relative to the universe." }) : null),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "In-sample, test and out-of-sample" }), h("p", { text: "The same alpha scored on each period slice." }))),
        h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Period", "Sharpe", "Fitness", "Turnover", "Returns", "Days"].map((t, i) => h("th", { class: i ? "num" : "", text: t })))),
          h("tbody", null, Object.entries(periods).map(([k, v]) => h("tr", null, h("td", { text: k }), h("td", { class: "num", text: fmt.n(v.sharpe) }), h("td", { class: "num", text: fmt.n(v.fitness) }), h("td", { class: "num", text: fmt.pct(v.turnover_pct, 1) }), h("td", { class: "num", text: fmt.pct(v.returns_pct, 1) }), h("td", { class: "num", text: v.n_days })))))),
        h("div", { class: "table-wrap", style: { marginTop: "14px" } }, h("table", null, h("thead", null, h("tr", null, ["Year", "Sharpe", "Fitness", "Turnover", "Returns", "Long / short names"].map((t, i) => h("th", { class: i ? "num" : "", text: t })))),
          h("tbody", null, yearly.map((y) => h("tr", null, h("td", { text: y.year }), h("td", { class: "num", text: fmt.n(y.sharpe) }), h("td", { class: "num", text: fmt.n(y.fitness) }), h("td", { class: "num", text: fmt.pct(y.turnover_pct, 1) }), h("td", { class: "num", text: fmt.pct(y.returns_pct, 1) }), h("td", { class: "num", title: `Minimum ${y.min_long} long, ${y.min_short} short`, text: `${fmt.n(y.mean_long, 0)} / ${fmt.n(y.mean_short, 0)}` })))))))));

    // Risk + HF
    const risk = sum.risk, hf = sum.high_fidelity;
    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Risk lens" }), h("p", { text: "Diagnostic only. Daily loss as a fraction of book." }))),
        risk ? riskTable(risk) : h("p", { class: "muted", text: "This run has no risk block." })),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "High-Fidelity execution" }), h("p", { text: "Spread, impact, participation and borrow. Diagnostic only." }))),
        hf ? h("div", { class: "stats" }, Object.entries(hf).map(([k, v]) => stat(fmt.label(k), fmt.metric(k, v))))
          : h("p", { class: "muted", html: "Run with the High-Fidelity lens to see fills, cost and capacity diagnostics." }))));

    // Provenance + audit
    const a = d.audit;
    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Provenance" })),
        h("dl", { class: "kv" },
          kv("Git commit", h("code", { text: (man.git_sha || "").slice(0, 12) })), kv("Dataset ID", h("code", { text: man.dataset_id })),
          kv("Expression hash", h("code", { text: man.expression_hash })),
          kv("Expression", d.provenance.expression ? h("code", { class: "expr", text: d.provenance.expression }) : h("span", { class: "muted", text: "Redacted. Only the hash is stored." })),
          kv("Settings", h("code", { text: Object.entries(d.provenance.settings || man.settings || {}).map(([k, v]) => `${k}=${v}`).join("  ") })),
          kv("Engine", d.provenance.engine_version || "–"))),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Artifact audit" }), Lab.status(a.verdict)),
        h("dl", { class: "kv" },
          kv("Required files", `${a.files_present} of ${a.files_required} present`), a.missing.length ? kv("Missing", a.missing.join(", ")) : null,
          kv("Manifest schema", a.manifest_ok ? "Valid" : a.manifest_error), kv("Privacy", a.private ? "Raw expression kept on request" : "Hash only"),
          kv("Leak check", a.leak ? "Raw expression found in a public artifact" : "No leak")),
        h("h3", { class: "small", style: { margin: "14px 0 6px" }, text: "Files" }),
        h("div", { class: "field-cloud" }, d.files.map((f) => h("a", { href: `/reports/${runId}/${f}`, target: "_blank", rel: "noopener" }, h("code", { text: f })))))));
    return root;
  }
  function drawdownPoints(eq) {
    let peak = -Infinity;
    return (eq || []).map((v) => { if (typeof v !== "number") return null; peak = Math.max(peak, v); return (v - peak) * 100; });
  }
  function lastNum(a) { for (let i = (a || []).length - 1; i >= 0; i--) if (typeof a[i] === "number") return a[i]; return null; }
  function windowText(man) {
    const g = man && man.gate_window;
    return g ? `${g.period} window, ${g.start} to ${g.end} (${g.n_days} days)` : "the gate window";
  }
  Lab.windowText = windowText;
  function unevaluated(man) {
    const u = (man && man.unevaluated_gates) || [];
    return u.length ? h("p", { class: "notice small", text: "Not evaluated for this run: " + u.map(fmt.label).join(", ") + ". Treat the verdict as provisional." }) : null;
  }
  Lab.unevaluated = unevaluated;
  function kv(k, v) { return [h("dt", { text: k }), h("dd", null, v)]; }

  function riskTable(r) {
    const rows = [];
    ["hist", "normal", "t"].forEach((kind) => {
      const blk = r[kind] || {};
      Object.keys(blk).forEach((a) => rows.push([{ hist: "Historical", normal: "Normal", t: "Student-t" }[kind], (+a * 100).toFixed(0) + "%", blk[a].var, blk[a].es]));
    });
    const e = r.exceedance || {};
    return h("div", null,
      h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Model", "Level", "VaR", "Expected shortfall"].map((t, i) => h("th", { class: i > 1 ? "num" : "", text: t })))),
        h("tbody", null, rows.map((x) => h("tr", null, h("td", { text: x[0] }), h("td", { text: x[1] }), h("td", { class: "num", text: fmt.n(x[2] * 100, 3) + "%" }), h("td", { class: "num", text: fmt.n(x[3] * 100, 3) + "%" })))))),
      h("dl", { class: "kv", style: { marginTop: "12px" } },
        kv("Fitted t degrees of freedom", fmt.n(r.nu, 2)), kv("t vs normal ES gap at 99%", fmt.n((r.es_gap_t_vs_normal_99 || 0) * 100, 3) + "%"),
        kv("VaR exceedances", `${e.exceed} of ${e.n} days (expected ${fmt.n(e.expected, 1)}, p = ${fmt.n(e.p_value, 3)}): ${e.verdict}`)));
  }

  // ======================================================================
  // Compare
  // ======================================================================
  Lab.registerView("compare", async function (r) {
    const root = h("div");
    root.appendChild(Lab.pageHead("Compare runs", "Two runs side by side: gates, metric deltas and the equity curves on one axis."));
    const list = (await Lab.api("/api/v1/runs")).runs || [];
    if (list.length < 2) { root.appendChild(Lab.empty("You need at least two runs", "Run two expressions in the Studio, then come back here.", h("a", { class: "btn primary", href: "#/studio", text: "Open the Studio" }))); return root; }
    let a = r.params.a || list[1].run_id, b = r.params.b || list[0].run_id;
    if (a === b) b = list.find((x) => x.run_id !== a).run_id;
    const opt = (v) => list.map((x) => h("option", { value: x.run_id, selected: x.run_id === v ? true : null, text: `${x.run_id} (${x.status})` }));
    const pick = (label, v, on) => field(label, h("select", { onchange: (e) => on(e.target.value) }, opt(v)));
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "form-grid" },
      pick("Run A", a, (v) => Lab.go(`#/compare?a=${v}&b=${b}`)), pick("Run B", b, (v) => Lab.go(`#/compare?a=${a}&b=${v}`)))));
    const [c, sa, sb] = await Promise.all([Lab.api(`/api/v1/lab/compare?a=${a}&b=${b}`), Lab.api(`/api/v1/lab/runs/${a}/series`), Lab.api(`/api/v1/lab/runs/${b}/series`)]);
    const ea = sa.equity || {}, eb = sb.equity || {};
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Cumulative raw PnL" })),
      Lab.lineChart({ x: (ea.date || []).length >= (eb.date || []).length ? ea.date : eb.date, series: [{ name: "Run A", values: ea.raw_equity, color: C.s1 }, { name: "Run B", values: eb.raw_equity, color: C.s2 }], yFormat: (v) => fmt.n(v * 100, 1) + "%" })));
    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Run A gates" }), Lab.status(c.a.manifest.status)), Lab.gateLedger(c.a.gates)),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Run B gates" }), Lab.status(c.b.manifest.status)), Lab.gateLedger(c.b.gates))));
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Metrics" }), h("p", { text: `In-sample. Run A: ${windowText(c.a.manifest)}. Run B: ${windowText(c.b.manifest)}.` }))),
      h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Metric", "Run A", "Run B", "A minus B"].map((t, i) => h("th", { class: i ? "num" : "", text: t })))),
        h("tbody", null, c.rows.map((row) => h("tr", null, h("td", { text: fmt.label(row.metric) }), h("td", { class: "num", text: fmt.metric(row.metric, row.a) }), h("td", { class: "num", text: fmt.metric(row.metric, row.b) }),
          h("td", { class: "num", text: row.delta === null ? "–" : fmt.signed(row.delta, 2) }))))))));
    return root;
  });

  // ======================================================================
  // Competition
  // ======================================================================
  Lab.registerView("competition", async function () {
    const root = h("div");
    const d = await Lab.api("/api/v1/lab/competition");
    let rounds = 3, real = false;
    const consoleHost = h("div");
    const startBtn = h("button", { class: "btn primary", text: "Start competition" });
    startBtn.addEventListener("click", async () => {
      startBtn.disabled = true;
      try {
        const res = await Lab.api("/api/v1/lab/competition", { method: "POST", body: { rounds, real } });
        const job = Lab.watchJob(res.job_id, { kind: "competition", label: `${rounds} rounds`, started: Date.now() / 1000 });
        Lab.state.competitionJob = job.id;
        consoleHost.innerHTML = ""; consoleHost.appendChild(Lab.consoleFor(job));
        const off = Lab.on("job:finished", (j) => { if (j.id === job.id) { off(); startBtn.disabled = false; consoleHost.prepend(h("p", { class: "notice info" }, "Competition finished. ", h("button", { class: "btn small", onclick: () => Lab.render(), text: "Reload results" }))); } });
      } catch (e) { startBtn.disabled = false; consoleHost.innerHTML = ""; consoleHost.appendChild(h("div", { class: "notice", text: "Couldn't start: " + e.message })); }
    });
    if (Lab.state.competitionJob && Lab.jobs[Lab.state.competitionJob]) consoleHost.appendChild(Lab.consoleFor(Lab.jobs[Lab.state.competitionJob]));
    root.appendChild(Lab.pageHead("Competition",
      "Two seeded agent teams propose, diagnose and optimise alphas round by round. A round is won only by an alpha that clears every gate <em>and</em> the promotion controls.",
      h("a", { class: "btn", href: "#/agents", text: "Meet the teams" })));
    root.appendChild(h("section", { class: "sheet" },
      h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Run a competition" }), h("p", { html: "Runs <code>python -m lucid_alpha N</code>. Results replace the round files in <code>reports/</code>; the history below keeps one line per competition." }))),
      h("div", { class: "btn-row" },
        field("Rounds", h("input", { type: "number", min: 1, max: 20, value: rounds, style: { width: "90px" }, oninput: (e) => (rounds = +e.target.value) })),
        h("label", { class: "check", style: { marginTop: "18px" } }, h("input", { type: "checkbox", onchange: (e) => (real = e.target.checked) }), "Use real market data (yfinance)"),
        h("div", { style: { marginTop: "18px" } }, startBtn)),
      h("div", { style: { marginTop: "12px" } }, consoleHost)));

    if (!d.rounds.length && !d.leaderboard.length) {
      root.appendChild(Lab.empty("No competition results yet", "Start a competition above, or run <code>python -m lucid_alpha 3</code>. Round files, the leaderboard and the lessons log will appear here."));
      return root;
    }
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Leaderboard" })),
      h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Team", "Round wins", "Passing alphas", "Best fitness", "Submissions"].map((t, i) => h("th", { class: i ? "num" : "", text: t })))),
        h("tbody", null, d.leaderboard.map((t) => h("tr", null, h("td", { text: t.team }), h("td", { class: "num", text: t.wins }), h("td", { class: "num", text: t.passed }), h("td", { class: "num", text: fmt.n(t.best_fitness) }), h("td", { class: "num", text: (t.submissions || []).length }))))))));

    const roundsSheet = h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Rounds" })));
    d.rounds.slice().reverse().forEach((rd) => {
      roundsSheet.appendChild(h("div", { class: "round" },
        h("div", { class: "split-row" }, h("h3", { style: { margin: "0 0 10px", fontSize: "16px" }, text: `Round ${rd.round}` }), h("span", { class: "muted small", text: rd.winner ? `Won by ${rd.winner}` : "No promotable alpha this round" })),
        h("div", { class: "team-cols" }, (rd.teams || []).map(teamResult))));
    });
    root.appendChild(roundsSheet);

    // lessons, grouped
    const groups = {};
    d.lessons.forEach((l) => { const k = `${l.team}|${l.skeleton}|${l.fix}`; (groups[k] = groups[k] || Object.assign({ n: 0 }, l)).n++; });
    const lessons = Object.values(groups).sort((x, y) => y.n - x.n).slice(0, 40);
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Lessons log" }), h("p", { text: "Repeated dead ends the optimizers learn to avoid. Grouped by structure and attempted fix." }))),
      lessons.length ? h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Team", "Structure", "Attempted fix", "Failed gates", "Times"].map((t, i) => h("th", { class: i === 4 ? "num" : "", text: t })))),
        h("tbody", null, lessons.map((l) => h("tr", null, h("td", { text: l.team }), h("td", null, h("code", { text: l.skeleton })), h("td", { text: l.fix }), h("td", { text: (l.failed || []).map(fmt.label).join(", ") }), h("td", { class: "num", text: l.n }))))))
        : h("p", { class: "muted", text: "No lessons recorded yet." })));

    if (d.history.length) root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Competition history" }), h("p", { text: "Reproduce any line from its commit, rounds and settings." }))),
      h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["When", "Commit", "Rounds", "Champion", "Settings"].map((t) => h("th", { text: t })))),
        h("tbody", null, d.history.slice().reverse().map((x) => h("tr", null, h("td", { text: fmt.when(x.timestamp) }), h("td", null, h("code", { text: x.git_sha + (x.git_dirty ? " (dirty)" : "") })), h("td", { text: x.rounds }), h("td", { text: x.champion || "None" }), h("td", { class: "small", text: x.settings ? JSON.stringify(x.settings) : "Defaults" }))))))));
    return root;
  });

  function teamResult(t) {
    const rep = t.report || {}, m = rep.metrics || {}, crit = rep.criteria || {};
    const failed = Object.keys(crit).filter((k) => !crit[k].pass);
    const promo = t.promotion || {}, info = promo.info || {};
    return h("div", { class: "team-card" },
      h("div", { class: "split-row" }, h("h3", { text: t.team }), Lab.status(rep.error ? "ERROR" : t.passed ? (promo.eligible ? "PASS" : "BLOCKED") : "FAIL")),
      h("code", { class: "expr", text: t.final_expression }),
      rep.error ? h("p", { class: "neg small", text: rep.error }) :
        h("div", { class: "stats", style: { marginTop: "10px" } }, stat("IS Sharpe", fmt.n(m.sharpe)), stat("IS fitness", fmt.n(m.fitness)), stat("IS turnover", fmt.pct(m.turnover_pct, 1)), stat("DSR", info.dsr !== undefined ? fmt.n(info.dsr) : "–", info.n_trials ? `N = ${info.n_trials}` : null)),
      failed.length ? h("p", { class: "small", style: { margin: "10px 0 0" } }, h("b", { text: "Failed gates: " }), failed.map(fmt.label).join(", ")) : null,
      (info.reasons || []).length ? h("details", { class: "small", style: { marginTop: "8px" } }, h("summary", { style: { cursor: "pointer", color: "var(--cobalt)" }, text: "Why it wasn't promoted" }), h("ul", { class: "reasons" }, info.reasons.map((x) => h("li", { text: x })))) : null,
      h("p", { class: "faint small", style: { margin: "8px 0 0" }, text: `Stability ${fmt.n(t.stability, 2)}, complexity ${t.complexity} nodes, ${(t.rescue_pool || []).length} in the near-miss rescue pool` }),
      h("div", { class: "btn-row", style: { marginTop: "8px" } },
        h("button", { class: "btn quiet small", onclick: () => { Lab.state.expr = t.final_expression; Lab.go("#/studio"); }, text: "Open in Studio" }),
        h("button", { class: "btn quiet small", onclick: () => Lab.askAgent({ persona: "optimizer", goal: "This competition alpha failed. Diagnose the failing components and propose fixes that pass every gate.", context: { expression: t.final_expression } }), text: "Ask an agent to fix it" })));
  }

  // ======================================================================
  // Research: GP + walk-forward + notes
  // ======================================================================
  Lab.registerView("research", async function () {
    const root = h("div");
    const d = await Lab.api("/api/v1/lab/research");
    root.appendChild(Lab.pageHead("GP and walk-forward",
      "Genetic programming proposes candidates under a parsimony cap; walk-forward locks the selection on 2020–21 and scores it on untouched 2022. Neither bypasses the gates."));
    const gpForm = { population: 24, generations: 2, seed: 3 };
    root.appendChild(h("div", { class: "grid-2" },
      jobSheet("GP campaign", "Search on a small panel, filter on a 2022 holdout, then re-score finalists on the full panel and keep only DSR ≥ 0.95.", "gp_campaign",
        h("div", { class: "btn-row" }, ["population", "generations", "seed"].map((k) => field(fmt.label(k), h("input", { type: "number", value: gpForm[k], min: 0, style: { width: "110px" }, oninput: (e) => (gpForm[k] = +e.target.value) })))), () => gpForm,
        d.gp_campaign ? gpResult(d.gp_campaign) : h("p", { class: "muted", html: "No campaign yet. Results are written to <code>reports/gp_campaign.json</code>." })),
      jobSheet("Walk-forward", "Train 2020–21, test 2022, with a Harvey-Liu-Zhu haircut for the number of candidates and a zoo of naive baselines to beat.", "walkforward", null, () => ({}),
        d.walkforward ? wfResult(d.walkforward) : h("p", { class: "muted", html: "No walk-forward yet. Results are written to <code>reports/walkforward.json</code>." }))));

    if (d.brain_family) {
      const bf = d.brain_family;
      root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Brain family notes" }), h("p", { text: bf.plateau_finding || "" }))),
        h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Expression", "Sharpe", "Fitness", "Turnover", "Status"].map((t, i) => h("th", { class: i && i < 4 ? "num" : "", text: t })))),
          h("tbody", null, (bf.candidates || []).map((c) => h("tr", null, h("td", null, h("code", { text: c.expression })), h("td", { class: "num", text: fmt.n(c.sharpe) }), h("td", { class: "num", text: fmt.n(c.fitness) }), h("td", { class: "num", text: fmt.pct(c.turnover_pct, 1) }), h("td", { class: "small", text: c.status })))))),
        bf.turnover_note ? h("p", { class: "muted small", text: bf.turnover_note }) : null));
    }
    if (d.report_md) root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Exploration report" }), h("span", { class: "faint small", html: "<code>docs/results/report.md</code>" })),
      h("details", null, h("summary", { style: { cursor: "pointer", color: "var(--cobalt)" }, text: "Read the full report" }), h("div", { class: "md", html: markdown(d.report_md) }))));
    return root;
  });

  function jobSheet(title, lede, script, form, payload, result) {
    const consoleHost = h("div");
    const key = "researchJob_" + script;
    if (Lab.state[key] && Lab.jobs[Lab.state[key]]) consoleHost.appendChild(Lab.consoleFor(Lab.jobs[Lab.state[key]]));
    const btn = h("button", { class: "btn", text: "Run " + title.toLowerCase() });
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        const r = await Lab.api(`/api/v1/lab/research/${script}`, { method: "POST", body: payload() });
        const job = Lab.watchJob(r.job_id, { kind: script, label: title, started: Date.now() / 1000 });
        Lab.state[key] = job.id;
        consoleHost.innerHTML = ""; consoleHost.appendChild(Lab.consoleFor(job));
        const off = Lab.on("job:finished", (j) => { if (j.id === job.id) { off(); btn.disabled = false; consoleHost.prepend(h("p", { class: "notice info" }, `${title} finished. `, h("button", { class: "btn small", onclick: () => Lab.render(), text: "Reload results" }))); } });
      } catch (e) { btn.disabled = false; consoleHost.innerHTML = ""; consoleHost.appendChild(h("div", { class: "notice", text: "Couldn't start: " + e.message })); }
    });
    return h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: title }), h("p", { text: lede }))),
      form, h("div", { class: "btn-row", style: { margin: "10px 0" } }, btn), consoleHost, h("div", { style: { marginTop: "12px" } }, result));
  }
  function gpResult(g) {
    return h("div", null,
      h("div", { class: "stats" }, stat("Hall of fame", g.hof_size), stat("Holdout survivors", g.holdout_survivors), stat("Harvested", (g.harvested || []).length, "DSR ≥ 0.95")),
      (g.harvested || []).length ? h("div", { class: "table-wrap", style: { marginTop: "12px" } }, h("table", null, h("thead", null, h("tr", null, ["Expression", "Sharpe", "Fitness", "DSR", "N"].map((t, i) => h("th", { class: i ? "num" : "", text: t })))),
        h("tbody", null, g.harvested.map((x) => h("tr", null, h("td", null, h("code", { text: x.expr })), h("td", { class: "num", text: fmt.n(x.sharpe) }), h("td", { class: "num", text: fmt.n(x.fitness) }), h("td", { class: "num", text: fmt.n(x.dsr) }), h("td", { class: "num", text: x.n_trials })))))) : null);
  }
  function wfResult(w) {
    const rows = w.rows || [];
    return h("div", null,
      Lab.columnChart({ labels: rows.map((r) => r.name), values: rows.map((r) => r.test_sharpe), name: "Test Sharpe (2022)", refs: [{ y: 1.25, label: "Gate 1.25" }] }),
      h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Alpha", "Train Sharpe", "Test Sharpe", "Decay", "Haircut Sharpe", "Test gates"].map((t, i) => h("th", { class: i && i < 5 ? "num" : "", text: t })))),
        h("tbody", null, rows.map((r) => h("tr", null, h("td", { text: r.name + (r.name === w.zoo_best ? " (best zoo)" : "") }), h("td", { class: "num", text: fmt.n(r.train_sharpe) }), h("td", { class: "num", text: fmt.n(r.test_sharpe) }), h("td", { class: "num", text: fmt.n(r.decay) }), h("td", { class: "num", text: fmt.n(r.haircut_test_sharpe) }), h("td", null, Lab.status(r.test_pass ? "PASS" : "FAIL"))))))));
  }

  // tiny markdown renderer for report.md (headings, tables, lists, quotes, code, emphasis)
  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function inline(s) { return esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|\W)\*([^*]+)\*(?=\W|$)/g, "$1<em>$2</em>"); }
  function markdown(md) {
    const lines = md.split("\n"); let out = "", i = 0;
    while (i < lines.length) {
      const l = lines[i];
      if (/^#{1,3} /.test(l)) { const n = l.match(/^#+/)[0].length; out += `<h${n}>${inline(l.slice(n + 1))}</h${n}>`; i++; continue; }
      if (/^\|/.test(l)) {
        const rows = []; while (i < lines.length && /^\|/.test(lines[i])) { rows.push(lines[i]); i++; }
        const cells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        const body = rows.filter((r, k) => !(k === 1 && /^\|[\s:|-]+\|?$/.test(r)));
        out += `<div class="table-wrap"><table><thead><tr>${cells(body[0]).map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>${body.slice(1).map((r) => `<tr>${cells(r).map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
        continue;
      }
      if (/^> /.test(l)) { out += `<blockquote>${inline(l.slice(2))}</blockquote>`; i++; continue; }
      if (/^[-*] /.test(l)) { out += "<ul>"; while (i < lines.length && /^[-*] /.test(lines[i])) { out += `<li>${inline(lines[i].slice(2))}</li>`; i++; } out += "</ul>"; continue; }
      if (/^---+$/.test(l.trim())) { out += "<hr>"; i++; continue; }
      if (l.trim()) out += `<p>${inline(l)}</p>`;
      i++;
    }
    return out;
  }
  Lab.markdown = markdown;

  // ======================================================================
  // Selection controls
  // ======================================================================
  Lab.registerView("selection", async function () {
    const root = h("div");
    const [t, cfg] = await Promise.all([Lab.api("/api/v1/lab/trials"), Lab.api("/api/v1/lab/config")]);
    root.appendChild(Lab.pageHead("Selection controls",
      "Passing the gates is necessary, not sufficient. Promotion also has to survive multiple-testing corrections that account for every trial that was tried."));
    const steps = [
      ["Frozen gates", `Sharpe, fitness, turnover, concentration, sub-universe and self-correlation thresholds, gate version ${cfg.gate_version}.`],
      ["Trial lineage", "Promotion is blocked when the trial count or lineage for the dataset is missing, because a Sharpe with unknown N can't be deflated."],
      ["Deflated Sharpe", `Bailey and López de Prado. Corrects the observed Sharpe for the number of trials, skew and kurtosis. Promote only at DSR ≥ ${cfg.dsr_promote}.`],
      ["Expected-real check", "Applies the calibration bias for the alpha's family; the adjusted Sharpe and fitness must still clear the gates."],
      ["StepM screen", "Romano-Wolf stepwise multiple testing against peer alphas with a stationary bootstrap; family-wise error at 5%."],
    ];
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "The promotion path, in order" })),
      h("ol", { class: "reasons", style: { fontSize: "14.5px" } }, steps.map(([a, b]) => h("li", { style: { marginBottom: "8px" } }, h("b", { text: a + ". " }), b)))));
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Trial registry" }), h("p", { html: "Every simulation is logged to <code>reports/trials.jsonl</code>. Scopes keep each research question's multiplicity separate, so a GP campaign doesn't tax the competition's N." }))),
      t.scopes.length ? h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Scope", "Trials", "Passed gates", "Pass rate", "Datasets"].map((x, i) => h("th", { class: i && i < 4 ? "num" : "", text: x })))),
        h("tbody", null, t.scopes.map((s) => h("tr", null, h("td", { text: s.scope }), h("td", { class: "num", text: s.n }), h("td", { class: "num", text: s.passed }), h("td", { class: "num", text: fmt.pct((100 * s.passed) / Math.max(s.n, 1), 1) }), h("td", { class: "code small", text: s.datasets.join(", ") }))))))
        : Lab.empty("No trials logged yet", "Each Studio run, competition and campaign adds trials here.")));
    root.appendChild(h("section", { class: "sheet flat" }, h("h2", { text: "Also in selection.py" }),
      h("p", { class: "muted", text: "Probability of Backtest Overfitting (CSCV), White's Reality Check and stationary-bootstrap utilities are available to scripts and the SDK. They are research lenses; none of them changes a gate." })));
    return root;
  });

  // ======================================================================
  // Calibration
  // ======================================================================
  Lab.registerView("calibration", async function () {
    const root = h("div");
    const d = await Lab.api("/api/v1/lab/calibration");
    root.appendChild(Lab.pageHead("Calibration",
      "Paired simulator predictions and real platform results. The bias between them becomes the expected-real adjustment used at promotion time."));
    const paired = d.records.filter((r) => r.real && r.predicted);
    const s = d.summary || {}, adj = d.adjustment || {};
    root.appendChild(h("div", { class: "stats", style: { marginBottom: "18px" } },
      stat("Records", d.records.length), stat("Paired with real results", paired.length),
      stat("Sharpe bias", fmt.signed(s.sharpe), "simulator minus real"), stat("Fitness bias", fmt.signed(s.fitness)), stat("Turnover bias", fmt.signed(s.turnover_pct, 1) + " pp"),
      adj.to_slope ? stat("Turnover law", `${fmt.n(adj.to_slope.slope, 2)} × sim ${fmt.signed(adj.to_slope.intercept, 1)}`, `n = ${adj.to_slope.n}`) : null));
    let metric = "sharpe";
    const chartHost = h("div");
    const seg = h("div", { class: "seg", role: "group", "aria-label": "Metric" });
    ["sharpe", "fitness", "turnover_pct", "returns_pct"].forEach((k) => seg.appendChild(h("button", { "aria-pressed": String(k === metric), onclick: (e) => { metric = k; seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); paint(); }, text: fmt.label(k) })));
    function paint() { chartHost.innerHTML = ""; chartHost.appendChild(Lab.scatter({ points: paired.map((r, i) => ({ x: r.predicted[metric], y: r.real[metric], label: `#${i + 1} ${r.family || ""}` })), xLabel: "Simulator prediction (across), real result (up)" })); }
    paint();
    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Simulator against real" }), seg), chartHost,
        h("p", { class: "muted small", text: "Points below the dashed line mean the simulator was optimistic." })),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Mean bias by metric" })),
        s.n ? h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, h("th", { text: "Metric" }), h("th", { class: "num", text: "Simulator minus real" }))),
          h("tbody", null, Object.entries(s).filter(([k]) => k !== "n").map(([k, v]) => h("tr", null, h("td", { text: fmt.label(k) }), h("td", { class: "num", text: fmt.signed(v) })))))) : h("p", { class: "muted", text: s.hint || "No paired records yet." }),
        h("p", { class: "muted small", text: `Adjustment family: ${adj.family || "global"}${adj.fallback ? " (fallback)" : ""}, ${adj.n || 0} records.` }))));
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Records" }), h("p", { html: "From <code>calibration/records.jsonl</code>. Private records stay in gitignored files and are never shown here." }))),
      h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Expression and notes", "Family", "Sim Sharpe", "Real Sharpe", "Sim turnover", "Real turnover"].map((t, i) => h("th", { class: i > 1 && i < 6 ? "num" : "", text: t })))),
        h("tbody", null, d.records.map((r) => h("tr", null, h("td", { style: { maxWidth: "560px" } }, h("code", { text: r.expression }), r.notes ? h("details", { class: "small muted", style: { marginTop: "4px" } }, h("summary", { style: { cursor: "pointer" }, text: "Notes" }), r.notes) : null), h("td", { text: r.family }),
          h("td", { class: "num", text: fmt.n((r.predicted || {}).sharpe) }), h("td", { class: "num", text: fmt.n((r.real || {}).sharpe) }),
          h("td", { class: "num", text: fmt.pct((r.predicted || {}).turnover_pct, 1) }), h("td", { class: "num", text: fmt.pct((r.real || {}).turnover_pct, 1) }))))))));
    return root;
  });

  // ======================================================================
  // Model risk register
  // ======================================================================
  Lab.registerView("risk", async function () {
    const root = h("div");
    const d = await Lab.api("/api/v1/lab/risk-register");
    const entries = d.entries || [];
    root.appendChild(Lab.pageHead("Model risk", (d.description || "") + (d.status_note ? `<br><span class="faint">${d.status_note}</span>` : "")));
    const statuses = Array.from(new Set(entries.map((e) => e.status))).sort();
    const areas = Array.from(new Set(entries.map((e) => e.area.split("/")[0]))).sort();
    let st = "all", ar = "all";
    const list = h("ul", { class: "risk-list" });
    const counts = h("div", { class: "stats", style: { marginBottom: "18px" } }, statuses.map((s) => stat(fmt.label(s), entries.filter((e) => e.status === s).length)));
    root.appendChild(counts);
    root.appendChild(h("section", { class: "sheet" },
      h("div", { class: "sheet-head" }, h("div", { class: "btn-row" },
        field("Status", sel("rr-status", ["all"].concat(statuses), st, (v) => { st = v; paint(); }, ["All statuses"].concat(statuses.map(fmt.label)))),
        field("Area", sel("rr-area", ["all"].concat(areas), ar, (v) => { ar = v; paint(); }, ["All areas"].concat(areas))))), list));
    function paint() {
      list.innerHTML = "";
      entries.filter((e) => (st === "all" || e.status === st) && (ar === "all" || e.area.startsWith(ar))).forEach((e) => list.appendChild(h("li", null,
        h("div", { class: "risk-id", text: e.id }),
        h("div", null, h("div", { class: "split-row" }, h("span", { class: "risk-claim", text: e.claim }), h("span", { class: "tag" + (e.status === "approx" ? " approx" : e.status === "validated" ? " sourced" : ""), text: e.status }))),
        h("div", { class: "risk-meta" }, h("div", null, h("b", { text: "Area: " }), e.area, ", owner ", e.owner), h("div", null, h("b", { text: "Evidence: " }), e.evidence), h("div", null, h("b", { text: "Next check: " }), e.next_check)))));
      if (!list.children.length) list.appendChild(h("li", { class: "muted", text: "No entries match." }));
    }
    paint();
    return root;
  });

  // ======================================================================
  // Gates and settings
  // ======================================================================
  Lab.registerView("gates", async function () {
    const root = h("div");
    const c = await Lab.api("/api/v1/lab/config");
    root.appendChild(Lab.pageHead("Gates and settings",
      `Every threshold lives in <code>config.py</code> and is pinned by <code>tests/test_gates_invariant.py</code>. Tightening is allowed; loosening is a defect. Gate version ${c.gate_version}, config ${c.config_version}.`));
    const tag = (p) => h("span", { class: "tag " + (String(p).startsWith("SOURCED") ? "sourced" : String(p).startsWith("APPROX") ? "approx" : ""), title: p, text: String(p).startsWith("SOURCED") ? "Sourced" : String(p).startsWith("APPROX") ? "Approximate" : "Local" });
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Cutoffs and constants" }), h("p", { text: "Approximate values are waiting on empirical validation; see Model risk." }))),
      h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Constant", "Value", "Provenance", "Note"].map((t, i) => h("th", { class: i === 1 ? "num" : "", text: t })))),
        h("tbody", null, Object.entries(c.cutoffs).map(([k, v]) => h("tr", null, h("td", null, h("code", { text: k })), h("td", { class: "num", text: String(v.value) }), h("td", null, tag(v.provenance)), h("td", { class: "small muted", text: String(v.provenance).replace(/^(SOURCED|APPROX — VALIDATE EMPIRICALLY)\s*(—\s*)?/, "") }))))))));
    const dict = (title, lede, obj) => h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: title }), lede ? h("p", { text: lede }) : null)),
      h("dl", { class: "kv" }, Object.entries(obj).map(([k, v]) => kv(k, h("code", { text: v === null ? "None" : typeof v === "object" ? JSON.stringify(v) : String(v) })))));
    root.appendChild(h("div", { class: "grid-2" },
      dict("Default simulation settings", "Used whenever a run doesn't override them.", c.default_settings),
      dict("High-Fidelity execution defaults", "Diagnostic lens only; approximate until calibrated against implementation shortfall.", c.execution)));
    root.appendChild(h("div", { class: "grid-2" },
      dict("Suggested neutralization by dataset", null, c.neutralization_by_dataset),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Universes and regions" })),
        h("dl", { class: "kv" }, Object.entries(c.universes).map(([k, v]) => kv(k, [`${v.size.toLocaleString()} names `, tag(v.provenance)]))),
        h("p", { class: "muted small", text: "Supported regions: " + c.regions.join(", ") }))));
    return root;
  });

  // ======================================================================
  // Data and fields
  // ======================================================================
  Lab.registerView("data", async function () {
    const root = h("div");
    const d = await Lab.api("/api/v1/lab/data");
    root.appendChild(Lab.pageHead("Data and fields",
      `Synthetic panels run ${d.date_start} to ${d.date_end} (${d.n_days} trading days). Fundamentals are served point-in-time: a value is only visible once it was published.`));
    root.appendChild(h("div", { class: "grid-3" }, d.providers.map((p) => h("section", { class: "sheet" }, h("h2", { text: p.name }), h("p", { class: "muted small", text: p.detail })))));
    const fams = {};
    d.fields.forEach((f) => (fams[f.family] = fams[f.family] || []).push(f));
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: `${d.fields.length} matrix fields` }), h("p", { text: "Fields marked PIT carry publication timestamps and are checked for look-ahead." }))),
      Object.entries(fams).map(([fam, list]) => h("div", { style: { marginBottom: "14px" } }, h("h3", { class: "small", style: { margin: "0 0 6px" }, text: fam }),
        h("div", { class: "field-cloud" }, list.map((f) => h("code", { title: f.pit ? "Point-in-time" : "", text: f.name + (f.pit ? " (PIT)" : "") })))))));
    root.appendChild(h("div", { class: "grid-2" },
      h("section", { class: "sheet" }, h("h2", { text: "Vector fields" }), h("p", { class: "muted small", text: "Use with vec_avg, vec_choose and friends." }),
        h("div", { class: "field-cloud" }, d.vector_fields.map((v) => h("code", { text: `${v.name} (${v.dims})` })))),
      h("section", { class: "sheet" }, h("h2", { text: "Groups" }), h("p", { class: "muted small", text: "Use as the g argument of group operators." }),
        h("div", { class: "field-cloud" }, d.groups.map((g) => h("code", { text: g }))))));
    const out = h("div");
    const btn = h("button", { class: "btn", text: "Check panel fidelity" });
    btn.addEventListener("click", async () => {
      btn.disabled = true; out.innerHTML = ""; out.appendChild(h("p", { class: "muted", text: "Generating a 300-name panel and computing ten moments…" }));
      try {
        const r = await Lab.api("/api/v1/lab/data/fidelity", { method: "POST", body: { n_stocks: 300, seed: 11 } });
        out.innerHTML = "";
        if (r.error) { out.appendChild(h("div", { class: "notice", text: r.error })); return; }
        out.appendChild(h("div", { class: "stats", style: { marginBottom: "12px" } }, stat("Leakage check", fmt.label(r.leakage)), stat("Moments failing", r.n_fail, "of 10"), stat("Fitted tail ν", fmt.n(r.nu_hat, 2)), stat("Ship verdict", r.ship ? "Yes" : "No", r.hard_fails.length ? "hard fails: " + r.hard_fails.join(", ") : null)));
        out.appendChild(h("div", { class: "table-wrap" }, h("table", null, h("thead", null, h("tr", null, ["Moment", "Synthetic", "Benchmark range", "Verdict"].map((t, i) => h("th", { class: i === 1 ? "num" : "", text: t })))),
          h("tbody", null, Object.entries(r.moments).map(([k, v]) => h("tr", null, h("td", null, h("code", { text: k })), h("td", { class: "num", text: fmt.n(v.syn, 3) }), h("td", { text: `${v.benchmark[0]} to ${v.benchmark[1]}` }), h("td", null, Lab.status(v.verdict === "pass" ? "PASS" : v.verdict === "warn" ? "BLOCKED" : "FAIL"))))))));
      } catch (e) { out.innerHTML = ""; out.appendChild(h("div", { class: "notice", text: e.message })); }
      finally { btn.disabled = false; }
    });
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Synthetic panel fidelity" }), h("p", { text: "Compares ten moments of a generated panel against Compustat/CRSP reference ranges. Diagnostic only; it never gates." })), btn), out));
    return root;
  });

  // ======================================================================
  // Operators
  // ======================================================================
  Lab.registerView("operators", async function () {
    const root = h("div");
    const d = await loadOps();
    const ops = d.operators || [];
    root.appendChild(Lab.pageHead("Operators", `All ${ops.length} functions the expression evaluator supports, listed straight from the engine, plus the fields you can feed them.`));
    let q = "", cat = "All";
    const ORDER = ["Arithmetic", "Logic", "Cross-sectional", "Group", "Vector", "Time-series", "Trading"];
    const present = new Set(ops.map((o) => o.category));
    const cats = ["All"].concat(ORDER.filter((c) => present.has(c)), Array.from(present).filter((c) => !ORDER.includes(c)));
    ops.sort((a, b) => (ORDER.indexOf(a.category) + 99 * !ORDER.includes(a.category)) - (ORDER.indexOf(b.category) + 99 * !ORDER.includes(b.category)) || a.name.localeCompare(b.name));
    const seg = h("div", { class: "seg", role: "group", "aria-label": "Category" });
    cats.forEach((c) => seg.appendChild(h("button", { "aria-pressed": String(c === cat), onclick: (e) => { cat = c; seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); paint(); }, text: c })));
    const list = h("div", { class: "op-list" });
    root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", { class: "btn-row" }, h("input", { type: "search", placeholder: "Search operators", style: { maxWidth: "260px" }, oninput: (e) => { q = e.target.value.toLowerCase(); paint(); } }), seg)), list));
    function paint() {
      list.innerHTML = "";
      ops.filter((o) => (cat === "All" || o.category === cat) && (!q || (o.name + o.doc + o.sig).toLowerCase().includes(q))).forEach((o) =>
        list.appendChild(h("div", { class: "op" }, h("code", { text: o.sig }), " ", h("span", { class: "tag", text: o.category }), h("p", { text: o.doc }))));
      if (!list.children.length) list.appendChild(h("p", { class: "muted", text: "No operators match." }));
    }
    paint();
    root.appendChild(h("section", { class: "sheet" }, h("h2", { text: "Fields" }), h("p", { class: "muted small", html: 'Full catalog with families and point-in-time flags on <a href="#/data">Data and fields</a>.' }),
      h("div", { class: "field-cloud" }, (d.fields || []).map((f) => h("code", { text: f })))));
    return root;
  });

  Lab.registerView("notfound", async function () {
    return h("div", null, Lab.pageHead("Page not found", "That address doesn't match a section."), h("a", { class: "btn primary", href: "#/studio", text: "Go to the Studio" }));
  });
})();
