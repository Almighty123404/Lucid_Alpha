/* Lucid Alpha Lab — Agents view.

   Talks to the agent layer's API (fastexp/agents/api.py):
     GET  /api/v1/agents                      backends, default backend, personas
     GET  /api/v1/agents/tools                pipeline tools an agent can call
     POST /api/v1/agents/sessions             start a session {goal, persona, backend, ..., context}
     GET  /api/v1/agents/sessions[/{id}]      list / inspect sessions
     POST /api/v1/agents/sessions/{id}/message  follow-up turn
     POST /api/v1/agents/sessions/{id}/stop
     WS   /api/v1/ws/agents/{id}              {seq, ts, type, ...} event stream
   When the agent layer isn't installed (404) the view says so and still shows
   the competition's seeded research teams from /api/v1/lab/teams.

   Other pages call Lab.askAgent({persona, goal, context: {expression | run_id}}). */
(function () {
  "use strict";
  const { h, fmt } = Lab;
  const S = (Lab.agentState = Lab.agentState || { persona: null, backend: "auto", sessionId: null, events: {}, sockets: {} });
  const TERMINAL = ["DONE", "ERROR", "STOPPED"];
  const put = (el, ...xs) => xs.forEach((x) => { if (x) el.appendChild(x); });

  const ICON = { session: "◆", status: "•", assistant: "A", tool_call: "→", tool_result: "←", run: "▶", final: "✓", error: "!", done: "■", user: "Y" };

  Lab.registerView("agents", async function () {
    const root = h("div");
    root.appendChild(Lab.pageHead("Agents",
      "Give an agent a research goal. It calls the same pipeline tools you use here (validate, simulate, diagnose, check promotion), and every run it makes lands in Runs like any other."));

    let meta = null, metaErr = null;
    try { meta = await Lab.api("/api/v1/agents"); } catch (e) { metaErr = e; }
    const req = Lab.pendingAgentRequest; Lab.pendingAgentRequest = null;

    if (!meta) {
      root.appendChild(h("section", { class: "sheet" },
        Lab.empty("The agent layer isn't installed on this server",
          metaErr && metaErr.status === 404
            ? "This build of the server has no <code>/api/v1/agents</code> routes yet. Once the agent package is merged, restart <code>python -m fastexp.server</code> and this page becomes a live agent console."
            : "Couldn't reach <code>/api/v1/agents</code>: " + (metaErr ? metaErr.message : "unknown error") + ".",
          req ? h("p", { class: "muted small", text: "Your request was: " + (req.goal || "") + (req.context && req.context.run_id ? " (run " + req.context.run_id + ")" : "") }) : null)));
      root.appendChild(await teamsSheet());
      return root;
    }

    const personas = meta.personas || [];
    if (req && req.persona) S.persona = req.persona;
    if (!S.persona || !personas.some((p) => p.id === S.persona)) S.persona = (personas[0] || {}).id;

    // ---------------- left: compose
    const goal = h("textarea", { rows: 5, "aria-label": "Goal", placeholder: "For example: find a low-turnover fundamental alpha that passes every gate on the synthetic panel." });
    if (req && req.goal) goal.value = req.goal;
    const ctx = Object.assign({}, (req && req.context) || {});
    const ctxBox = h("div");
    function paintCtx() {
      ctxBox.innerHTML = "";
      if (ctx.expression) ctxBox.appendChild(h("div", { class: "field" }, h("span", { text: "Starting expression" }), h("code", { class: "expr", text: ctx.expression }), h("button", { class: "btn quiet small", onclick: () => { delete ctx.expression; paintCtx(); }, text: "Remove" })));
      if (ctx.run_id) ctxBox.appendChild(h("div", { class: "field" }, h("span", { text: "Run under review" }), h("a", { href: `#/runs/${ctx.run_id}`, text: ctx.run_id }), h("button", { class: "btn quiet small", onclick: () => { delete ctx.run_id; paintCtx(); }, text: "Remove" })));
    }
    paintCtx();

    const personaBox = h("div", { role: "group", "aria-label": "Persona" });
    const starters = h("div");
    function paintPersonas() {
      personaBox.innerHTML = ""; starters.innerHTML = "";
      personas.forEach((p) => personaBox.appendChild(h("button", { class: "persona", "aria-pressed": String(p.id === S.persona), onclick: () => { S.persona = p.id; paintPersonas(); } }, h("b", { text: p.name }), h("span", { text: p.description }))));
      const cur = personas.find((p) => p.id === S.persona);
      (cur && cur.starter_prompts || []).forEach((s) => starters.appendChild(h("button", { class: "starter", onclick: () => { goal.value = s; goal.focus(); }, text: s })));
    }
    paintPersonas();

    const backends = meta.backends || {};
    const backendOpts = ["auto"].concat(Object.keys(backends));
    const limits = { max_steps: 12, max_simulations: 6 };
    const p = Lab.state.params;
    const startBtn = h("button", { class: "btn primary", text: "Start agent" });
    const startErr = h("div");
    startBtn.addEventListener("click", async () => {
      if (!goal.value.trim()) { goal.focus(); return; }
      startBtn.disabled = true; startErr.innerHTML = "";
      try {
        const body = Object.assign({ goal: goal.value.trim(), persona: S.persona, backend: S.backend, context: ctx }, limits,
          { dataset: p.dataset, seed: p.seed, universe: p.universe, neutralization: p.neutralization, truncation: p.truncation, decay: p.decay });
        const r = await Lab.api("/api/v1/agents/sessions", { method: "POST", body });
        S.sessionId = r.session_id; S.events[r.session_id] = S.events[r.session_id] || [];
        connect(r.session_id); paintSessions(); paintSession();
      } catch (e) { startErr.appendChild(h("div", { class: "notice", role: "alert", text: "Couldn't start the agent: " + e.message })); }
      finally { startBtn.disabled = false; }
    });

    const left = h("div", null,
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Who should work on it" })), personaBox,
        h("div", { style: { marginTop: "8px" } }, h("div", { class: "small muted", text: "Starting points" }), starters)),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Goal" })), goal, ctxBox,
        h("div", { class: "form-grid", style: { marginTop: "12px" } },
          h("label", { class: "field" }, h("span", { text: "Model" }), h("select", { onchange: (e) => (S.backend = e.target.value) }, backendOpts.map((b) => h("option", { value: b, selected: b === S.backend ? true : null, disabled: b !== "auto" && backends[b] && backends[b].available === false ? true : null,
            text: b === "auto" ? "Automatic" : `${b}${backends[b] && backends[b].model ? " – " + backends[b].model : ""}${backends[b] && backends[b].available === false ? " (not configured)" : ""}` })))),
          h("label", { class: "field" }, h("span", { text: "Simulation budget" }), h("input", { type: "number", min: 1, max: 50, value: limits.max_simulations, oninput: (e) => (limits.max_simulations = +e.target.value) }), h("small", { text: "Uses the Studio's dataset and settings." })),
          h("label", { class: "field" }, h("span", { text: "Step limit" }), h("input", { type: "number", min: 1, max: 100, value: limits.max_steps, oninput: (e) => (limits.max_steps = +e.target.value) }))),
        h("div", { class: "btn-row", style: { marginTop: "12px" } }, startBtn), startErr),
      h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("h2", { text: "Sessions" })), h("div", { id: "agent-sessions", class: "jobs" })));

    // ---------------- right: live session
    const right = h("section", { class: "sheet", id: "agent-session" });
    root.appendChild(h("div", { class: "agent-layout" }, left, right));

    async function paintSessions() {
      const box = left.querySelector("#agent-sessions"); if (!box) return;
      let list = [];
      try { const d = await Lab.api("/api/v1/agents/sessions"); list = d.sessions || d || []; } catch (e) { /* ignore */ }
      box.innerHTML = "";
      if (!list.length) { box.appendChild(h("p", { class: "muted small", text: "No sessions yet." })); return; }
      list.slice(0, 15).forEach((s) => box.appendChild(h("div", { class: "job" },
        h("div", null, h("b", { text: (s.goal || s.session_id || "").slice(0, 60) }), " ", Lab.status(s.status), h("div", { class: "job-meta", text: `${s.persona || ""} ${s.created_at ? fmt.when(s.created_at) : ""}` })),
        h("div", { class: "job-actions" }, h("button", { class: "btn quiet small", onclick: () => { S.sessionId = s.session_id || s.id; loadSession(S.sessionId); }, text: "Open" })))));
    }

    async function loadSession(id) {
      try {
        const d = await Lab.api(`/api/v1/agents/sessions/${id}`);
        S.events[id] = (d.events || []).filter((e) => e.type !== "ping");
        S.status = d.status;
        if (!TERMINAL.includes(d.status)) connect(id);
      } catch (e) { S.events[id] = [{ type: "error", text: e.message }]; }
      paintSession();
    }

    function connect(id) {
      if (S.sockets[id]) return;
      const proto = location.protocol === "https:" ? "wss" : "ws";
      let ws;
      try { ws = new WebSocket(`${proto}://${location.host}/api/v1/ws/agents/${id}`); } catch (e) { return; }
      S.sockets[id] = ws;
      ws.onmessage = (m) => {
        let e; try { e = JSON.parse(m.data); } catch (x) { return; }
        if (!e || e.type === "ping" || e.type === "PING") return;
        const list = (S.events[id] = S.events[id] || []);
        if (e.seq !== undefined && list.some((x) => x.seq === e.seq)) return;
        list.push(e);
        if (e.type === "status" || e.type === "done") S.status = e.status;
        if (e.type === "run") Lab.emit("run:finished", { run_id: e.run_id, agent: id });
        if (S.sessionId === id) paintSession();
        if (e.type === "done" || e.type === "status") paintSessions();
      };
      ws.onclose = () => { delete S.sockets[id]; };
    }

    function paintSession() {
      right.innerHTML = "";
      const id = S.sessionId;
      if (!id) {
        right.appendChild(h("div", { class: "sheet-head" }, h("h2", { text: "Live session" })));
        right.appendChild(Lab.empty("No session open", "Pick a persona, write a goal and start the agent. Its reasoning, every tool call and every run it makes stream here."));
        return;
      }
      const evs = S.events[id] || [];
      const lastStatus = [...evs].reverse().find((e) => e.type === "status" || e.type === "done");
      const status = (lastStatus && lastStatus.status) || S.status || "RUNNING";
      const live = !TERMINAL.includes(status);
      right.appendChild(h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Live session" }), h("p", { class: "code small", text: id })),
        h("div", { class: "btn-row" }, Lab.status(status), live ? h("button", { class: "btn small danger", onclick: () => Lab.api(`/api/v1/agents/sessions/${id}/stop`, { method: "POST" }).catch(() => {}), text: "Stop" }) : null)));
      const tl = h("ol", { class: "timeline", "aria-live": "polite" });
      evs.filter((e) => e.type !== "status" || e.status === "IDLE").forEach((e) => tl.appendChild(eventRow(e)));
      if (!evs.length) tl.appendChild(h("li", { class: "muted small", text: "Waiting for the first event…" }));
      right.appendChild(tl);
      if (status === "IDLE" || status === "DONE") {
        const follow = h("textarea", { rows: 2, placeholder: "Ask a follow-up or redirect the agent", "aria-label": "Follow-up" });
        const send = h("button", { class: "btn", text: "Send" });
        send.addEventListener("click", async () => {
          if (!follow.value.trim()) return;
          send.disabled = true;
          try {
            await Lab.api(`/api/v1/agents/sessions/${id}/message`, { method: "POST", body: { text: follow.value.trim() } });
            connect(id); paintSession();
          } catch (e) { right.appendChild(h("div", { class: "notice", text: "Couldn't send: " + e.message })); }
          finally { send.disabled = false; }
        });
        right.appendChild(h("div", { style: { marginTop: "12px" } }, follow, h("div", { class: "btn-row", style: { marginTop: "8px" } }, send)));
      }
    }

    function eventRow(e) {
      const body = h("div");
      if (e.type === "assistant" || e.type === "user") put(body, h("div", { class: "who", text: e.type === "user" ? "You" : "Agent" }), h("div", { class: "md", html: Lab.markdown(e.text || "") }));
      else if (e.type === "tool_call") put(body, h("div", { class: "who", text: "Tool call" }), h("b", null, h("code", { text: e.name })), e.input ? h("pre", { text: JSON.stringify(e.input, null, 2) }) : null);
      else if (e.type === "tool_result") put(body, h("div", { class: "who", text: `Result of ${e.name}` }), h("div", { class: e.ok === false ? "neg" : "", text: e.summary || (e.ok === false ? "Failed" : "Done") }),
        e.data ? h("details", { class: "small" }, h("summary", { style: { cursor: "pointer", color: "var(--cobalt)" }, text: "Raw data" }), h("pre", { text: JSON.stringify(e.data, null, 2) })) : null);
      else if (e.type === "run") put(body, h("div", { class: "who", text: "Simulation" }),
        h("div", { class: "split-row" }, h("a", { href: `#/runs/${e.run_id}`, text: e.run_id }), Lab.status(e.status)),
        e.metrics ? h("div", { class: "small muted", text: `Sharpe ${fmt.n(e.metrics.sharpe)}, fitness ${fmt.n(e.metrics.fitness)}, turnover ${fmt.pct(e.metrics.turnover_pct, 1)}` }) : null,
        e.failed && e.failed.length ? h("div", { class: "small", text: "Failed: " + e.failed.map(fmt.label).join(", ") }) : null,
        e.dashboard ? h("a", { class: "small", href: e.dashboard, target: "_blank", rel: "noopener", text: "Dashboard" }) : null);
      else if (e.type === "final") put(body, h("div", { class: "who", text: "Conclusion" + (e.simulations_used !== undefined ? ` after ${e.simulations_used} simulation${e.simulations_used === 1 ? "" : "s"}` : "") }), h("div", { class: "md", html: Lab.markdown(e.text || "") }),
        e.best && e.best.expression ? h("div", { style: { marginTop: "6px" } }, h("code", { class: "expr", text: e.best.expression }),
          h("div", { class: "btn-row", style: { marginTop: "6px" } }, h("button", { class: "btn small", onclick: () => { Lab.state.expr = e.best.expression; Lab.go("#/studio"); }, text: "Open in Studio" }),
            e.best.run_id ? h("a", { class: "btn small", href: `#/runs/${e.best.run_id}`, text: "Open best run" }) : null)) : null);
      else if (e.type === "error") put(body, h("div", { class: "who", text: "Error" }), h("div", { class: "neg", text: e.text }));
      else if (e.type === "done") put(body, h("div", { class: "who", text: "Session ended" }), Lab.status(e.status));
      else if (e.type === "status") put(body, h("div", { class: "who", text: "Waiting for your follow-up" }));
      else if (e.type === "session") put(body, h("div", { class: "who", text: "Session started" }), h("div", { class: "small muted", text: [e.persona, e.backend, e.limits ? `${e.limits.max_simulations} simulations, ${e.limits.max_steps} steps` : null].filter(Boolean).join(", ") }));
      else put(body, h("pre", { text: JSON.stringify(e) }));
      return h("li", { class: "ev " + e.type }, h("span", { class: "ev-icon", "aria-hidden": "true", text: ICON[e.type] || "·" }), body);
    }

    paintSessions();
    if (S.sessionId) loadSession(S.sessionId); else paintSession();

    // tools catalog
    try {
      const tools = await Lab.api("/api/v1/agents/tools");
      const arr = Array.isArray(tools) ? tools : tools.tools || [];
      root.appendChild(h("section", { class: "sheet" }, h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Tools agents can use" }), h("p", { text: "Each tool wraps an existing pipeline function. None of them can change a gate." }))),
        h("div", { class: "op-list" }, arr.map((t) => h("div", { class: "op" }, h("code", { text: t.name }), h("p", { text: t.description }))))));
    } catch (e) { /* optional */ }
    root.appendChild(await teamsSheet());
    return root;
  });

  async function teamsSheet() {
    let d;
    try { d = await Lab.api("/api/v1/lab/teams"); } catch (e) { return h("div"); }
    return h("section", { class: "sheet" },
      h("div", { class: "sheet-head" }, h("div", null, h("h2", { text: "Competition research teams" }),
        h("p", { html: 'The rule-based Ideator and Optimizer pairs that run in <a href="#/competition">Competition</a>. Ideators propose from balanced template families; optimizers diagnose failing components before changing them.' }))),
      h("div", { class: "team-cols" }, d.teams.map((t) => h("div", { class: "team-card" },
        h("h3", { text: t.name }),
        h("p", { class: "small", style: { margin: "0 0 4px" } }, h("b", { text: t.ideator.name + " " }), t.ideator.role),
        h("p", { class: "small", style: { margin: "0 0 10px" } }, h("b", { text: t.optimizer.name + " " }), t.optimizer.role, h("br"), h("span", { class: "muted", text: "Watches for: " + t.optimizer.specialty })),
        h("ul", { class: "reasons" }, t.ideator.templates.map((x) => h("li", null, h("b", { text: x.name }), x.parametric ? h("span", { class: "faint", text: " (randomised windows)" }) : null, h("br"), h("span", { class: "muted", text: x.rationale }))))))));
  }
})();
