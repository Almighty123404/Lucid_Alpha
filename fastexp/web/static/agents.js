/* Lucid Alpha Agents panel: reference client for /api/v1/agents (see fastexp/agents/api.py).
 * Deep links: /agents?persona=optimizer&expr=<expression>&run_id=<id>&goal=<text>&autostart=1
 */
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var state = { persona: "researcher", personas: [], session: null, ws: null, runs: {}, best: null };

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  // Minimal, safe Markdown: escape first, then `code` and **bold**.
  function md(s) {
    return esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  }

  async function api(method, url, body) {
    var res = await fetch(url, {
      method: method, headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    var data = await res.json().catch(function () { return {}; });
    if (!res.ok) {
      var msg = data.error || (data.detail && JSON.stringify(data.detail)) || ("HTTP " + res.status);
      throw new Error(msg);
    }
    return data;
  }

  function setStatus(s) {
    var el = $("ag-status");
    el.textContent = s.toLowerCase();
    el.className = "ag-pill" + (s === "RUNNING" || s === "QUEUED" ? " warn" : s === "ERROR" ? " err" : s === "IDLE" || s === "DONE" ? " ok" : "");
    var busy = s === "RUNNING" || s === "QUEUED";
    $("ag-start").disabled = busy;
    $("ag-stop").disabled = !busy;
    $("ag-followup").hidden = s !== "IDLE";
  }

  function renderPersonas() {
    var box = $("ag-personas");
    box.innerHTML = "";
    state.personas.forEach(function (p) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "ag-persona";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", p.id === state.persona ? "true" : "false");
      b.innerHTML = "<strong>" + esc(p.name) + "</strong><span>" + esc(p.description) + "</span>";
      b.onclick = function () { state.persona = p.id; renderPersonas(); };
      box.appendChild(b);
    });
    var p = state.personas.filter(function (x) { return x.id === state.persona; })[0];
    var st = $("ag-starters");
    st.innerHTML = "";
    (p ? p.starter_prompts : []).forEach(function (t) {
      var c = document.createElement("button");
      c.type = "button";
      c.className = "ag-chip";
      c.textContent = t;
      c.onclick = function () { $("ag-goal").value = t; $("ag-goal").focus(); };
      st.appendChild(c);
    });
  }

  function clearTimeline() {
    $("ag-timeline").innerHTML = "";
    $("ag-runs").innerHTML = "";
    state.runs = {};
    state.best = null;
  }

  function add(cls, html) {
    var tl = $("ag-timeline");
    var li = document.createElement("li");
    li.className = cls;
    li.innerHTML = html;
    tl.appendChild(li);
    tl.scrollTop = tl.scrollHeight;
    return li;
  }

  function renderRun(ev) {
    state.runs[ev.run_id] = ev;
    var m = ev.metrics || {};
    var a = document.createElement(ev.dashboard ? "a" : "div");
    a.className = "ag-run " + esc(ev.status);
    a.id = "run-" + ev.run_id;
    if (ev.dashboard) { a.href = ev.dashboard; a.target = "_blank"; a.rel = "noopener"; }
    a.innerHTML = "<strong>" + esc(ev.status) + "</strong> · Sharpe " + esc(m.sharpe) + " · Fitness " + esc(m.fitness) +
      (ev.expression ? "<code title=\"" + esc(ev.expression) + "\">" + esc(ev.expression) + "</code>" : "") +
      "<small class=\"ag-dim\">" + esc(ev.run_id) + "</small>";
    $("ag-runs").appendChild(a);
  }

  var toolNodes = {};
  function onEvent(ev) {
    switch (ev.type) {
      case "session":
        add("ag-ev-status", "session " + esc(ev.id) + " · " + esc(ev.persona) + " · " + esc(ev.backend) +
          " · budget " + esc(ev.limits.max_simulations) + " sims");
        break;
      case "status": setStatus(ev.status); break;
      case "user": add("ag-ev-user", md(ev.text)); break;
      case "assistant": add("ag-ev-assistant", md(ev.text)); break;
      case "thinking": add("ag-ev-thinking", esc(ev.text)); break;
      case "tool_call":
        toolNodes[ev.id] = add("ag-ev-tool", "<b>" + esc(ev.name) + "</b> " + esc(JSON.stringify(ev.input)) + " …");
        break;
      case "tool_result": {
        var li = toolNodes[ev.id] || add("ag-ev-tool", "");
        li.className = "ag-ev-tool" + (ev.ok ? "" : " bad");
        li.innerHTML = "<details><summary><b>" + esc(ev.name) + "</b> → " + esc(ev.summary) + "</summary><pre>" +
          esc(JSON.stringify(ev.data, null, 2)) + "</pre></details>";
        break;
      }
      case "run": renderRun(ev); break;
      case "final":
        add("ag-ev-final", md(ev.text || "(no report)") + "\n\n<span class=\"ag-dim\">" +
          esc(ev.simulations_used) + " simulations · " + esc(ev.backend) +
          (ev.usage && ev.usage.output_tokens ? " · " + esc(ev.usage.input_tokens) + " in / " + esc(ev.usage.output_tokens) + " out tokens" : "") +
          "</span>");
        if (ev.best && ev.best.run_id) {
          var el = document.getElementById("run-" + ev.best.run_id);
          if (el) el.classList.add("best");
        }
        loadSessions();
        break;
      case "error": add("ag-ev-error", esc(ev.text)); break;
      case "done": setStatus(ev.status); loadSessions(); break;
    }
  }

  function connect(sid) {
    if (state.ws) { try { state.ws.close(); } catch (e) { /* ignore */ } }
    toolNodes = {};
    var proto = location.protocol === "https:" ? "wss" : "ws";
    var ws = new WebSocket(proto + "://" + location.host + "/api/v1/ws/agents/" + sid);
    ws.onmessage = function (m) { var ev = JSON.parse(m.data); if (ev.type !== "ping") onEvent(ev); };
    ws.onerror = function () { add("ag-ev-error", "live stream disconnected"); };
    state.ws = ws;
  }

  async function start() {
    var body = {
      goal: $("ag-goal").value.trim(),
      persona: state.persona,
      backend: $("ag-engine").value,
      max_simulations: parseInt($("ag-sims").value, 10) || 0,
      max_steps: parseInt($("ag-steps").value, 10) || 12,
      seed: parseInt($("ag-seed").value, 10) || 11,
      context: {},
    };
    if ($("ag-expr").value.trim()) body.context.expression = $("ag-expr").value.trim();
    if ($("ag-run").value.trim()) body.context.run_id = $("ag-run").value.trim();
    clearTimeline();
    setStatus("QUEUED");
    try {
      var r = await api("POST", "/api/v1/agents/sessions", body);
      state.session = r.session_id;
      connect(r.session_id);
      loadSessions();
    } catch (e) {
      add("ag-ev-error", "could not start: " + esc(e.message));
      setStatus("ERROR");
    }
  }

  async function loadSessions() {
    try {
      var r = await api("GET", "/api/v1/agents/sessions");
      var box = $("ag-sessions");
      if (!r.sessions.length) { box.textContent = "No sessions yet."; return; }
      box.innerHTML = "";
      r.sessions.forEach(function (s) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "ag-session";
        b.innerHTML = "<span>" + esc((s.goal || s.context.expression || s.context.run_id || "").slice(0, 60)) +
          "</span><small>" + esc(s.persona) + " · " + esc(s.status.toLowerCase()) + "</small>";
        b.onclick = function () { clearTimeline(); state.session = s.session_id; connect(s.session_id); };
        box.appendChild(b);
      });
    } catch (e) { /* server without agents */ }
  }

  async function init() {
    try {
      var info = await api("GET", "/api/v1/agents");
      state.personas = info.personas;
      var c = info.backends.anthropic;
      var pill = $("ag-backend");
      pill.textContent = c.available ? "Claude · " + c.model : "Offline planner";
      pill.className = "ag-pill " + (c.available ? "ok" : "warn");
      pill.title = c.available ? "Claude backend ready" : (c.reason || "");
      if (!c.available) $("ag-engine").querySelector("option[value=anthropic]").disabled = true;
    } catch (e) {
      $("ag-backend").textContent = "agent layer unavailable";
      $("ag-backend").className = "ag-pill err";
      return;
    }
    var q = new URLSearchParams(location.search);
    if (q.get("persona")) state.persona = q.get("persona");
    if (q.get("expr")) $("ag-expr").value = q.get("expr");
    if (q.get("run_id")) $("ag-run").value = q.get("run_id");
    if (q.get("goal")) $("ag-goal").value = q.get("goal");
    renderPersonas();
    loadSessions();
    if (q.get("autostart") === "1") start();
  }

  $("ag-start").onclick = start;
  $("ag-stop").onclick = function () {
    if (state.session) api("POST", "/api/v1/agents/sessions/" + state.session + "/stop").catch(function () {});
  };
  $("ag-followup").onsubmit = async function (e) {
    e.preventDefault();
    var t = $("ag-followup-text").value.trim();
    if (!t || !state.session) return;
    $("ag-followup-text").value = "";
    try { await api("POST", "/api/v1/agents/sessions/" + state.session + "/message", { text: t }); }
    catch (err) { add("ag-ev-error", esc(err.message)); }
  };
  init();
})();
