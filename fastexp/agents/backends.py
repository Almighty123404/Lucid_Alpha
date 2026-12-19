"""Agent backends: Claude (Messages API tool-use loop) and a deterministic offline planner.

Both backends drive the same tools (`fastexp.agents.tools`) and emit the same
event stream, so the frontend, CLI and tests do not care which one ran.

- ClaudeBackend: a manual tool-use loop on the Anthropic Messages API. The loop
  is ours (not the SDK tool runner) because the session enforces a simulation
  budget, a step cap and a stop button between tool calls, and streams every
  step to the UI.
- OfflineBackend: no network, no API key. A scripted planner per persona that
  reuses the repository's own Ideator templates and rule-based Optimizer. It
  keeps the agent features usable in CI, air-gapped machines and demos.
"""
from __future__ import annotations

import json
import os
import re

from .tools import call_tool, summarize_result, tool_specs

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class StopRequested(Exception):
    pass


# --------------------------------------------------------------------------
# credentials / availability
# --------------------------------------------------------------------------
def anthropic_status():
    """Whether the Claude backend can run here: SDK installed + some credential."""
    try:
        import anthropic  # noqa: F401
    except Exception:
        return {"available": False, "reason": "the 'anthropic' package is not installed",
                "model": agent_model()}
    has_env = any(os.environ.get(k) for k in (
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
        "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE"))
    cfg = os.path.join(os.path.expanduser("~"), ".config", "anthropic")
    has_profile = os.path.isdir(cfg) and bool(os.listdir(cfg))
    if not (has_env or has_profile):
        return {"available": False, "model": agent_model(),
                "reason": "no Anthropic credentials (run `ant auth login` or set ANTHROPIC_API_KEY)"}
    return {"available": True, "model": agent_model()}


def agent_model():
    return os.environ.get("LUCID_AGENT_MODEL", DEFAULT_MODEL)


def resolve_backend(name):
    name = (name or "auto").lower()
    if name not in ("auto", "anthropic", "claude", "offline"):
        raise ValueError("backend must be one of auto, anthropic, offline")
    if name == "offline":
        return "offline"
    if name in ("anthropic", "claude"):
        st = anthropic_status()
        if not st["available"]:
            raise ValueError(f"Claude backend unavailable: {st['reason']}")
        return "anthropic"
    return "anthropic" if anthropic_status()["available"] else "offline"


def make_backend(name, **kw):
    kind = resolve_backend(name)
    return ClaudeBackend(**kw) if kind == "anthropic" else OfflineBackend()


# --------------------------------------------------------------------------
# shared tool execution (one place emits tool_call / tool_result events)
# --------------------------------------------------------------------------
def run_tool(session, name, args, call_id=None):
    session.check_stop()
    call_id = call_id or f"call_{session.next_call_id()}"
    if name not in session.persona.tools:
        ok, result = False, {"error": f"tool '{name}' is not available to the "
                                      f"{session.persona.name} persona"}
        session.emit("tool_call", id=call_id, name=name, input=args)
    else:
        session.emit("tool_call", id=call_id, name=name, input=args)
        ok, result = call_tool(session.ctx, name, args)
    session.emit("tool_result", id=call_id, name=name, ok=ok,
                 summary=summarize_result(name, ok, result), data=result)
    return ok, result


# --------------------------------------------------------------------------
# Claude backend
# --------------------------------------------------------------------------
class ClaudeBackend:
    kind = "anthropic"

    def __init__(self, model=None, effort=None, client=None, max_tokens=16000):
        self.model = model or agent_model()
        self.effort = effort or os.environ.get("LUCID_AGENT_EFFORT", "high")
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _request(self, session):
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=session.persona.system_prompt(),
            tools=tool_specs(session.persona.tools),
            messages=session.messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},  # tools + system prompt are stable per persona
        )
        if self.model.startswith(("claude-opus-5", "claude-fable-5", "claude-sonnet-5-5")):
            # Server-side refusal fallback: a policy decline is retried on the
            # model's default fallback inside the same call.
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        return self.client.beta.messages.create(**kwargs)

    def run_turn(self, session):
        """Continue the conversation until Claude stops calling tools."""
        import anthropic
        for _ in range(session.max_steps):
            session.check_stop()
            try:
                resp = self._request(session)
            except anthropic.AuthenticationError:
                raise RuntimeError("Anthropic authentication failed: check ANTHROPIC_API_KEY "
                                   "or run `ant auth login`")
            except anthropic.RateLimitError:
                raise RuntimeError("Anthropic rate limit reached after retries; try again shortly")
            except anthropic.APIStatusError as exc:
                raise RuntimeError(f"Anthropic API error {exc.status_code}: {exc.message}")
            except anthropic.APIConnectionError:
                raise RuntimeError("could not reach the Anthropic API (network error)")
            session.add_usage(getattr(resp, "usage", None))
            # Append the full content (thinking + tool_use blocks must round-trip).
            session.messages.append({"role": "assistant", "content": resp.content})
            texts, calls = [], []
            for block in resp.content:
                btype = getattr(block, "type", None)
                if btype == "thinking" and getattr(block, "thinking", ""):
                    session.emit("thinking", text=block.thinking)
                elif btype == "text" and block.text.strip():
                    texts.append(block.text)
                elif btype == "tool_use":
                    calls.append(block)
            if texts:
                session.emit("assistant", text="\n\n".join(texts))
            if resp.stop_reason == "refusal":
                raise RuntimeError("the model declined this request")
            if resp.stop_reason == "pause_turn":
                continue
            if resp.stop_reason == "max_tokens" and not calls:
                session.emit("assistant", text="(response truncated at the token limit)")
                return "\n\n".join(texts)
            if not calls:
                return "\n\n".join(texts)
            results = []
            for block in calls:
                args = block.input if isinstance(block.input, dict) else {}
                ok, result = run_tool(session, block.name, args, call_id=block.id)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(result, default=str)[:20000],
                                "is_error": not ok})
            session.messages.append({"role": "user", "content": results})
        session.messages.append({"role": "user", "content": (
            "Step limit reached. Do not call more tools; write your final report now.")})
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            system=session.persona.system_prompt(), tools=tool_specs(session.persona.tools),
            messages=session.messages, tool_choice={"type": "none"},
            output_config={"effort": self.effort})
        session.add_usage(getattr(resp, "usage", None))
        session.messages.append({"role": "assistant", "content": resp.content})
        text = "\n\n".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        if text:
            session.emit("assistant", text=text)
        return text

    def start(self, session, goal):
        session.messages.append({"role": "user", "content": session.opening_message(goal)})
        return self.run_turn(session)

    def follow_up(self, session, text):
        session.messages.append({"role": "user", "content": text})
        return self.run_turn(session)


# --------------------------------------------------------------------------
# Offline backend (deterministic, no network)
# --------------------------------------------------------------------------
_EXPR_START = re.compile(r"-?\s*[A-Za-z_][A-Za-z0-9_]*\s*\(")


def extract_expressions(text):
    """Pull candidate FASTEXPR expressions out of free text (backticks first)."""
    if not text:
        return []
    found = [m.strip() for m in re.findall(r"`([^`]+)`", text) if "(" in m]
    if found:
        return found
    out = []
    for m in _EXPR_START.finditer(text):
        i, depth, j = m.start(), 0, m.start()
        while j < len(text):
            c = text[j]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    j += 1
                    # absorb trailing binary arithmetic: "... ) / assets", "... ) * rank(x)"
                    tail = re.match(r"\s*[-+*/]\s*(-?[A-Za-z_][A-Za-z0-9_]*(\([^()]*\))?|\d+(\.\d+)?)",
                                    text[j:])
                    while tail:
                        j += tail.end()
                        tail = re.match(r"\s*[-+*/]\s*(-?[A-Za-z_][A-Za-z0-9_]*(\([^()]*\))?|\d+(\.\d+)?)",
                                        text[j:])
                    break
            j += 1
        if depth == 0 and j > i:
            out.append(text[i:j].strip())
    out.sort(key=len, reverse=True)
    uniq = []
    for e in out:
        if not any(e in u for u in uniq):
            uniq.append(e)
    return uniq


_TOPIC_WORDS = {
    "sentiment": ("sentiment", "news", "buzz", "media", "attention"),
    "fundamental": ("quality", "ebitda", "earning", "leverage", "debt", "margin", "sales",
                    "fundamental", "value", "profit"),
    "reversal": ("reversal", "mean reversion", "mean-reversion", "bounce", "short-term", "volume"),
    "options": ("option", "skew", "implied", "iv", "volatility", "vol"),
    "momentum": ("momentum", "trend", "drift"),
}


def _template_score(goal, tpl):
    g = (goal or "").lower()
    blob = (tpl["name"] + " " + tpl["hypothesis"] + " " + tpl["expression"]).lower()
    score = 0
    for words in _TOPIC_WORDS.values():
        if any(w in g for w in words):
            score += sum(1 for w in words if w in blob)
    return score


def _rank_key(res):
    if not res or res.get("error"):
        return (-1, -99.0, -99.0)
    gates = res.get("gates", {})
    return (sum(1 for g in gates.values() if g.get("pass")),
            float(res.get("metrics", {}).get("fitness") or -99),
            float(res.get("metrics", {}).get("sharpe") or -99))


class OfflineBackend:
    kind = "offline"

    def start(self, session, goal):
        session.emit("assistant", text=(
            "Running the offline planner (no language model connected). It follows a fixed "
            f"{session.persona.name} playbook over the same pipeline tools."))
        fn = getattr(self, f"_{session.persona.id}")
        return fn(session, goal)

    def follow_up(self, session, text):
        return self.start(session, text)

    # -- researcher ------------------------------------------------------
    def _candidates(self, session, goal):
        ctx_exprs = extract_expressions(goal)
        if session.context.get("expression") and session.context["expression"] not in ctx_exprs:
            ctx_exprs.append(session.context["expression"])
        ok, tpls = run_tool(session, "list_templates", {"seed": session.ctx.seed})
        research = tpls.get("research_templates", []) if ok else []
        ranked = sorted(research, key=lambda t: -_template_score(goal, t))
        cands = [{"expression": e, "hypothesis": "User-supplied expression.", "name": "user"}
                 for e in ctx_exprs]
        for t in ranked:
            if len(cands) >= 3:
                break
            cands.append(t)
        return cands

    def _simulate_best(self, session, cands):
        best = None
        for c in cands:
            if session.ctx.budget_left() <= 0:
                break
            ok, v = run_tool(session, "validate_expression", {"expression": c["expression"]})
            if not ok or not v.get("valid") or v.get("duplicate_of"):
                continue
            session.emit("assistant", text=f"Hypothesis ({c['name']}): {c['hypothesis']}")
            ok, res = run_tool(session, "simulate_alpha", {"expression": c["expression"]})
            if ok and _rank_key(res) > _rank_key(best[1] if best else None):
                best = (c["expression"], res)
        return best

    def _improve(self, session, best, rounds=3):
        tried = set()
        while best and not best[1].get("passed") and session.ctx.budget_left() > 0 and rounds > 0:
            rounds -= 1
            ok, fx = run_tool(session, "suggest_fixes", {"run_id": best[1]["run_id"], "limit": 6})
            fixes = [f for f in (fx.get("fixes", []) if ok else []) if f["expression"] not in tried]
            if not fixes:
                break
            improved = False
            for f in fixes[:2]:
                if session.ctx.budget_left() <= 0:
                    break
                tried.add(f["expression"])
                session.emit("assistant", text=f"Trying fix: {f['action']}. {f['hypothesis']}")
                ok, res = run_tool(session, "simulate_alpha", {"expression": f["expression"]})
                if ok and _rank_key(res) > _rank_key(best[1]):
                    best, improved = (f["expression"], res), True
                    break
            if not improved:
                break
        return best

    def _report(self, session, best, title):
        if not best:
            text = (f"**{title}**\n\nNo candidate produced a usable simulation "
                    f"({session.ctx.simulations_used} simulations used).")
            session.set_best(None, None)
            return text
        expr, res = best
        promo = None
        if res.get("passed"):
            ok, promo = run_tool(session, "check_promotion", {"run_id": res["run_id"]})
            promo = promo if ok else None
        m = res.get("metrics", {})
        failed = res.get("failed") or []
        lines = [f"**{title}**", "",
                 f"Best expression: `{expr}` (run `{res['run_id']}`, {res.get('status')}).",
                 f"Sharpe {m.get('sharpe')}, Fitness {m.get('fitness')}, "
                 f"Turnover {m.get('turnover_pct')}%, Drawdown {m.get('drawdown_pct')}%."]
        if failed:
            lines.append(f"Failing gates: {', '.join(failed)}.")
        else:
            lines.append("All frozen gates pass.")
        if res.get("dsr") is not None:
            lines.append(f"Deflated Sharpe {res['dsr']} over {res.get('n_trials')} logged trials.")
        if res.get("expected_real"):
            er = res["expected_real"]
            lines.append(f"Expected-real (calibrated) Sharpe {er.get('sharpe')}, "
                         f"Fitness {er.get('fitness')}.")
        if promo is not None:
            verdict = "eligible for promotion" if promo.get("eligible") else "not eligible for promotion"
            reasons = "; ".join(promo.get("reasons", [])) or "no blocking reasons"
            lines.append(f"Promotion check: {verdict} ({reasons}).")
        lines.append(f"\n{session.ctx.simulations_used} of {session.ctx.max_simulations} "
                     "simulations used. Results are on synthetic data and optimistic.")
        session.set_best(expr, res.get("run_id"))
        return "\n".join(lines)

    def _researcher(self, session, goal):
        if session.ctx.budget_left() <= 0:
            text = "The simulation budget for this session is used up. Start a new session to keep researching."
            session.emit("assistant", text=text)
            return text
        run_tool(session, "get_gate_thresholds", {})
        best = self._simulate_best(session, self._candidates(session, goal))
        best = self._improve(session, best)
        return self._report(session, best, "Research summary")

    # -- optimizer -------------------------------------------------------
    def _optimizer(self, session, goal):
        # Expressions named in this turn win over the session's starting context,
        # so a follow-up like "now try `x`" optimizes x.
        exprs = extract_expressions(goal)
        if session.context.get("expression") and session.context["expression"] not in exprs:
            exprs.append(session.context["expression"])
        best, problem = None, None
        for e in exprs:
            ok, v = run_tool(session, "validate_expression", {"expression": e})
            if not ok or not v.get("valid"):
                problem = f"`{e}` is not a valid expression: {v.get('error')}"
                continue
            ok, res = run_tool(session, "simulate_alpha", {"expression": e})
            if ok:
                best = (e, res)
            else:
                problem = res.get("error")
            break
        if not best:
            text = problem or ("I need an expression to optimize. Put it in backticks, e.g. "
                               "`-ts_zscore(returns, 5)`, or start this session from the editor.")
            session.emit("assistant", text=text)
            return text
        best = self._improve(session, best, rounds=max(1, session.ctx.max_simulations))
        return self._report(session, best, "Optimization summary")

    # -- auditor ---------------------------------------------------------
    def _auditor(self, session, goal):
        rid = session.context.get("run_id")
        if not rid:
            m = re.search(r"\b(\d{8}T\d{6}Z?[-_][0-9a-f]{6,})\b", goal or "")
            rid = m.group(1) if m else None
        if not rid:
            ok, runs = run_tool(session, "list_runs", {"limit": 5})
            rid = runs["runs"][0]["run_id"] if ok and runs.get("runs") else None
        if not rid:
            text = "There are no runs to audit yet. Run a simulation first."
            session.emit("assistant", text=text)
            return text
        ok, run = run_tool(session, "get_run", {"run_id": rid})
        if not ok:
            return f"Could not load run {rid}: {run.get('error')}"
        run_tool(session, "get_gate_thresholds", {})
        promo = None
        if rid in session.ctx.reps:
            ok, promo = run_tool(session, "check_promotion", {"run_id": rid})
        m, gates = run.get("metrics", {}), run.get("gates", {})
        yearly = [v for v in run.get("yearly_sharpe", {}).values() if isinstance(v, (int, float))]
        issues = []
        failed = [k for k, g in gates.items() if not g.get("pass")]
        if failed:
            issues.append(f"fails gates: {', '.join(failed)}")
        sh = m.get("sharpe") or 0
        if not failed and sh < 1.25 * 1.15:
            issues.append(f"Sharpe {sh} clears the 1.25 gate by less than 15%")
        if len(yearly) >= 2 and sum(1 for y in yearly if y > 1.0) == 1:
            issues.append("a single year carries most of the result")
        if len(yearly) >= 2 and yearly[-1] < yearly[0] - 1.0:
            issues.append("the yearly Sharpe is decaying")
        extra = run.get("extra", {})
        er = extra.get("expected_real_sharpe")
        if er is not None and er < 1.25:
            issues.append(f"expected-real Sharpe {er} is below the gate after calibration")
        if extra.get("dsr") is not None and extra["dsr"] < 0.95:
            issues.append(f"Deflated Sharpe probability {extra['dsr']} is below 0.95")
        if promo and not promo.get("eligible"):
            issues.append("promotion block: " + "; ".join(promo.get("reasons", [])))
        verdict = "REJECT" if failed else ("HOLD" if issues else "PROMOTE")
        lines = [f"**Audit of run `{rid}`: {verdict}**", "",
                 f"Status {run.get('status')}, Sharpe {sh}, Fitness {m.get('fitness')}, "
                 f"Turnover {m.get('turnover_pct')}%, Drawdown {m.get('drawdown_pct')}%."]
        lines += [f"- {i}" for i in issues] or ["- No fragility flags found."]
        session.set_best(run.get("expression"), rid)
        return "\n".join(lines)

    # -- copilot ---------------------------------------------------------
    def _copilot(self, session, goal):
        g = (goal or "").lower()
        parts = []
        if any(w in g for w in ("gate", "threshold", "cutoff", "pass", "sub-universe", "subuniverse")):
            ok, th = run_tool(session, "get_gate_thresholds", {})
            if ok:
                parts.append("Frozen gates (v%s): %s. Sub-universe cutoff: %s." % (
                    th["gate_version"],
                    ", ".join(f"{k}={v}" for k, v in th["gates"].items()),
                    th["subuniverse_formula"]))
        if any(w in g for w in ("field", "data", "dataset")):
            ok, fl = run_tool(session, "list_fields", {})
            if ok:
                parts.append("Fields: " + ", ".join(f["name"] for f in fl["matrix_fields"][:40]) + " ...")
        words = [w for w in re.findall(r"[a-z_]{3,}", g)
                 if w not in ("the", "and", "which", "what", "does", "help", "with", "for", "how")]
        hint = {"turnover": "decay", "smooth": "decay", "concentration": "truncate",
                "sector": "group", "industry": "group", "neutral": "group",
                "momentum": "ts_mean", "reversal": "ts_zscore", "volatility": "std",
                "rank": "rank", "lag": "ts_delay", "fill": "backfill", "sparse": "backfill",
                "vector": "vec_", "news": "vec_", "trade": "trade_when", "condition": "trade_when"}
        queries = []
        for w in words:
            if w in hint and hint[w] not in queries:
                queries.append(hint[w])
        from fastexp.registry import OPERATORS
        op_names = {o["name"] for o in OPERATORS}
        for w in words:
            if w in op_names and w not in queries:
                queries.append(w)
        ops = {}
        for q in queries[:4]:
            ok, res = run_tool(session, "list_operators", {"query": q})
            for o in (res.get("operators", []) if ok else []):
                ops[o["name"]] = o
        if ops:
            parts.append("Relevant operators:\n" + "\n".join(
                f"- `{o['sig']}`: {o['doc']}" for o in list(ops.values())[:8]))
        for e in extract_expressions(goal)[:1]:
            ok, v = run_tool(session, "validate_expression", {"expression": e})
            if ok:
                parts.append(f"`{e}` is " + ("valid." if v.get("valid") else f"invalid: {v.get('error')}"))
        if not parts:
            parts.append("I couldn't match that to operators, fields or gates. Try naming an "
                         "operator, a field, or a gate.")
        return "\n\n".join(parts)
