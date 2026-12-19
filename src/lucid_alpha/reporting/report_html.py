"""The static five-screen HTML report."""
import os
import numpy as np

from .series import _cum, _drawdown_pct, _rolling_sharpe, build_series_arrays


# --------------------------------------------------------------------------
# Minimal SVG chart helpers (zero external deps, deterministic)
# --------------------------------------------------------------------------
def _svg_line(series_list, width=640, height=200, names=None, title="", x=None):
    """series_list: list of 1-D arrays to overlay; names optional labels."""
    import html as _html
    series = [np.asarray(s, dtype=np.float64).ravel() for s in series_list]
    series = [s for s in series if s.size]  # errored runs carry no PnL
    if not series:
        return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
                f'preserveAspectRatio="none" style="width:100%;height:{height}px">'
                f'<rect width="100%" height="100%" fill="#fff"/>'
                f'<text x="6" y="12" font-size="11" fill="#333">{_html.escape(title)}</text>'
                f'<text x="6" y="30" font-size="11" fill="#999">no data</text></svg>')
    flat = [v for s in series for v in np.where(np.isfinite(s), s, np.nan)]
    flat = [v for v in flat if not np.isnan(v)]
    if not flat:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = float(min(flat)), float(max(flat))
        if hi - lo < 1e-12:
            hi = lo + 1.0
    pad = (hi - lo) * 0.05
    lo, hi = lo - pad, hi + pad
    n = max(len(s) for s in series)
    xs = np.linspace(0, width, n)
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]

    def _pts(s, col):
        y = np.interp(xs, np.arange(len(s)), np.where(np.isfinite(s), s, np.nan))
        y = (hi - y) / (hi - lo) * (height - 10) + 5
        parts = []
        for xx, yy in zip(xs, y):
            if np.isnan(yy):
                parts.append("")
            else:
                parts.append(f"{xx:.1f},{yy:.1f}")
        joined = " ".join(p for p in parts if p)
        return f'<polyline fill="none" stroke="{col}" stroke-width="1.5" points="{joined}"/>'

    body = "\n".join(_pts(s, cols[i % len(cols)]) for i, s in enumerate(series))
    legend = ""
    if names:
        legend = "".join(
            f'<text x="{(10 + i * 120)}" y="{height - 2}" font-size="10" fill="{cols[i % len(cols)]}">{_html.escape(str(n))}</text>'
            for i, n in enumerate(names))
    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
            f'preserveAspectRatio="none" style="width:100%;height:{height}px">'
            f'<rect width="100%" height="100%" fill="#fff"/>'
            f'<text x="6" y="12" font-size="11" fill="#333">{_html.escape(title)}</text>'
            f'{body}{legend}</svg>')


# --------------------------------------------------------------------------
# HTML report (5 screens)
# --------------------------------------------------------------------------
def _criteria_table(rep):
    rows = []
    for name, c in rep.get("criteria", {}).items():
        mark = "PASS" if c["pass"] else "FAIL"
        rows.append(f"<tr><td>{name}</td><td>{c['value']}</td>"
                    f"<td>{c['requirement']}</td><td class='{'pass' if c['pass'] else 'fail'}'>{mark}</td></tr>")
    return "".join(rows)


def _screen1(rep, extra):
    m = rep.get("metrics", {})
    decision = "BLOCKED" if not rep.get("passed") else "PASS"
    extra_rows = ""
    if extra:
        for k, v in extra.items():
            if isinstance(v, dict):
                continue
            extra_rows += f"<tr><td>{k}</td><td>{v}</td><td>—</td><td class='info'>INFO</td></tr>"
    return f"""<section><h2>1. Executive Summary</h2>
<table><tr><th>Metric</th><th>Value</th><th>Requirement</th><th>Status / Lens</th></tr>
{extra_rows}{_criteria_table(rep)}
<tr><td colspan='3' class='final'><strong>FINAL DECISION</strong></td>
<td class='{'pass' if rep.get('passed') else 'fail'}'><strong>{decision}</strong></td></tr>
</table></section>"""


def _screen2(rep, a):
    raw_cum = _cum(a["raw"]); cost_cum = _cum(a["cost"])
    overlay = _svg_line([raw_cum, cost_cum] + ([a["hf"]] if a["hf"] is not None else []),
                        names=["Raw PnL", "Cost Lens"] + (["HF Diagnostic"] if a["hf"] is not None else []),
                        title="Cumulative PnL (multi-lens)")
    dd = _svg_line([_drawdown_pct(raw_cum, a.get("invested"))], names=["Drawdown"], title="Underwater drawdown (%)")
    rs63 = _rolling_sharpe(a["raw"], 63); rs252 = _rolling_sharpe(a["raw"], 252)
    rsh = _svg_line([rs63, rs252], names=["63d", "252d"], title="Rolling Sharpe")
    to = _svg_line([a["turnover"] * 100.0], names=["Turnover"], title="Daily turnover (%)")
    return f"""<section><h2>2. Equity &amp; PnL Dynamics</h2>
{overlay}<div class='chart'>{dd}</div><div class='chart'>{rsh}</div><div class='chart'>{to}</div></section>"""


def _screen3(rep, a):
    exp = _svg_line([a["gross"], a["longs"], a["shorts"], a["net"]],
                    names=["Gross", "Long", "Short", "Net"], title="Exposure")
    conc = _svg_line([a["conc"] * 100.0], names=["Concentration"], title="Weight concentration (%)")
    active = _svg_line([a["active"]], names=["Active"], title="Active names")
    return f"""<section><h2>3. Portfolio Behaviour &amp; Microstructure</h2>
<div class='chart'>{exp}</div><div class='chart'>{conc}</div><div class='chart'>{active}</div></section>"""


def _screen4(rep):
    risk = rep.get("risk") or {}
    hist = risk.get("hist", {})
    rows = "".join(
        f"<tr><td>{k}</td><td>{v.get('var', '')}</td><td>{v.get('es', '')}</td></tr>"
        for k, v in hist.items())
    return f"""<section><h2>4. Risk &amp; Stress</h2>
<table><tr><th>Quantile</th><th>Historical VaR</th><th>Historical ES</th></tr>{rows}</table></section>"""


def _screen5(real_pairs):
    if not real_pairs:
        return "<section><h2>5. Sim-vs-Real Calibration</h2><p>No paired Brain data supplied.</p></section>"
    rows = "".join(
        f"<tr><td>{p.get('metric','')}</td><td>{p.get('sim','')}</td>"
        f"<td>{p.get('real','')}</td><td>{p.get('bias','')}</td></tr>" for p in real_pairs)
    return f"""<section><h2>5. Sim-vs-Real Calibration</h2>
<table><tr><th>Metric</th><th>Sim</th><th>Real</th><th>Bias</th></tr>{rows}</table></section>"""


def render_report(run_dir, rep, extra=None, real_pairs=None):
    extra = extra or {}
    a = build_series_arrays(rep)
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Run {rep.get('dataset_id','')[:8]} — Fastexp</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse;margin:8px 0;width:100%}}
th,td{{border:1px solid #ddd;padding:6px 10px;text-align:right;font-size:13px}}
th{{background:#f4f4f4;text-align:left}}
td:first-child,th:first-child{{text-align:left}}
.pass{{color:#1a7f37;font-weight:600}}.fail{{color:#c62828;font-weight:600}}.info{{color:#555}}
.final{{text-align:right}}
.chart{{margin:12px 0}}section{{margin:24px 0}}h2{{border-bottom:1px solid #ccc;padding-bottom:4px}}</style></head><body>
<h1>Fastexp Run Report — {rep.get('run_id','')}</h1>
{_screen1(rep, extra)}
{_screen2(rep, a)}
{_screen3(rep, a)}
{_screen4(rep)}
{_screen5(real_pairs)}
</body></html>"""
    with open(os.path.join(run_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(html)
    return os.path.join(run_dir, "report.html")
