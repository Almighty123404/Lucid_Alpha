"""The interactive HTML dashboard."""
import json
import os
import numpy as np

from .manifest import _status
from .report_html import _svg_line
from .series import _cum, _drawdown_pct, _rolling_sharpe, build_series_arrays


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _wrap_chart(svg, name):
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{name}</title>"
            f"<style>body{{font-family:system-ui;margin:24px}}</style></head><body>{svg}</body></html>")


def _charts(a):
    raw_cum = _cum(a["raw"]); cost_cum = _cum(a["cost"])
    dd = _drawdown_pct(raw_cum, a.get("invested"))
    return {
        "equity_curve": _svg_line([raw_cum, cost_cum] + ([a["hf"]] if a["hf"] is not None else []),
                                  names=["Raw", "Cost"] + (["HF"] if a["hf"] is not None else []),
                                  title="Equity curve"),
        "drawdown": _svg_line([dd], names=["Drawdown"], title="Drawdown (%)"),
        "rolling_sharpe": _svg_line([_rolling_sharpe(a["raw"], 63), _rolling_sharpe(a["raw"], 252)],
                                    names=["63d", "252d"], title="Rolling Sharpe"),
        "turnover": _svg_line([a["turnover"] * 100.0], names=["Turnover"], title="Turnover (%)"),
        "exposures": _svg_line([a["gross"], a["longs"], a["shorts"], a["net"]],
                               names=["Gross", "Long", "Short", "Net"], title="Exposure"),
    }


# --------------------------------------------------------------------------
# Interactive dashboard (Phase 7) — read-only Plotly view over the same data
# --------------------------------------------------------------------------
def _js_arr(x):
    """JSON-safe list with non-finite -> None (Plotly treats nulls as gaps)."""
    return [None if (isinstance(v, float) and not np.isfinite(v)) else float(v)
            for v in np.asarray(x, dtype=np.float64)]


def _monthly_heatmap(dates, raw):
    """Sum daily PnL into a year x month matrix for the heatmap."""
    import datetime as _dt
    years, months = [], []
    for d in dates:
        try:
            y = int(d[:4]); m = int(d[5:7])
        except (ValueError, TypeError):
            y, m = 0, 0
        years.append(y); months.append(m)
    uy = sorted(set(y for y in years if y > 0))
    z = [[0.0] * 12 for _ in uy]
    for i, (y, m, p) in enumerate(zip(years, months, raw)):
        if y in uy and 1 <= m <= 12:
            z[uy.index(y)][m - 1] += float(p)
    return uy, z


_DASH_HEAD = """<!doctype html><html><head><meta charset="utf-8">
<title>Fastexp Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
:root{--bg-primary:#090D16;--bg-surface:#111726;--border-subtle:#1E293B;--pass:#10B981;--fail:#EF4444;--diag:#3B82F6;--warn:#F59E0B;--text:#CBD5E1;--muted:#8491A5}
*{box-sizing:border-box}body{font-family:Inter,system-ui,sans-serif;margin:0;background:var(--bg-primary);color:var(--text)}
header{background:#0B0E14;border-bottom:1px solid var(--border-subtle);color:#fff;padding:12px 20px}
header h1{margin:0;font-size:18px}header .sub{color:#9ca3af;font-size:12px}
.wrap{display:grid;grid-template-columns:210px 1fr;min-height:100vh}
nav{background:#0B0E14;border-right:1px solid var(--border-subtle);padding:12px 8px}
nav a{display:block;padding:8px 10px;color:var(--muted);text-decoration:none;border-radius:5px;font-size:12px}
nav a:hover,nav a.active{background:#182033;color:#93C5FD}
main{padding:16px;max-width:1400px;width:100%}
.card{background:var(--bg-surface);border:1px solid var(--border-subtle);border-radius:6px;padding:12px;margin-bottom:12px}
.card h2{font-size:13px;margin:0 0 10px;color:#F8FAFC;letter-spacing:.02em}
.chips{display:flex;flex-wrap:wrap;gap:10px}
.chip{padding:5px 9px;border-radius:4px;font-size:11px;font-weight:600;font-family:"JetBrains Mono","Fira Code",monospace}
.chip.pass{background:#063b2d;color:#6EE7B7}.chip.fail{background:#48151B;color:#FDA4AF}.chip.info{background:#172554;color:#93C5FD}
table{width:100%;border-collapse:collapse;font-size:11px;font-family:"JetBrains Mono","Fira Code",monospace}
th,td{padding:6px 8px;border-bottom:1px solid var(--border-subtle);text-align:right}
th:first-child,td:first-child{text-align:left}
.plot{width:100%;height:340px;background:var(--bg-surface)}
.decision{font-size:20px;padding:12px 18px;border-radius:10px;margin-top:12px;text-align:center}
.decision.pass{background:#063b2d;color:#6EE7B7}.decision.fail{background:#48151B;color:#FDA4AF}
.note{font-size:11px;color:var(--muted)}
@media(max-width:760px){.wrap{display:block}nav{display:flex;overflow:auto;gap:4px}nav a{white-space:nowrap}main{padding:10px}.plot{height:280px}}
</style></head><body>
"""


_DASH_FOOT = """</main></div>
<script>
const DATA = __DATA__;
const DARK = {paper_bgcolor:'#111726', plot_bgcolor:'#111726', font:{color:'#CBD5E1'},
  margin:{t:28,r:16,b:42,l:54}, xaxis:{gridcolor:'#1E293B', linecolor:'#334155',
  rangeslider:{visible:true, thickness:.08}}, yaxis:{gridcolor:'#1E293B', linecolor:'#334155'}};
function plot(id, data, layout){
  const el = document.getElementById(id);
  if(el && window.Plotly){
    const merged=Object.assign({}, DARK, layout||{});
    merged.xaxis=Object.assign({},DARK.xaxis,(layout||{}).xaxis||{});
    merged.yaxis=Object.assign({},DARK.yaxis,(layout||{}).yaxis||{});
    Plotly.newPlot(id, data, merged, {responsive:true, displaylogo:false, scrollZoom:true});
  }
}
function line(x, y, name, color, fill){
  return {x:x, y:y, name:name, type:'scatter', mode:'lines', line:{color:color, width:1.6},
          fill: fill||'none', hovertemplate:'%{y:.4f}<extra>'+name+'</extra>'};
}
const D = DATA;
const eq = [line(D.dates, D.raw_cum, 'Raw PnL', '#1f77b4'),
            line(D.dates, D.cost_cum, 'Cost Lens', '#d62728')];
if(D.hf_cum) eq.push(line(D.dates, D.hf_cum, 'HF Diagnostic', '#2ca02c'));
plot('eq', eq, {margin:{t:20}, showlegend:true, xaxis:{title:'Date'}, yaxis:{title:'Cumulative PnL'}});
plot('dd', [line(D.dates, D.drawdown, 'Drawdown %', '#c62828', 'tozeroy')], {margin:{t:20}, yaxis:{title:'%'}});
plot('rsh', [line(D.dates, D.rs63, '63d', '#1f77b4'), line(D.dates, D.rs252, '252d', '#d62728')], {margin:{t:20}, showlegend:true});
plot('to', [line(D.dates, D.turnover, 'Turnover %', '#1f77b4')], {margin:{t:20}, yaxis:{title:'%'}});
plot('exp', [line(D.dates, D.gross, 'Gross', '#111827'), line(D.dates, D.longs, 'Long', '#166534'),
            line(D.dates, D.shorts, 'Short', '#991b1b'), line(D.dates, D.net, 'Net', '#4f46e5')], {margin:{t:20}, showlegend:true});
plot('conc', [line(D.dates, D.conc, 'Concentration %', '#b45309')], {margin:{t:20}, yaxis:{title:'%'}});
plot('active', [line(D.dates, D.active, 'Active names', '#0f766e')], {margin:{t:20}});
plot('heat', [{z:D.hm_z, x:['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],
              y:D.hm_y, type:'heatmap', colorscale:'RdBu', reversescale:true, colorbar:{title:'PnL'}}],
     {margin:{t:20}, xaxis:{side:'top'}});
plot('year', [{x:D.year_x, y:D.year_y, type:'bar', marker:{color:'#4f46e5'}}], {margin:{t:20}, yaxis:{title:'Sharpe'}});
plot('hist', [{x:D.daily, type:'histogram', nbinsx:60, marker:{color:'#64748b'}}], {margin:{t:20}, xaxis:{title:'Daily PnL'}});
function activate(tab, write){
  document.querySelectorAll('nav a').forEach(x=>x.classList.toggle('active', x.dataset.t===tab));
  document.querySelectorAll('section.panel').forEach(s=>s.style.display=s.id===tab?'block':'none');
  if(write){ const u=new URL(location.href); u.searchParams.set('tab', tab); history.replaceState(null,'',u); }
}
document.querySelectorAll('nav a').forEach(a=>a.addEventListener('click',(e)=>{e.preventDefault();activate(a.dataset.t,true);}));
const initial=new URLSearchParams(location.search).get('tab')||'overview';
activate(['overview','equity','portfolio','risk','yearly'].includes(initial)?initial:'overview',false);
document.addEventListener('keydown',(e)=>{
  if(e.key>='1'&&e.key<='5'){e.preventDefault();activate(['overview','equity','portfolio','risk','yearly'][Number(e.key)-1],true);}
});
</script>
</body></html>"""


def render_dashboard(run_dir, rep, extra=None, real_pairs=None):
    a = build_series_arrays(rep)
    extra = extra or {}
    years, hm = _monthly_heatmap(a["dates"], a["raw"])
    data = {
        "run_id": rep.get("run_id", ""),
        "dates": a["dates"],
        "raw_cum": _js_arr(_cum(a["raw"])),
        "cost_cum": _js_arr(_cum(a["cost"])),
        "hf_cum": _js_arr(_cum(a["hf"])) if a["hf"] is not None else None,
        "drawdown": _js_arr(_drawdown_pct(_cum(a["raw"]), a.get("invested"))),
        "rs63": _js_arr(_rolling_sharpe(a["raw"], 63)),
        "rs252": _js_arr(_rolling_sharpe(a["raw"], 252)),
        "turnover": _js_arr(a["turnover"] * 100.0),
        "gross": _js_arr(a["gross"]), "longs": _js_arr(a["longs"]),
        "shorts": _js_arr(a["shorts"]), "net": _js_arr(a["net"]),
        "conc": _js_arr(a["conc"] * 100.0), "active": _js_arr(a["active"]),
        "hm_z": hm, "hm_y": [str(y) for y in years],
        "year_x": [r["year"] for r in rep.get("yearly", [])],
        "year_y": [r.get("sharpe", 0.0) for r in rep.get("yearly", [])],
        "daily": _js_arr(a["raw"]),
        "criteria": rep.get("criteria", {}),
        "metrics": rep.get("metrics", {}),
        "extra": extra,
        "passed": bool(rep.get("passed")),
        "status": _status(rep),
        "mode": rep.get("mode", ""),
        "dataset_id": (rep.get("dataset_id") or "")[:8],
    }
    chips = "".join(
        f'<span class="chip {"pass" if c.get("pass") else "fail"}">{k}: {c.get("value")}</span>'
        for k, c in rep.get("criteria", {}).items())
    extra_chips = "".join(
        f'<span class="chip info">{k}: {v}</span>' for k, v in extra.items()
        if not isinstance(v, dict))
    decision = "PASS" if rep.get("passed") else "BLOCKED"
    html = (_DASH_HEAD +
        f"""<header><h1>Fastexp Dashboard</h1>
<div class="sub">run {rep.get('run_id','')} &middot; dataset {data['dataset_id']} &middot; mode {data['mode']} &middot; status {data['status']}</div></header>
<div class="wrap"><nav>
<a href="#overview" data-t="overview" class="active">Overview</a>
<a href="#equity" data-t="equity">Equity &amp; PnL</a>
<a href="#portfolio" data-t="portfolio">Portfolio</a>
<a href="#risk" data-t="risk">Risk &amp; Stress</a>
<a href="#yearly" data-t="yearly">Yearly &amp; Monthly</a>
</nav><main>
<section class="panel" id="overview">
<div class="card"><h2>Gate Decision</h2><div class="chips">{chips}{extra_chips}</div>
<div class="decision {'pass' if rep.get('passed') else 'fail'}">{decision}</div></div>
<div class="card"><h2>Metrics</h2><table>{''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k, v in rep.get('metrics', {}).items())}</table></div>
</section>
<section class="panel" id="equity" style="display:none">
<div class="card"><h2>Cumulative PnL (multi-lens)</h2><div class="plot" id="eq"></div></div>
<div class="card"><h2>Underwater Drawdown</h2><div class="plot" id="dd"></div></div>
<div class="card"><h2>Rolling Sharpe</h2><div class="plot" id="rsh"></div></div>
</section>
<section class="panel" id="portfolio" style="display:none">
<div class="card"><h2>Turnover</h2><div class="plot" id="to"></div></div>
<div class="card"><h2>Exposure</h2><div class="plot" id="exp"></div></div>
<div class="card"><h2>Concentration &amp; Active Names</h2><div class="plot" id="conc"></div><div class="plot" id="active"></div></div>
</section>
<section class="panel" id="risk" style="display:none">
<div class="card"><h2>Daily PnL Distribution</h2><div class="plot" id="hist"></div></div>
<div class="card"><h2>Risk Lens</h2><table>{''.join('<tr><td>' + str(k) + '</td><td>' + str(v.get("var","")) + '</td><td>' + str(v.get("es","")) + '</td></tr>' for k, v in (rep.get("risk") or {}).get("hist", {}).items())}</table>
<p class="note">VaR/ES and high-fidelity lenses are diagnostic-only and never enter promotion gates.</p></div>
</section>
<section class="panel" id="yearly" style="display:none">
<div class="card"><h2>Yearly Sharpe</h2><div class="plot" id="year"></div></div>
<div class="card"><h2>Monthly PnL Heatmap</h2><div class="plot" id="heat"></div></div>
</section>""" + _DASH_FOOT.replace("__DATA__", json.dumps(data)))
    path = os.path.join(run_dir, "dashboard.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
