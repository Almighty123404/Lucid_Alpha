"""Detailed pipeline diagram for the README (static SVG). Every file name was checked against src/."""
import pathlib
from xml.sax.saxutils import escape as esc

OUT = pathlib.Path(__file__).parent
SANS = "Segoe UI, Helvetica, Arial, sans-serif"
MONO = "Consolas, 'SF Mono', Menlo, monospace"
# Quant terminal palette: black base, neon green / cyan / blue accents
BG, PANEL, CARD = "#020604", "#06100B", "#0A1712"
TEXT, GRAPHITE, FAINT = "#E9FFF3", "#8FB3A2", "#5F7F71"
NEON, CYAN, BLUE, TEAL, LIME = "#39FF88", "#22D3EE", "#4D8DFF", "#14E0B4", "#B8FF3D"
FAIL, ORANGE = "#FF4D6A", "#FFB547"
INK = NEON
COBALT, COBALT_INK, VIOLET, PASS, AMBER = CYAN, CYAN, TEAL, NEON, LIME
W, H = 1720, 2470
LANE = {
    "entry": ("#041217", CYAN, CYAN),
    "expr": ("#04140F", TEAL, TEAL),
    "data": ("#0C1405", LIME, LIME),
    "sim": ("#04120A", NEON, NEON),
    "gate": ("#160609", FAIL, FAIL),
    "sel": ("#050D1C", BLUE, BLUE),
    "out": ("#04120A", NEON, NEON),
}
s = []


def lane(x, y, w, h, key, title, sub=""):
    f, e, c = LANE[key]
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{f}" stroke="{e}" stroke-opacity="0.55" stroke-width="1.5" filter="url(#glow)"/>')
    s.append(f'<text x="{x+22}" y="{y+32}" font-family="{SANS}" font-size="15" font-weight="700" letter-spacing="2" fill="{c}">{esc(title)}</text>')
    if sub:
        s.append(f'<text x="{x+22}" y="{y+52}" font-family="{SANS}" font-size="12.5" fill="{GRAPHITE}">{esc(sub)}</text>')


def card(x, y, w, h, title, lines=(), accent=COBALT, num=None, chip=None, dark=False):
    fill, tc, lc = ("#000000", accent, "#CFE9DC") if dark else (CARD, TEXT, GRAPHITE)
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{accent}" stroke-opacity="{0.9 if dark else 0.35}"/>')
    s.append(f'<rect x="{x}" y="{y+10}" width="4" height="{h-20}" rx="2" fill="{accent}"/>')
    tx = x + 16
    if num is not None:
        s.append(f'<circle cx="{x+26}" cy="{y+24}" r="13" fill="{accent}"/>'
                 f'<text x="{x+26}" y="{y+29}" text-anchor="middle" font-family="{SANS}" font-size="13" font-weight="700" fill="#000000">{num}</text>')
        tx = x + 46
    s.append(f'<text x="{tx}" y="{y+30}" font-family="{SANS}" font-size="15" font-weight="700" fill="{tc}">{esc(title)}</text>')
    for i, ln in enumerate(lines):
        mono = ln.startswith("`")
        txt = ln.replace("`", "")
        s.append(f'<text x="{x+16}" y="{y+54+i*18}" font-family="{MONO if mono else SANS}" font-size="{12 if mono else 12.5}" fill="{lc}">{esc(txt)}</text>')
    if chip:
        cw = 8 + 7.2 * len(chip)
        s.append(f'<rect x="{x+w-cw-10}" y="{y+h-28}" width="{cw}" height="20" rx="10" fill="{NEON}" fill-opacity="0.10" stroke="{NEON}" stroke-opacity="0.6"/>'
                 f'<text x="{x+w-cw/2-10}" y="{y+h-14}" text-anchor="middle" font-family="{MONO}" font-size="11.5" fill="{NEON}">{esc(chip)}</text>')


MK = {}


def arrow(pts, label=None, lx=None, ly=None, color=GRAPHITE, dash=None):
    d = "M" + " L".join(f"{a},{b}" for a, b in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    mk = MK.setdefault(color, f"m{len(MK)}")
    s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"{da} marker-end="url(#{mk})"/>')
    if label:
        lx = lx if lx is not None else (pts[0][0] + pts[-1][0]) / 2
        ly = ly if ly is not None else (pts[0][1] + pts[-1][1]) / 2
        tw = 7.0 * len(label) + 14
        s.append(f'<rect x="{lx-tw/2}" y="{ly-13}" width="{tw}" height="20" rx="10" fill="{BG}" stroke="{color}" stroke-opacity="0.6"/>'
                 f'<text x="{lx}" y="{ly+1}" text-anchor="middle" font-family="{MONO}" font-size="11.5" fill="{color}">{esc(label)}</text>')


def row(cards, y, h, w=220, gap=15, x0=70, accent=COBALT, chain=False, numbered=False, start=1):
    for i, c in enumerate(cards):
        t, ls = c[0], c[1]
        chip = c[2] if len(c) > 2 else None
        x = x0 + i * (w + gap)
        card(x, y, w, h, t, ls, accent=accent, chip=chip, num=(start + i) if numbered else None)
        if chain and i < len(cards) - 1:
            arrow([(x + w, y + h / 2), (x + w + gap, y + h / 2)], color=accent)


# ---------- header ----------
s.append(f'<rect width="{W}" height="{H}" fill="url(#bgg)"/>')
s.append(f'<rect width="{W}" height="{H}" fill="url(#grid)"/>')
s.append(f'<rect width="{W}" height="86" fill="url(#hdr)"/><rect y="86" width="{W}" height="2" fill="url(#line)"/>')
s.append(f'<text x="40" y="52" font-family="Georgia, serif" font-size="30" fill="#FFFFFF">From one alpha expression to a promoted, audited result</text>')
s.append(f'<text x="{W-40}" y="40" text-anchor="end" font-family="{SANS}" font-size="13" fill="{GRAPHITE}">Lucid Alpha · research pipeline</text>')
s.append(f'<text x="{W-40}" y="60" text-anchor="end" font-family="{SANS}" font-size="13" fill="{NEON}">every box names the file that does the work</text>')
lx = 40
for t, c, d in [("calls / passes data", GRAPHITE, None), ("writes an artifact", PASS, "6 4"),
                ("diagnostic only, never a gate", ORANGE, "2 4"), ("blocks or rejects", FAIL, None)]:
    da = f' stroke-dasharray="{d}"' if d else ""
    s.append(f'<path d="M{lx},120 L{lx+40},120" stroke="{c}" stroke-width="2.5"{da}/>'
             f'<text x="{lx+50}" y="125" font-family="{SANS}" font-size="13" fill="{TEXT}">{t}</text>')
    lx += 60 + 7.0 * len(t) + 30

# researcher
s.append(f'<rect x="520" y="150" width="240" height="70" rx="35" fill="#000000" stroke="{NEON}" stroke-width="1.5" filter="url(#glow)"/>'
         f'<text x="640" y="180" text-anchor="middle" font-family="{SANS}" font-size="16" font-weight="700" fill="#FFFFFF">Researcher</text>'
         f'<text x="640" y="202" text-anchor="middle" font-family="{MONO}" font-size="12.5" fill="{NEON}">rank(ts_zscore(close, 120))</text>')
arrow([(640, 220), (640, 250)])

# ---------- 1 entry points ----------
lane(40, 250, 1220, 210, "entry", "1  WAYS IN", "every way in writes the same reports/runs/<run_id>/ artifact; none can change the gates")
row([("Web Studio", ["`src/fastexp/server.py`", "`web/static/app.js views.js`", "Monaco editor, live logs"]),
     ("CLI", ["`src/fastexp/cli.py`", "simulate  batch  report", "compare  audit  agent"]),
     ("Python SDK", ["`src/fastexp/sdk.py`", "fe.simulate()  fe.batch()", "Run.equity_curve"]),
     ("AI agents and MCP", ["`fastexp/agents/runtime.py`", "`tools.py  mcp_server.py`", "model or offline planner"]),
     ("Competition", ["`src/lucid_alpha/cli.py`", "`python -m lucid_alpha 3`", "Ideator / Optimizer teams"])],
    320, 118, accent=COBALT)
s.append(f'<text x="70" y="452" font-family="{MONO}" font-size="12" fill="{COBALT_INK}">POST /api/v1/simulate · /batch · /batch/upload   GET /api/v1/runs · /jobs/{{id}} · WS /api/v1/ws/logs/{{job_id}}   (FastAPI, local-first)</text>')

# ---------- 2 expression ----------
lane(40, 490, 1220, 210, "expr", "2  EXPRESSION LANGUAGE   src/lucid_alpha/engine/fastexpr/", "")
row([("Parse", ["`parser.py  nodes.py`", "multi-statement scripts,", "depth and size guards"]),
     ("Rewrite and check", ["`rewrite.py`", "unit check: VERIFY | OFF", "`research/agents/dimensions.py`"]),
     ("Evaluate", ["`evaluator.py  primitives.py`", "vectorised over the panel,", "fails loudly on bad fields"]),
     ("Operator families", ["`ops_cross_sectional.py`", "`ops_timeseries.py ops_group.py`", "`ops_vector.py ops_transform.py`"]),
     ("Registry", ["`src/fastexp/registry.py`", "70 operators, 26 fields,", "8 templates"])],
    550, 120, accent=VIOLET, chain=True)
s.append(f'<text x="70" y="690" font-family="{SANS}" font-size="12.5" fill="{GRAPHITE}">The expression text is replaced by its SHA-256 hash in every public artifact; the raw text is written only with --include-private.</text>')
arrow([(640, 460), (640, 490)])

# ---------- 3 data ----------
lane(40, 730, 1220, 200, "data", "3  MARKET PANEL   src/lucid_alpha/data/", "")
row([("Provider interface", ["`providers.py`", "swap the source without", "touching the engine"]),
     ("Synthetic panel", ["`data_gen/generator.py panel.py`", "GJR-GARCH-t, stress regimes,", "~2% delistings a year, seeded"]),
     ("Real prices", ["`real_data.py`", "yfinance, cached under", "data/cache/, not redistributed"]),
     ("Point in time", ["`pit.py  sec_pit.py`", "DuckDB bi-temporal revisions,", "SEC Company Facts, offline-first"]),
     ("Fundamentals, options", ["`fundamentals.py`", "`models/iv_surface.py`", "SSVI surface, news, sentiment"])],
    790, 120, accent=AMBER)
arrow([(640, 700), (640, 730)], "fields resolve against the panel", 640, 716, color=AMBER)

# ---------- 4 simulator ----------
lane(40, 960, 1220, 520, "sim", "4  SIMULATOR   src/lucid_alpha/engine/simulator/core.py  simulate()", "ten steps, always in this order; the default delay is a strict one-day lag on the weights")
steps = [
    ("Universe", ["`universe.py`", "TOP3000, liquidity:", "volume x close > adv20"]),
    ("Pasteurise, NaN", ["`universe.py`", "eligibility masks,", "nanHandling ON"]),
    ("Neutralise", ["`portfolio.py`", "MARKET | SECTOR |", "INDUSTRY | SUBINDUSTRY"]),
    ("Decay", ["`portfolio.py`", "linear decay over", "the last n days (4)"]),
    ("Truncate", ["`portfolio.py`", "cap any name at", "10% of the book"]),
    ("Delay", ["`portfolio.py`", "weights lag by one", "day: no look-ahead"]),
    ("Normalise book", ["`portfolio.py`", "demean, scale to the", "gross book; book/2 invested"]),
    ("PnL, turnover", ["`metrics.py  kernels.py`", "Numba kernels with a", "NumPy fallback"]),
    ("Metrics", ["`metrics.py`", "Sharpe, fitness, drawdown,", "yearly, IS / TEST / OS"]),
    ("Gates", ["`core.py`", "`core/config.py GATE_VERSION`", "logs the trial"]),
]
cw, ch = 220, 130
for i, (t, ls) in enumerate(steps):
    r, c = divmod(i, 5)
    x = 70 + c * (cw + 15)
    y = 1030 + r * (ch + 50)
    card(x, y, cw, ch, t, ls, accent=INK, num=i + 1, dark=(i == 9))
    if c < 4:
        arrow([(x + cw, y + ch / 2), (x + cw + 15, y + ch / 2)], color=INK)
arrow([(70 + 4 * 235 + 110, 1030 + ch), (70 + 4 * 235 + 110, 1030 + ch + 22), (180, 1030 + ch + 22), (180, 1210)], color=INK)
arrow([(640, 930), (640, 960)])
# side lenses
card(70, 1380, 560, 84, "High-Fidelity lens   simulator/fidelity.py", ["spread, commission, participation, permanent and temporary impact", "a separate PnL series: reported, never used by a gate"], accent=ORANGE)
card(650, 1380, 580, 84, "Reference pool   simulator/references.py", ["fixed reference alphas for the self-correlation gate;", "--no-refs marks that gate NOT EVALUATED"], accent=GRAPHITE)
arrow([(350, 1340), (350, 1380)], color=ORANGE, dash="2 4")
arrow([(940, 1380), (940, 1340)])

# ---------- 5 gates ----------
lane(40, 1510, 1220, 160, "gate", "5  FROZEN PROMOTION GATES   src/lucid_alpha/core/config.py", "tightening is allowed; loosening is a defect caught by tests/test_gates_invariant.py")
gates = [("Sharpe", "> 1.25"), ("Fitness", "> 1.0"), ("Turnover", "1% to 70%"), ("Weight", "<= 10%"),
         ("Sub-universe", "> 0.75·sqrt(sub/alpha)·S"), ("Self-corr", "< 0.70 or 1.10x")]
gx = 70
for name, rule in gates:
    gw = 182
    s.append(f'<rect x="{gx}" y="1580" width="{gw}" height="70" rx="10" fill="{CARD}" stroke="{FAIL}" stroke-opacity="0.5"/>'
             f'<text x="{gx+gw/2}" y="1606" text-anchor="middle" font-family="{SANS}" font-size="14.5" font-weight="700" fill="{TEXT}">{esc(name)}</text>'
             f'<text x="{gx+gw/2}" y="1630" text-anchor="middle" font-family="{MONO}" font-size="12" fill="{FAIL}">{esc(rule)}</text>')
    gx += gw + 13.6
arrow([(1000, 1340), (1000, 1360), (1245, 1360), (1245, 1545), (1240, 1545)], color=INK)

# ---------- 6 selection + research ----------
lane(40, 1700, 1220, 400, "sel", "6  SELECTION AND RESEARCH LOOP   src/lucid_alpha/stats/  +  research/", "passing the gates is necessary, not sufficient: lineage and statistics decide promotion")
row([("Trial registry", ["`stats/selection.py`", "every simulation is logged;", "no lineage = blocked"], "trials.jsonl"),
     ("Deflated Sharpe", ["deflated_sharpe_ratio()", "corrects for the number", "of trials and fat tails"]),
     ("Overfitting checks", ["pbo_diagnostic()  (CSCV)", "romano_wolf_stepm()", "white_reality_check()"]),
     ("Calibration", ["`stats/calibration.py`", "simulator vs real pairs,", "expected-real adjustment"]),
     ("Promotion", ["promotion_eligible()", "PASS -> promoted, or", "BLOCKED with a reason"])],
    1770, 130, accent=BLUE, chain=True)
row([("Ideator teams", ["`research/agents/teams.py`", "`ideas.py  alignment.py`", "balanced template families"]),
     ("Optimizer", ["`agents/diagnostics.py`", "diagnose a failed leg", "before changing it"]),
     ("Genetic programming", ["`research/gp.py`", "grammar-constrained trees,", "Pareto hall of fame"]),
     ("Competition rounds", ["`research/competition.py`", "rescue pool for near misses,", "lessons log of dead ends"]),
     ("Back to step 2", ["new candidates re-enter", "the same simulator and", "the same frozen gates"])],
    1940, 140, accent=VIOLET)
arrow([(640, 1670), (640, 1700)])
arrow([(1185, 2080), (1185, 2090), (1250, 2090), (1250, 595), (1230, 595)], color=VIOLET)

# ---------- 7 data note ----------
s.append(f'<rect x="40" y="2130" width="1220" height="300" rx="18" fill="{PANEL}" stroke="{NEON}" stroke-opacity="0.3"/>')
s.append(f'<text x="62" y="2162" font-family="{SANS}" font-size="15" font-weight="700" letter-spacing="2" fill="{NEON}">WHAT EACH RUN RECORDS</text>')
facts = [
    ("Reproducible", "seed, settings, dataset_id, Git SHA and engine metadata go into manifest.json and provenance.json"),
    ("Private by default", "public artifacts carry the expression's SHA-256 hash; audit flags any raw text that leaked"),
    ("Status", "PASS · FAIL · BLOCKED · ERROR; PASS means the gates passed, promotion can still say no"),
    ("Resumable", "each run has a run_key (expression + settings + dataset + mode); batch --resume skips finished ones"),
    ("Separate lenses", "raw PnL, the linear cost lens and High-Fidelity PnL are stored side by side, never mixed"),
    ("Tested", "212 tests: parser, gates invariant, PIT leakage, privacy redaction, CSV alignment, studio, agents"),
]
for i, (k, v) in enumerate(facts):
    y = 2200 + i * 36
    s.append(f'<circle cx="72" cy="{y-5}" r="5" fill="{COBALT}"/>'
             f'<text x="86" y="{y}" font-family="{SANS}" font-size="14" font-weight="700" fill="{TEXT}">{esc(k)}</text>'
             f'<text x="240" y="{y}" font-family="{SANS}" font-size="13.5" fill="{GRAPHITE}">{esc(v)}</text>')

# ---------- 8 artifacts column ----------
lane(1290, 250, 390, 2180, "out", "7  RUN ARTIFACTS", "")
s.append(f'<text x="1312" y="302" font-family="{MONO}" font-size="12" fill="{GRAPHITE}">reports/runs/&lt;run_id&gt;/</text>')
s.append(f'<text x="1312" y="322" font-family="{MONO}" font-size="12" fill="{GRAPHITE}">src/lucid_alpha/reporting/artifact.py</text>')
outs = [
    ("manifest.json", ["run id, Git SHA, dataset id,", "expression hash, settings, status"]),
    ("provenance.json", ["reproducibility metadata;", "raw text only if private"]),
    ("summary.json", ["metrics, criteria, periods,", "yearly, risk, High-Fidelity"]),
    ("gates.json", ["each gate: value, threshold,", "pass or fail"]),
    ("metrics / yearly / periods .csv", ["scalar metrics, yearly rows,", "IS / TEST / OS splits"]),
    ("equity_curve / drawdown .csv", ["date-aligned raw and cost PnL,", "drawdown series"]),
    ("exposures.csv", ["gross, long, short, net,", "active names, max weight"]),
]
oy = 345
for t, ls in outs:
    card(1312, oy, 346, 88, t, ls, accent=PASS)
    oy += 100
card(1312, oy, 346, 104, "report.html", ["`reporting/report_html.py`", "static SVG report: opens offline,", "no browser dependencies"], accent=PASS, dark=True)
oy += 116
card(1312, oy, 346, 122, "dashboard.html + charts/", ["`reporting/dashboard.py`", "Plotly: equity lenses, drawdown,", "rolling Sharpe, turnover, monthly", "heatmap, yearly Sharpe"], accent=PASS, dark=True)
oy += 134
card(1312, oy, 346, 104, "audit · compare · report", ["`fastexp.cli audit`  checks files,", "privacy flag and leakage;", "compare writes metric deltas"], accent=COBALT)
oy += 116
card(1312, oy, 346, 104, "reports/trials.jsonl", ["every trial, for the Deflated", "Sharpe count; lessons and", "leaderboards from competitions"], accent=COBALT)
arrow([(1240, 1000), (1312, 1000)], color=PASS, dash="6 4")
s.append(f'<text x="1250" y="993" font-family="{MONO}" font-size="11" fill="{PASS}">writes</text>')
oy += 124
card(1312, oy, 346, 150, "Status of a run", ["PASS: every gate passed", "FAIL: at least one gate failed", "BLOCKED: gates passed, promotion", "said no (lineage or statistics)", "ERROR: bad settings or engine error"], accent=PASS)
oy += 162
card(1312, oy, 346, 168, "Web Studio pages", ["Studio · Runs · Compare · Agents", "Competition · GP and walk-forward", "Selection · Calibration · Model risk", "Gates and settings · Data and fields", "Operators reference", "`/api/v1/lab/*`"], accent=COBALT)
oy -= 286
arrow([(1485, 2430), (1485, 2450), (640, 2450), (640, 2430)], "the researcher reads the dashboard, then iterates", 1060, 2450, color=COBALT)

defs = ['<filter id="glow" x="-5%" y="-5%" width="110%" height="110%"><feGaussianBlur stdDeviation="6" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>',
        f'<radialGradient id="bgg" cx="0.85" cy="0.05" r="1.1"><stop offset="0" stop-color="#0B3A22"/><stop offset="0.45" stop-color="#03110A"/><stop offset="1" stop-color="{BG}"/></radialGradient>',
        '<pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none" stroke="#39FF88" stroke-opacity="0.05"/></pattern>',
        '<linearGradient id="hdr" x1="0" x2="1"><stop offset="0" stop-color="#000000"/><stop offset="0.6" stop-color="#03200F"/><stop offset="1" stop-color="#0B4A2A"/></linearGradient>',
        f'<linearGradient id="line" x1="0" x2="1"><stop offset="0" stop-color="{NEON}"/><stop offset="0.5" stop-color="{CYAN}"/><stop offset="1" stop-color="{BLUE}"/></linearGradient>']
for c, mid in MK.items():
    defs.append(f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
       f'aria-label="Detailed Lucid Alpha pipeline: entry points, expression language, market panel, the ten-step simulator, frozen gates, selection and research loop, and run artifacts">'
       f'<defs>{"".join(defs)}</defs>{"".join(s)}</svg>')
(OUT / "pipeline.svg").write_text(svg, encoding="utf-8")
print("ok")
