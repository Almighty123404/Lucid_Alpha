"""Banner, tagline, divider, footer, stat cards and two charts for the Lucid Alpha README.

The charts read four real runs made with:
  python -m fastexp.cli batch --input alphas.jsonl --seed 11 --dataset synthetic --mode fast_gate
Usage: python make_assets.py RUNS_DIR
"""
import csv, json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import date

OUT = pathlib.Path(__file__).parent
RUNS = pathlib.Path(sys.argv[1])
SANS = "Segoe UI, Ubuntu, Helvetica, Arial, sans-serif"
MONO = "Consolas, 'SF Mono', Menlo, monospace"
BG, PANEL, CARD = "#020604", "#06100B", "#0A1712"
TEXT, GRAPHITE, FAINT, RULE = "#E9FFF3", "#8FB3A2", "#5F7F71", "#1C3328"
NEON, CYAN, BLUE, TEAL, LIME, FAIL = "#39FF88", "#22D3EE", "#4D8DFF", "#14E0B4", "#B8FF3D", "#FF4D6A"
INK, COBALT, COBALT_INK, VIOLET, PASS, ORANGE = TEXT, NEON, CYAN, CYAN, NEON, "#FF5CA8"


def w(name, text):
    (OUT / name).write_text(text, encoding="utf-8", newline="\n")


# ---------------- banner ----------------
import math, random
random.seed(11)
pts, v = [], 0.0
for i in range(120):
    v += random.gauss(0.18, 1.0)
    pts.append(v)
lo, hi = min(pts), max(pts)
path = " ".join(f"{'M' if i == 0 else 'L'}{760 + i * 3.6:.1f},{250 - (p - lo) / (hi - lo) * 130:.1f}" for i, p in enumerate(pts))
grid = "".join(f'<path d="M{x},0 V320" stroke="#39FF88" stroke-opacity="0.06"/>' for x in range(0, 1280, 40)) + \
       "".join(f'<path d="M0,{y} H1280" stroke="#39FF88" stroke-opacity="0.06"/>' for y in range(0, 320, 40))
w("banner.svg", f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="320" viewBox="0 0 1280 320" role="img" aria-label="Lucid Alpha: a reproducible research lab for alpha expressions">
<defs><radialGradient id="bg" cx="0.82" cy="0.35" r="0.9"><stop offset="0" stop-color="#0E7A3E"/><stop offset="0.35" stop-color="#05301A"/><stop offset="0.75" stop-color="#020A06"/><stop offset="1" stop-color="#000000"/></radialGradient>
<radialGradient id="bg2" cx="0.15" cy="1" r="0.6"><stop offset="0" stop-color="#0A4D5C" stop-opacity="0.55"/><stop offset="1" stop-color="#000000" stop-opacity="0"/></radialGradient>
<linearGradient id="ln" x1="0" x2="1"><stop offset="0" stop-color="#22D3EE" stop-opacity="0.15"/><stop offset="1" stop-color="#39FF88"/></linearGradient>
<linearGradient id="area" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#39FF88" stop-opacity="0.25"/><stop offset="1" stop-color="#39FF88" stop-opacity="0"/></linearGradient>
<filter id="gl" x="-10%" y="-30%" width="120%" height="160%"><feGaussianBlur stdDeviation="5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
<rect width="1280" height="320" fill="url(#bg)"/><rect width="1280" height="320" fill="url(#bg2)"/>{grid}
<path d="{path} L{760 + 119 * 3.6:.1f},320 L760,320 Z" fill="url(#area)"/>
<path d="{path}" fill="none" stroke="url(#ln)" stroke-width="3" filter="url(#gl)"/>
<circle cx="{760 + 119 * 3.6:.1f}" cy="{250 - (pts[-1] - lo) / (hi - lo) * 130:.1f}" r="6" fill="#39FF88" filter="url(#gl)"/>
<text x="64" y="132" font-family="Georgia, 'Times New Roman', serif" font-size="68" fill="#FFFFFF">Lucid Alpha</text>
<text x="66" y="176" font-family="{SANS}" font-size="22" fill="#A7D8BF">A reproducible, artifact-first lab for alpha expressions</text>
<rect x="64" y="208" width="396" height="44" rx="8" fill="#000000" fill-opacity="0.6" stroke="#39FF88" stroke-opacity="0.6"/>
<text x="84" y="236" font-family="{MONO}" font-size="18" fill="#39FF88">&gt; <tspan fill="#E9FFF3">rank(ts_zscore(close, 120))</tspan></text>
<text x="66" y="290" font-family="{SANS}" font-size="15" fill="#22D3EE" letter-spacing="1.5">PARSE · SIMULATE · GATE · DEFLATE · PROMOTE · AUDIT</text>
</svg>''')

# ---------------- animated tagline ----------------
lines = [("Write", "an alpha in a small expression language: rank, ts_zscore, group_neutralize ..."),
         ("Simulate", "it on a seeded panel: universe, neutralise, decay, delay, PnL"),
         ("Gate", "it against six frozen thresholds that tests stop anyone loosening"),
         ("Promote", "only with lineage and a Deflated Sharpe that survives the trial count")]
n, per = len(lines), 3.5
dur = n * per
parts = []
for i, (k, v) in enumerate(lines):
    b, e, f = i / n, (i + 1) / n, 0.08 / n
    if i == 0:
        kt, vals = f"0;{f:.4f};{e-f:.4f};{e:.4f};1", "0;1;1;0;0"
    else:
        kt, vals = f"0;{b:.4f};{b+f:.4f};{e-f:.4f};{e:.4f};1", "0;0;1;1;0;0"
    parts.append(f'<g opacity="0"><animate attributeName="opacity" values="{vals}" keyTimes="{kt}" dur="{dur}s" repeatCount="indefinite"/>'
                 f'<rect x="24" y="14" width="104" height="28" rx="14" fill="{NEON}"/>'
                 f'<text x="76" y="33" text-anchor="middle" font-family="{SANS}" font-size="14" font-weight="700" fill="#000000">{k}</text>'
                 f'<text x="146" y="34" font-family="{SANS}" font-size="17" fill="{INK}">{v}</text></g>')
w("tagline.svg", f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="56" viewBox="0 0 880 56" role="img" aria-label="Write an alpha, simulate it, gate it, promote it only with lineage and a Deflated Sharpe"><defs><linearGradient id="tg" x1="0" x2="1"><stop offset="0" stop-color="#000000"/><stop offset="1" stop-color="#05301A"/></linearGradient></defs><rect width="880" height="56" rx="28" fill="url(#tg)" stroke="#39FF88" stroke-opacity="0.5"/>{"".join(parts)}</svg>')

# ---------------- divider and footer ----------------
w("divider.svg", f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="8" viewBox="0 0 1000 8"><defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#000000" stop-opacity="0"/><stop offset="0.3" stop-color="{NEON}"/><stop offset="0.7" stop-color="{CYAN}"/><stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></linearGradient></defs><rect y="3" width="1000" height="2" rx="1" fill="url(#g)"/><rect x="494" y="0" width="12" height="8" transform="rotate(45 500 4)" fill="{NEON}"/></svg>')
w("footer.svg", f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="140" viewBox="0 0 1280 140" role="img" aria-label="Lucid Alpha, research and simulation only">
<defs><linearGradient id="wv" x1="0" x2="1"><stop offset="0" stop-color="#000000"/><stop offset="0.6" stop-color="#05301A"/><stop offset="1" stop-color="#0E7A3E"/></linearGradient></defs>
<path d="M0,40 C200,0 400,80 640,40 C880,0 1080,70 1280,30 L1280,140 L0,140 Z" fill="#39FF88" opacity="0.35"/>
<path d="M0,58 C220,20 420,96 660,56 C900,16 1080,86 1280,48 L1280,140 L0,140 Z" fill="url(#wv)"/>
<text x="640" y="112" text-anchor="middle" font-family="Georgia, 'Times New Roman', serif" font-size="22" fill="#FFFFFF">Lucid Alpha · research and simulation only</text>
</svg>''')


# ---------------- stat cards ----------------
def card(title, body, h=210):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="495" height="{h}" viewBox="0 0 495 {h}" role="img" aria-label="{title}">'
            f'<defs><linearGradient id="cg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#000000"/><stop offset="1" stop-color="#062A16"/></linearGradient></defs><rect x="0.5" y="0.5" width="494" height="{h-1}" rx="6" fill="url(#cg)" stroke="#39FF88" stroke-opacity="0.45"/>'
            f'<text x="25" y="36" font-family="{SANS}" font-size="18" font-weight="600" fill="#39FF88">{title}</text>{body}</svg>')


rows = [("Engine and apps:", "17,400 lines of Python in src, tests, scripts"),
        ("Tests:", "212 tests, all passing"),
        ("Expression language:", "70 operators, 26 panel fields"),
        ("Simulator:", "10 fixed steps, 2 execution lenses"),
        ("Promotion gates:", "6, frozen and versioned"),
        ("Ways in:", "Studio, CLI, SDK, agents, MCP")]
body = "".join(f'<circle cx="31" cy="{70 + i * 24 - 4}" r="4" fill="#22D3EE"/>'
               f'<text x="44" y="{70 + i * 24}" font-family="{SANS}" font-size="13" font-weight="700" fill="#FFFFFF">{a}</text>'
               f'<text x="200" y="{70 + i * 24}" font-family="{SANS}" font-size="13" fill="#A7D8BF">{b}</text>' for i, (a, b) in enumerate(rows))
w("card-stats.svg", card("Project at a glance", body))

langs = [("Python", 17425, "#3572A5"), ("JavaScript", 1779, "#F1E05A"), ("Markdown", 1505, "#22D3EE"), ("CSS", 436, "#663399"), ("HTML", 153, "#E34C26")]
tot = sum(x[1] for x in langs)
bar, x = [], 25.0
for name, n_, c in langs:
    wd = 445 * n_ / tot
    bar.append(f'<rect x="{x:.1f}" y="56" width="{max(wd - 1.5, 2):.1f}" height="8" fill="{c}"/>')
    x += wd
leg = ""
for i, (name, n_, c) in enumerate(langs):
    cx, cy = 25 + (i % 2) * 225, 100 + (i // 2) * 26
    leg += (f'<circle cx="{cx+6}" cy="{cy-4}" r="5" fill="{c}"/><text x="{cx+18}" y="{cy}" font-family="{SANS}" font-size="13" fill="#FFFFFF">{name}</text>'
            f'<text x="{cx+190}" y="{cy}" text-anchor="end" font-family="{SANS}" font-size="13" fill="#A7D8BF">{100 * n_ / tot:.1f}%</text>')
leg += f'<text x="25" y="192" font-family="{SANS}" font-size="11.5" fill="{FAINT}">Lines in tracked source, tests, scripts, Studio and docs ({tot:,} in all)</text>'
w("card-languages.svg", card("Code by language", f'<rect x="25" y="56" width="445" height="8" rx="4" fill="#123222"/>{"".join(bar)}{leg}'))

# ---------------- charts from the four real runs ----------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": RULE, "axes.labelcolor": GRAPHITE,
                     "xtick.color": GRAPHITE, "ytick.color": GRAPHITE, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "text.color": TEXT})
runs = []
for d in sorted(RUNS.iterdir()):
    s = json.loads((d / "summary.json").read_text())
    m = json.loads((d / "manifest.json").read_text())
    runs.append((m["labels"]["name"], s, d))
order = ["reversal_21", "decayed_reversal", "momentum_120", "margin_change"]
runs.sort(key=lambda r: order.index(r[0]))
EXPR = {"reversal_21": "-ts_zscore(returns, 21)", "decayed_reversal": "ts_decay_linear(-ts_zscore(returns, 5), 10)",
        "momentum_120": "ts_mean(returns, 120)", "margin_change": "ts_delta(ebitda/sales, 32)"}
GATES = [("sharpe", "Sharpe\n> 1.25"), ("fitness", "Fitness\n> 1.0"), ("turnover", "Turnover\n1% to 70%"),
         ("weight_concentration", "Weight\n<= 10%"), ("subuniverse_sharpe", "Sub-universe\nSharpe"), ("self_correlation", "Self-corr\n< 0.70")]

fig, ax = plt.subplots(figsize=(11, 4.1), dpi=150)
ax.set_xlim(0, len(GATES)); ax.set_ylim(len(runs), 0)
for j, (k, lab) in enumerate(GATES):
    for i, (nm, s, _) in enumerate(runs):
        c = s["criteria"][k]
        ok = c["pass"]
        val = c["value"]
        txt = f"{val:.2f}" if k in ("sharpe", "fitness", "subuniverse_sharpe", "self_correlation") else f"{val:.1f}%"
        ax.add_patch(plt.Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, facecolor="#0A2A18" if ok else "#2A0A12", edgecolor=NEON if ok else FAIL, lw=1.2, alpha=1))
        ax.text(j + 0.5, i + 0.42, txt, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(j + 0.5, i + 0.72, "pass" if ok else "fail", ha="center", va="center", fontsize=9.5, color=PASS if ok else FAIL)
ax.set_xticks([j + 0.5 for j in range(len(GATES))]); ax.set_xticklabels([g[1] for g in GATES], fontsize=10)
ax.xaxis.tick_top(); ax.tick_params(length=0)
ax.set_yticks([i + 0.5 for i in range(len(runs))])
ax.set_yticklabels([EXPR[r[0]] for r in runs], fontsize=10, fontfamily="DejaVu Sans Mono")
for sp in ax.spines.values(): sp.set_visible(False)
fig.text(0.01, 0.02, "Four alphas on the seeded synthetic panel (seed 11, fast_gate, IS window). None passes all six gates: a strong Sharpe alone is not enough.",
         fontsize=9.5, color=GRAPHITE)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(OUT / "gate-ledger.png", facecolor=BG); plt.close(fig)

# equity: raw vs linear-cost lens for the strongest alpha
nm, s, d = runs[0]
rows_ = list(csv.DictReader(open(d / "equity_curve.csv")))
ds = [date.fromisoformat(r["date"]) for r in rows_]
raw = [100 * float(r["raw_equity"]) for r in rows_]
cost = [100 * float(r["cost_equity"]) for r in rows_]
fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
ax.axhline(0, color=RULE, lw=1)
ax.plot(ds, raw, color="#1FB862", lw=2.2)
ax.plot(ds, cost, color="#E8569A", lw=2.2)
ax.text(ds[-1], raw[-1], f"  raw PnL  {raw[-1]:+.0f}%", color=INK, va="center", fontsize=10.5)
ax.text(ds[-1], cost[-1], f"  after linear costs  {cost[-1]:+.0f}%", color=INK, va="center", fontsize=10.5)
ax.set_ylabel("cumulative PnL, % of book")
ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(axis="y", color="#10261B"); ax.set_xlim(ds[0], ds[-1])
ax.set_title(f"{EXPR[nm]}: Sharpe {s['metrics']['sharpe']:.2f} in the gate window, turnover {s['metrics']['turnover_pct']:.0f}% a day",
             loc="left", fontsize=12, color=INK, pad=12)
fig.text(0.01, 0.02, "Same run, two lenses stored side by side in equity_curve.csv. The cost lens is a diagnostic: it never changes a gate.",
         fontsize=9.5, color=GRAPHITE)
fig.subplots_adjust(left=0.07, right=0.80, top=0.86, bottom=0.14)
fig.savefig(OUT / "equity-lenses.png", facecolor=BG); plt.close(fig)
print("ok")
