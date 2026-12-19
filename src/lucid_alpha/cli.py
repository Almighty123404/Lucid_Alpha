"""Research competition entry point: `python -m lucid_alpha [ROUNDS] [--real] [--settings FILE]`."""
import json
import sys

from lucid_alpha.data.data_gen import generate
from lucid_alpha.engine.simulator import build_reference_pool, DEFAULT_REF_EXPRS
from lucid_alpha.research.agents import make_teams
from lucid_alpha.research.competition import Competition

try:
    from lucid_alpha.data.real_data import generate_real_panel
    HAS_REAL = True
except ImportError:
    HAS_REAL = False

REF_EXPRS = DEFAULT_REF_EXPRS


def main():
    use_real = "--real" in sys.argv
    if use_real:
        sys.argv.remove("--real")
    settings = None
    if "--settings" in sys.argv:
        i = sys.argv.index("--settings")
        with open(sys.argv[i + 1]) as f:
            settings = json.load(f)
        del sys.argv[i:i + 2]
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if use_real:
        if not HAS_REAL:
            print("yfinance not available, falling back to synthetic.")
            panel = generate(seed=11, n_stocks=1000)
        else:
            print("Fetching real market data via yfinance ...")
            panel = generate_real_panel(seed=11, n_stocks=200)
            print(f"Real panel: {panel.fields['close'].shape[1]} tickers x {len(panel.dates)} days "
                  f"({str(panel.dates[0])} to {str(panel.dates[-1])})")
    else:
        panel = generate(seed=11, n_stocks=1000)
    refs = build_reference_pool(panel, REF_EXPRS, settings=settings)
    print(f"Reference pool: {len(refs)} alphas")
    for r in refs:
        print(f"  {r['name']}: Sharpe {r['sharpe']:+.2f}")
    teams = make_teams(seed=5)
    if settings:
        print(f"Settings: {settings}")
    comp = Competition(panel, refs, teams, rounds=rounds, max_opt_iter=5,
                       settings=settings)
    comp.run()


if __name__ == '__main__':
    main()
