"""False-positive rate of the gate pipeline on a NULL synthetic panel.

Audit P0-4: the default synthetic panel plants EDGE legs that were tuned
with knowledge of specific alphas, so passing on it is circular. A null
panel (edge_scale=0.0) is the same market with every edge removed: any gate
pass there is a false positive. Run:

    python scripts/null_panel_fpr.py [n_stocks] [seed]

Prints, for a fixed library of expressions, how many pass the gates on the
null panel vs the default panel. A healthy pipeline passes ~nothing on null.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import selection  # noqa: E402
from data_gen import generate  # noqa: E402
from simulator import simulate  # noqa: E402

LIBRARY = [
    "rank(-ts_delta(close, 5))",
    "-ts_zscore(returns, 21)",
    "ts_decay_linear(-ts_zscore(returns, 21), 10)",
    "rank(ts_mean(returns, 120))",
    "-rank(ts_std_dev(returns, 20))",
    "rank(volume / ts_mean(volume, 20))",
    "rank(ts_backfill(ebitda, 63) / ts_backfill(assets, 63))",
    "rank(ts_delta(ebitda, 63) / assets)",
    "rank(ts_backfill(debt, 32) / ts_backfill(assets, 32))",
    "ts_decay_linear(ts_mean(vec_avg(nws12_afterhsz_01l), 5), 10)",
    "-rank(ts_backfill(implied_volatility_put_60, 15) - ts_backfill(implied_volatility_call_60, 15))",
    "ts_rank(cashflow_op / cap, 63)",
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    selection.set_scope("null-panel-fpr")
    res = {}
    for label, scale in (("default", 1.0), ("null", 0.0)):
        p = generate(seed=seed, n_stocks=n, edge_scale=scale)
        passes = 0
        for e in LIBRARY:
            r = simulate(e, p)
            ok = bool(r.get("passed"))
            passes += ok
            s = r.get("gate_metrics", {}).get("sharpe", float("nan"))
            print(f"[{label:7}] pass={ok!s:5} IS-Sharpe={s:+.2f}  {e[:70]}")
        res[label] = passes
    print(f"\npasses: default {res['default']}/{len(LIBRARY)}  null {res['null']}/{len(LIBRARY)}"
          f"  -> null false-positive rate {res['null'] / len(LIBRARY):.0%}")


if __name__ == "__main__":
    main()
