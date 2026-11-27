"""Paired comparison of methods from one or more p_summary.csv files (same seeds => paired).
usage: python analyse.py p_summary.csv [more.csv ...] [--ref uniform_dp]
"""
import sys, numpy as np, pandas as pd

args = [x for x in sys.argv[1:] if not x.startswith("--")]
ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else "uniform_dp"
if "--ref" in sys.argv: args.remove(ref)
R = pd.concat([pd.read_csv(p) for p in args], ignore_index=True)
R["method"] = R.apply(lambda r: r["mode"] if pd.isna(r["tau"]) else f'{r["mode"]} {r["tau"]:g}', axis=1)
metrics = [m for m in ["global_f1", "f1_lastk"] if m in R.columns]
refname = next((m for m in R.method.unique() if m.startswith(ref)), None)
for met in metrics:
    print(f"\n=== {met}: mean +- SE over seeds; paired difference to '{refname}' (same seed = same data split) ===")
    P = R.pivot_table(index="seed", columns="method", values=met)
    out = []
    for m in P.columns:
        x = P[m].dropna()
        row = dict(method=m, n=len(x), mean=x.mean(), SE=x.std(ddof=1) / np.sqrt(len(x)), median=x.median(), worst=x.min())
        if "n_noised" in R.columns: row["noised_clients"] = R[R.method == m].n_noised.mean()
        if refname and m != refname:
            d = (P[m] - P[refname]).dropna()
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
            row.update(diff=d.mean(), diff_SE=se, t=d.mean() / se if se else np.nan, wins=f"{int((d > 0).sum())}/{len(d)}")
        out.append(row)
    print(pd.DataFrame(out).round(3).to_string(index=False))
