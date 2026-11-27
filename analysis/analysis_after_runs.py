import os, numpy as np, pandas as pd
from scipy import stats
R = os.environ.get("RES", "/content/drive/MyDrive/thesis/data/results")
CF = os.environ.get("CF", f"{R}/perclass/class_f1.csv")

def pt(a, b, label):
    k = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna(); d = k.a - k.b; t = stats.ttest_rel(k.a, k.b)
    print(f"  {label}: {k.a.mean():.3f} vs {k.b.mean():.3f}, diff {d.mean():+.3f}, t={t.statistic:.2f}, p={t.pvalue:.3f}, first better in {(d>0).sum()}/{len(d)}")

# ---------- ANALYSIS 1: per attack type (Run 1) ----------
def analysis1():
    C = pd.read_csv(CF); N = pd.read_csv(CF + ".noised")
    print("Mean detection rate (recall) over all attack types, per seed, then paired:")
    M = C.groupby(["mode", "seed"]).recall.mean().unstack(0)
    for m in ("swadp_top", "swadp_rand", "swadp_low"): print(f"  {m}: {M[m].mean():.3f}")
    pt(M["swadp_low"], M["swadp_top"], "least severe vs most severe (macro recall)")
    pt(M["swadp_rand"], M["swadp_top"], "random vs most severe (macro recall)")
    print("\nWhich attack types lose most when the MOST severe clients get noise (mean recall, least-severe variant minus most-severe variant):")
    G = C.groupby(["attack_type", "mode"]).recall.mean().unstack(1)
    G["loss_top_vs_low"] = G["swadp_low"] - G["swadp_top"]; G["n_test"] = C.groupby("attack_type").n_test.mean().round(0)
    print(G.sort_values("loss_top_vs_low", ascending=False).round(3).to_string())
    # do classes that the noised clients are dominated by lose more recall than the other classes?
    print("\nRecall of attack types that are the dominant type of a NOISED client, minus recall of the other types (per seed, then averaged):")
    for m in ("swadp_top", "swadp_rand", "swadp_low"):
        dom = N[N["mode"] == m].groupby("seed").dominant_type.apply(set); rows = []
        for sd, g in C[C["mode"] == m].groupby("seed"):
            ds = dom.get(sd, set()); a = g[g.attack_type.isin(ds)].recall; b = g[~g.attack_type.isin(ds)].recall
            if len(a) and len(b): rows.append(a.mean() - b.mean())
        x = np.array(rows); t = stats.ttest_1samp(x, 0)
        print(f"  {m}: {x.mean():+.3f} (t={t.statistic:.2f}, p={t.pvalue:.3f}, n={len(x)} seeds)")
    print("\nSize of the noised clients' data (mean n_train per noised client) and severity:")
    print(N.groupby("mode")[["n_train", "severity"]].mean().round(3).to_string())

# ---------- ANALYSIS 2: controls at other alpha (Run 2) ----------
def g(df, m, tau=None):
    d = df[df["mode"] == m]
    if tau is not None: d = d[np.isclose(d.tau.astype(float), tau)]
    return d.set_index("seed").global_f1
def analysis2():
    for A in ("0.1", "1.0"):
        c = pd.read_csv(f"{R}/controls_alpha{A}/p_summary.csv"); ref = pd.read_csv(f"{R}/alpha{A}/p_summary.csv")
        top, rnd, low = g(c, "swadp_top"), g(c, "swadp_rand"), g(c, "swadp_low")
        print(f"\nalpha = {A}: mean F1 most severe {top.mean():.3f}, random {rnd.mean():.3f}, least severe {low.mean():.3f}")
        pt(low, top, "least severe vs most severe"); pt(rnd, top, "random vs most severe"); pt(low, rnd, "least severe vs random")
        u = g(ref, "uniform_dp"); sw = g(ref, "swadp", 0.7)
        print(f"  reference runs (alpha{A} folder): uniform DP {u.mean():.3f}, SW-ADP tau=0.7 {sw.mean():.3f}")
        pt(top, u, "most severe (4 noised) vs uniform DP"); pt(low, u, "least severe (4 noised) vs uniform DP")

# ---------- ANALYSIS 3: run-to-run variation (same seeds, rerun) ----------
def analysis3():
    a = pd.read_csv(f"{R}/controls_sl0.1/p_summary.csv"); b = pd.read_csv(f"{R}/perclass/p_summary.csv")
    print("Same settings and seeds, run twice (earlier run vs the per-class run):")
    for m in ("swadp_top", "swadp_rand", "swadp_low"):
        x, y = g(a, m), g(b, m); k = pd.concat([x, y], axis=1, keys=["first", "second"]).dropna(); d = k["second"] - k["first"]
        print(f"  {m}: mean {k['first'].mean():.3f} -> {k['second'].mean():.3f}; per-seed difference sd {d.std():.3f}, largest {d.abs().max():.3f}, same ordering of seeds: corr {k['first'].corr(k['second']):.2f}")

# ---------- ANALYSIS 4: leakage when severe clients are noised, by bin (bootstrap over seeds) ----------
def analysis4(nboot=5000, seed=0):
    rg = np.random.default_rng(seed)
    for folder, label in (("perclass", "alpha 0.5"), ("controls_alpha0.1", "alpha 0.1"), ("controls_alpha1.0", "alpha 1.0")):
        P = pd.read_csv(f"{R}/{folder}/p_per_client.csv")
        print(f"\n{label}: leakage (rank corr), most-severe variant minus the other variant, 95% CI by resampling seeds")
        for other in ("swadp_low", "swadp_rand"):
            m = P[P["mode"] == "swadp_top"].merge(P[P["mode"] == other], on=["seed", "client"], suffixes=("_t", "_o")); m["d"] = m.rank_corr_t - m.rank_corr_o
            for name, mask in (("mid 0.4-0.7", (m.severity_t >= 0.4) & (m.severity_t <= 0.7)), ("high >0.7", m.severity_t > 0.7)):
                x = m[mask].groupby("seed").d.mean().dropna().to_numpy()
                if len(x) < 3: continue
                bs = np.array([rg.choice(x, len(x)).mean() for _ in range(nboot)]); lo, hi = np.percentile(bs, [2.5, 97.5])
                print(f"  vs {other[6:]:5s} {name:12s}: {x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] n={len(x)}  -> " + ("excludes 0" if lo > 0 or hi < 0 else "includes 0"))

# ---------- ANALYSIS 0: the per-class run's own F1 (rerun of the Experiment 3 controls, paired) ----------
def analysis0():
    c = pd.read_csv(f"{R}/perclass/p_summary.csv"); top, rnd, low = g(c, "swadp_top"), g(c, "swadp_rand"), g(c, "swadp_low")
    print(f"Rerun of the controls (alpha 0.5, 20 seeds): most severe {top.mean():.3f}, random {rnd.mean():.3f}, least severe {low.mean():.3f}")
    pt(low, top, "least severe vs most severe"); pt(rnd, top, "random vs most severe"); pt(low, rnd, "least severe vs random")
