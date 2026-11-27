# ======== CELL 0: setup (run once) ========
import os, numpy as np, pandas as pd
from scipy import stats
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception: pass
R = os.environ.get("RES", "/content/drive/MyDrive/thesis/data/results")
D = os.environ.get("DAT", "/content/drive/MyDrive/thesis/data")

# ======== CELL 1: do severe clients hold more of the data? (no training) ========
def check1(csv=f"{D}/D_full.parquet", max_rows=250000, seeds=range(20), n_noise=4, N_CL=15):
    df = pd.read_parquet(csv) if csv.endswith(".parquet") else pd.read_csv(csv, low_memory=False)
    df = df.drop_duplicates().dropna()
    if max_rows: df = df.sample(min(max_rows, len(df)), random_state=0).reset_index(drop=True)
    types = df["Attack_type"].astype(str).to_numpy(); classes = sorted(set(types)); K = len(classes)
    perm = np.random.default_rng(42).permutation(len(df)); n_test = int(0.2 * len(df)); train_idx = perm[n_test:]
    def partition(seed, alpha=0.5):
        rng = np.random.default_rng(seed); parts = [[] for _ in range(N_CL)]
        for t in classes:
            idx = train_idx[types[train_idx] == t]; rng.shuffle(idx); p = rng.dirichlet([alpha] * N_CL)
            for c, s in enumerate(np.split(idx, (np.cumsum(p) * len(idx)).astype(int)[:-1])): parts[c].extend(s.tolist())
        return [np.array(p) for p in parts]
    def sev_of(idx):
        cnt = np.array([(types[idx] == t).sum() for t in classes], float); p = cnt / cnt.sum(); q = p[p > 0]
        return 1 - (-(q * np.log2(q)).sum() / np.log2(K))
    rows = []
    for sd in seeds:
        rng = np.random.default_rng(1000 + sd); tr = []
        for p in partition(sd): p = rng.permutation(p); k = int(0.15 * len(p)); tr.append(p[k:])
        n = np.array([len(p) for p in tr], float); sev = np.array([sev_of(p) for p in tr]); o = np.argsort(-sev)
        rows.append(dict(seed=sd, top=n[o[:n_noise]].sum() / n.sum(), low=n[o[::-1][:n_noise]].sum() / n.sum(),
                         corr=stats.spearmanr(sev, n)[0], noised_frac=n_noise / N_CL))
    r = pd.DataFrame(rows)
    print(f"Share of all training samples held by the {n_noise} noised clients (mean over {len(r)} seeds):")
    print(f"  most severe : {r.top.mean():.3f}   least severe : {r.low.mean():.3f}   if random : {n_noise/N_CL:.3f}")
    t = stats.ttest_rel(r.top, r.low); print(f"  most vs least severe: diff {(r.top-r.low).mean():+.3f}, t={t.statistic:.2f}, p={t.pvalue:.3f}, most-severe holds more in {(r.top>r.low).sum()}/{len(r)} seeds")
    print(f"  Spearman(severity, client size) averaged over seeds: {r['corr'].mean():+.2f}")
    return r

# ======== CELL 2: does uniform DP improve with 30 clients? (existing results) ========
def check2():
    a = pd.read_csv(f"{R}/tau_sweep/p_summary.csv"); a = a[a["mode"] == "uniform_dp"].set_index("seed").global_f1
    b = pd.read_csv(f"{R}/clients30_sl0.1/p_summary.csv"); b = b[b["mode"] == "uniform_dp"].set_index("seed").global_f1
    k = pd.concat([a, b], axis=1, keys=["c15", "c30"]).dropna(); d = k.c30 - k.c15; t = stats.ttest_rel(k.c30, k.c15)
    print(f"Uniform DP, seeds {k.index.min()}-{k.index.max()}: 15 clients {k.c15.mean():.3f}, 30 clients {k.c30.mean():.3f}, diff {d.mean():+.3f}, t={t.statistic:.2f}, p={t.pvalue:.3f}, 30 better in {(d>0).sum()}/{len(d)}")

# ======== CELL 3: who gains and who loses in the alpha runs? (existing results) ========
def check3(folder, tau, ref_folder=None):
    P = pd.read_csv(f"{R}/{folder}/p_per_client.csv")
    U = pd.read_csv(f"{R}/{ref_folder or folder}/p_per_client.csv")
    if "local_f1" not in P.columns or "local_f1" not in U.columns: print(folder, ": no local_f1 column"); return
    S = P[(P["mode"] == "swadp") & np.isclose(P.tau.astype(float), tau)]; Uu = U[U["mode"] == "uniform_dp"]
    m = S.merge(Uu, on=["seed", "client"], suffixes=("_s", "_u")).dropna(subset=["local_f1_s", "local_f1_u"])
    m["noised"] = m.severity_s > tau; m["d"] = m.local_f1_s - m.local_f1_u
    per = m.groupby(["seed", "noised"]).d.mean().unstack()
    print(f"\n{folder}  (tau={tau}): clients per seed above tau {m.groupby('seed').noised.sum().mean():.1f}; mean severity all {m.severity_s.mean():.2f}, noised {m[m.noised].severity_s.mean():.2f}")
    for flag, name in ((True, "noised clients (above tau)"), (False, "clean clients (below tau)")):
        if flag in per.columns:
            x = per[flag].dropna(); t = stats.ttest_1samp(x, 0)
            print(f"  local F1, SW-ADP minus uniform, {name}: {x.mean():+.3f} (t={t.statistic:.2f}, p={t.pvalue:.3f}, n={len(x)} seeds)")

# ======== CELL 4: is the leakage difference larger than noise? (existing results, bootstrap over seeds) ========
def check4(folder, tau, nboot=5000, seed=0):
    P = pd.read_csv(f"{R}/{folder}/p_per_client.csv")
    S = P[(P["mode"] == "swadp") & np.isclose(P.tau.astype(float), tau)]; Uu = P[P["mode"] == "uniform_dp"]
    m = S.merge(Uu, on=["seed", "client"], suffixes=("_s", "_u")); m["d"] = m.rank_corr_s - m.rank_corr_u
    rg = np.random.default_rng(seed); print(f"\n{folder}  SW-ADP tau={tau} minus uniform, leakage (rank corr), 95% CI by resampling seeds:")
    bins = {"all": m.severity_s > -1, "low <0.4": m.severity_s < 0.4, "mid 0.4-0.7": (m.severity_s >= 0.4) & (m.severity_s <= 0.7), "high >0.7": m.severity_s > 0.7}
    for name, mask in bins.items():
        x = m[mask].groupby("seed").d.mean().dropna().to_numpy()
        if len(x) < 3: print(f"  {name:12s}: too few seeds"); continue
        bs = np.array([rg.choice(x, len(x)).mean() for _ in range(nboot)]); lo, hi = np.percentile(bs, [2.5, 97.5])
        flag = "excludes 0" if lo > 0 or hi < 0 else "includes 0 (within noise)"
        print(f"  {name:12s}: {x.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  n={len(x)} seeds  -> {flag}")
