import os
"""
PROPERTY-INFERENCE test for SW-ADP (Colab/GPU). Based on fl_torch.py: three-tier FL (clients -> 3 edges -> cloud) with the baseline paper's model & training setup.
  model   : lightweight 1D-CNN, weighted binary cross-entropy (Attack vs Normal)
  training: Adam lr 0.001, batch 256, 2 local epochs, 25 rounds, 5 warm-up rounds without noise
  DP      : client-side clip+Gaussian noise (local) and edge-side noise (central), eps calibrated by an RDP accountant
  methods : no_dp | uniform_dp (HFL-DP NIDS style) | awe (AWE-DPFL-style budget rule) | swadp (tau sweep) | edge_only
  attack  : per-client membership inference (loss threshold), edge-view + global-model, with an equal-size noise-floor control
NEW: instead of a membership attack, an honest-but-curious EDGE server sees each client's (clipped / noised) update and tries to infer
WHICH ATTACK TYPES the client holds. It builds reference updates from a small auxiliary set of each class (taken from the global
held-out split), and scores each client's update by correlation with those references (reference contrast = class ref minus mean ref).
  dom_hit   : does the top-scoring class equal the client's true dominant class?   (chance = 1/15)
  rank_corr : Spearman between the 15 class scores and the client's true class proportions   (0 = no information)
  null_rc   : same, but with the client's proportions shuffled across classes (control; should be ~0)
Question: do skewed (high-severity) clients reveal more, and does local noise on them (SW-ADP) hide it?
Usage (Colab):  !python fl_torch.py --csv edgeiiot_300k.csv.gz --eps 50 --seeds 0 1 2
Quick test   :  !python fl_torch.py --csv edgeiiot_300k.csv.gz --max_rows 60000 --rounds 8 --seeds 0 --modes no_dp swadp
Caveats: simplified accountant (Gaussian, no subsampling, delta=1e-5, same eps for client- and edge-side noise); MIA threshold
is chosen on the evaluated samples (optimistic); clip/sigma are NOT tuned to the paper's values (it does not publish them).
"""
import argparse, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="edgeiiot_cleaned.csv"); ap.add_argument("--max_rows", type=int, default=0)
ap.add_argument("--eps", type=float, default=50.0); ap.add_argument("--sigma", type=float, default=0.0, help="override calibrated noise multiplier")
ap.add_argument("--clip", type=float, default=5.0); ap.add_argument("--rounds", type=int, default=25); ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--clients", type=int, default=15); ap.add_argument("--edges", type=int, default=3); ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--taus", type=float, nargs="+", default=[0.45, 0.6, 0.75]); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--modes", nargs="+", default=["no_dp", "uniform_dp", "awe", "swadp", "edge_only"])
ap.add_argument("--sigma_local", type=float, default=0.0, help="separate noise multiplier for CLIENT-side noise (default = --sigma)")
ap.add_argument("--probe", action="store_true", help="decoupled leakage probe: train once WITHOUT DP, then apply each noise level to the same updates")
ap.add_argument("--probe_sigmas", type=float, nargs="+", default=[0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
ap.add_argument("--clean", choices=["legacy","none"], default="legacy", help="legacy = old keyword drop of identifier columns; none = use the columns exactly as given (already preprocessed table)")
ap.add_argument("--qc", type=float, default=1.0, help="client participation rate per round (as in the baseline paper)")
ap.add_argument("--qe", type=float, default=1.0, help="edge upload participation rate per round")
ap.add_argument("--eval_last", type=int, default=5, help="also report F1 averaged over the last K rounds (less noisy than the final-round model)")
ap.add_argument("--topfracs", type=float, nargs="+", default=[0.2, 0.33, 0.47], help="for mode swadp_top: noise the top fraction of clients by severity (same NUMBER of noised clients in every seed)")
ap.add_argument("--ref_rounds", type=int, default=5, help="last L rounds the edge observes")
ap.add_argument("--ref_steps", type=int, default=60); ap.add_argument("--aux", type=int, default=1500)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev)
DELTA, POS_WEIGHT = 1e-5, 2.0
N_CL, N_ED, ROUNDS, WARMUP = a.clients, a.edges, a.rounds, a.warmup

# ---------- accountant: sampled-Gaussian RDP (Mironov et al. 2019), same RDP values as Opacus ----------
from scipy.special import gammaln, logsumexp
ORDERS = np.arange(2, 257)
Q_EFF = a.qc * a.qe          # chance that a client's update reaches the cloud in a round
def _lc(n, k): return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
def rdp_sg(q, s, al):
    if q >= 1: return al / (2 * s ** 2)
    k = np.arange(0, al + 1)
    return logsumexp(_lc(al, k) + (al - k) * np.log1p(-q) + k * np.log(q) + (k * k - k) / (2 * s ** 2)) / (al - 1)
def eps_from_sigma(s, T):
    return float(min(T * rdp_sg(Q_EFF, s, int(al)) + np.log((al - 1) / al) - (np.log(DELTA) + np.log(al)) / (al - 1) for al in ORDERS))
def sigma_for_eps(e, T):
    lo, hi = 0.05, 200.0
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if eps_from_sigma(m, T) > e else (lo, m)
    return hi
T_NOISY = max(ROUNDS - WARMUP, 1)
SIGMA = a.sigma if a.sigma > 0 else sigma_for_eps(a.eps, T_NOISY)
SIGMA_L = a.sigma_local if a.sigma_local > 0 else SIGMA
print(f"client-side noise multiplier={SIGMA_L:.3f}; edge-side noise multiplier (below) = sigma")
print(f"noise multiplier sigma={SIGMA:.3f} " + (f"(override; implied eps={eps_from_sigma(SIGMA, T_NOISY):.1f})" if a.sigma > 0 else f"(calibrated for eps={a.eps}, {T_NOISY} noisy rounds)") + f", clip={a.clip}, participation qc={a.qc} qe={a.qe}")

# ---------- data (cleans raw columns too, harmlessly if already clean) ----------
t0 = time.time(); df = pd.read_parquet(a.csv) if a.csv.endswith('.parquet') else pd.read_csv(a.csv, low_memory=False)
DROP = ["ip.src", "ip.dst", "mac", "frame.time", "arp.src", "arp.dst", "tcp.options", "http.file_data", "http.request.full_uri",
        "http.referer", "tcp.payload", "mqtt.msg", "dns.qry.name"]
if a.clean == "legacy": df = df.drop(columns=[c for c in df.columns if any(k in c.lower() for k in DROP)])
df = df.drop_duplicates().dropna(); print(f"clean={a.clean}: {df.shape[1]-2} predictor columns, {len(df)} rows after duplicate/NaN removal")
if a.max_rows: df = df.sample(min(a.max_rows, len(df)), random_state=0).reset_index(drop=True)
y_np = df["Attack_label"].to_numpy().astype(np.float32); types = df["Attack_type"].astype(str).to_numpy()
feat = df.drop(columns=["Attack_label", "Attack_type"]); Xn = np.zeros((len(df), feat.shape[1]), dtype=np.float32)
for j, c in enumerate(feat.columns):
    col = feat[c]
    if not pd.api.types.is_numeric_dtype(col):
        num = pd.to_numeric(col, errors="coerce"); col = num if num.notna().mean() > 0.9 else pd.Series(pd.factorize(col)[0], index=col.index)
    Xn[:, j] = np.nan_to_num(col.to_numpy(dtype=np.float32))
classes = sorted(set(types)); K = len(classes); D = Xn.shape[1]; print(f"data {Xn.shape}, {K} attack types, {time.time()-t0:.0f}s")
perm = np.random.default_rng(42).permutation(len(Xn)); n_test = int(0.2 * len(Xn)); test_idx, train_idx = perm[:n_test], perm[n_test:]
mu, sd = Xn[train_idx].mean(0), Xn[train_idx].std(0) + 1e-6; Xn = np.clip((Xn - mu) / sd, -10, 10)
X = torch.tensor(Xn, device=dev); Y = torch.tensor(y_np, device=dev)

def partition(seed):
    rng = np.random.default_rng(seed); parts = [[] for _ in range(N_CL)]
    for t in classes:
        idx = train_idx[types[train_idx] == t]; rng.shuffle(idx); p = rng.dirichlet([a.alpha] * N_CL)
        for c, s in enumerate(np.split(idx, (np.cumsum(p) * len(idx)).astype(int)[:-1])): parts[c].extend(s.tolist())
    return [np.array(p) for p in parts]
def skew(idx):
    cnt = np.array([(types[idx] == t).sum() for t in classes], float); p = cnt / cnt.sum(); q = p[p > 0]
    return dict(severity=1 - (-(q * np.log2(q)).sum() / np.log2(K)), max_share=p.max(), missing_share=1 - (cnt > 0).mean())

# ---------- model ----------
class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(8))
        s.f = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return s.f(s.c(x.unsqueeze(1))).squeeze(1)
model = CNN().to(dev)
p2v = lambda: torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
def set_w(v): torch.nn.utils.vector_to_parameters(v, model.parameters())
torch.manual_seed(0); W0 = p2v()
@torch.no_grad()
def logits_of(v, idx):
    set_w(v); out = []
    for s in range(0, len(idx), 8192): out.append(model(X[torch.as_tensor(idx[s:s + 8192], device=dev)]))
    return torch.cat(out)
def local_train(v, idx, g):
    set_w(v.clone()); opt = torch.optim.Adam(model.parameters(), lr=a.lr); model.train()
    for _ in range(a.epochs):
        order = idx[g.permutation(len(idx))]
        for s in range(0, len(order), a.batch):
            b = torch.as_tensor(order[s:s + a.batch], device=dev); yb = Y[b]
            loss = nn.functional.binary_cross_entropy_with_logits(model(X[b]), yb, weight=torch.where(yb == 1, POS_WEIGHT, 1.0))
            opt.zero_grad(); loss.backward(); opt.step()
    return p2v() - v
def clipv(d, c): return d * min(1.0, c / (d.norm().item() + 1e-12))
def metrics(v, idx):
    pred = (logits_of(v, idx) > 0).float().cpu().numpy(); t = y_np[idx]
    tp = ((pred == 1) & (t == 1)).sum(); fp = ((pred == 1) & (t == 0)).sum(); fn = ((pred == 0) & (t == 1)).sum()
    return (pred == t).mean(), 2 * tp / max(2 * tp + fp + fn, 1)
def bce_np(v, idx):
    z = logits_of(v, idx); l = nn.functional.binary_cross_entropy_with_logits(z, Y[torch.as_tensor(idx, device=dev)], reduction="none"); return l.cpu().numpy()
def mia(v, mem, non, rng, k):
    k = min(k, len(mem), len(non))
    if k < 30: return np.nan
    lm = bce_np(v, rng.choice(mem, k, replace=False)); ln = bce_np(v, rng.choice(non, k, replace=False))
    cand = np.quantile(np.concatenate([lm, ln]), np.linspace(0.02, 0.98, 49))
    return max(0.5 * ((lm <= th).mean() + (ln > th).mean()) for th in cand)


from scipy.stats import spearmanr
cls_index = {t: i for i, t in enumerate(classes)}
types_idx = np.array([cls_index[t] for t in types])
aux_pool = {c: test_idx[types_idx[test_idx] == c] for c in range(K)}
def ref_train(v, idx, g, steps):
    set_w(v.clone()); opt = torch.optim.Adam(model.parameters(), lr=a.lr); model.train()
    for _ in range(steps):
        b = torch.as_tensor(idx[g.integers(0, len(idx), size=min(a.batch, max(len(idx), 8)))], device=dev); yb = Y[b]
        loss = nn.functional.binary_cross_entropy_with_logits(model(X[b]), yb, weight=torch.where(yb == 1, POS_WEIGHT, 1.0))
        opt.zero_grad(); loss.backward(); opt.step()
    return p2v() - v
def cosv(u, M): return (M @ u) / (M.norm(dim=1) * u.norm() + 1e-12)

def run(mode, tau, seed):
    _orig_mode = mode                                       # CLASS LOG (copy only)
    rng = np.random.default_rng(1000 + seed); g = np.random.default_rng(2000 + seed); tg = torch.Generator(device=dev); tg.manual_seed(3000 + seed)
    parts = partition(seed); tr, te = [], []
    for p in parts: p = rng.permutation(p); k = int(0.15 * len(p)); te.append(p[:k]); tr.append(p[k:])
    sk = [skew(p) for p in tr]; sev = np.array([s["severity"] for s in sk]); n = np.array([len(p) for p in tr], float); eo = np.arange(N_CL) % N_ED
    ns = None                          # which clients add local noise in swadp-style modes
    if mode in ("swadp_top", "swadp_low", "swadp_rand"):   # fixed NUMBER of noised clients per seed
        k_ = max(1, int(round(tau * N_CL))); order_ = np.argsort(-sev)
        if mode == "swadp_top": pick_ = order_[:k_]                                   # the k MOST severe clients
        elif mode == "swadp_low": pick_ = order_[::-1][:k_]                           # control: the k LEAST severe clients
        else: pick_ = np.random.default_rng(9000 + seed).choice(N_CL, k_, replace=False)   # control: k random clients
        ns = np.zeros(N_CL, bool); ns[pick_] = True; mode = "swadp"
    elif mode == "swadp": ns = sev > tau
    n_noised = int(ns.sum()) if ns is not None else (N_CL if mode in ("uniform_dp", "awe") else 0)
    f1_hist = []
    w = W0.clone(); acc_sc = torch.zeros(N_CL, K, device=dev); acc_pr = torch.zeros(len(a.probe_sigmas), N_CL, K, device=dev); rg = np.random.default_rng(5000 + seed)
    props = np.array([[ (types_idx[p] == c).mean() for c in range(K)] for p in tr])
    rp = np.random.default_rng(7000 + seed)       # same participation draws for every method (paired comparison)
    for r in range(ROUNDS):
        noisy = (mode != "no_dp") and r >= WARMUP
        part = rp.random(N_CL) < a.qc; upl = rp.random(N_ED) < a.qe
        part = part & upl[eo]                          # a client reaches the cloud only if it is selected AND its edge uploads
        if not part.any(): continue
        raw = {c: local_train(w, tr[c], g) for c in range(N_CL) if part[c]}
        sig_k = np.full(N_CL, SIGMA_L)
        if mode == "awe":
            pc = [c for c in range(N_CL) if part[c]]; v = np.array([raw[c].var().item() for c in pc]); sh = v / v.sum(); sig_k = np.full(N_CL, SIGMA_L); sig_k[pc] = np.clip(SIGMA_L / (len(pc) * sh), 0.25 * SIGMA_L, 4 * SIGMA_L)
        sent = {}
        for c in range(N_CL):
            if not part[c]: continue
            d = raw[c]
            if noisy:
                d = clipv(d, a.clip)
                if mode in ("uniform_dp", "awe") or (mode == "swadp" and ns[c]):
                    d = d + torch.randn(d.shape, device=dev, generator=tg) * (sig_k[c] * a.clip)
            sent[c] = d
        if r >= ROUNDS - a.ref_rounds:            # edge observes sent updates and builds class references at the current global model
            refs = torch.stack([ref_train(w, aux_pool[c][:a.aux], rg, a.ref_steps) if len(aux_pool[c]) >= 8 else torch.zeros_like(w) for c in range(K)])
            refs = refs - refs.mean(0, keepdim=True)
            for c in sent:
                acc_sc[c] += cosv(sent[c], refs)
                if a.probe:
                    cl = clipv(raw[c], a.clip)
                    for j, sg in enumerate(a.probe_sigmas): acc_pr[j, c] += cosv(cl + torch.randn(cl.shape, device=dev, generator=tg) * (sg * a.clip), refs)
        eu, en = [], []
        for e in range(N_ED):
            mem = [c for c in sent if eo[c] == e]
            if not mem: continue
            ws = n[mem] / n[mem].sum(); agg = sum(float(wi) * sent[c] for wi, c in zip(ws, mem))
            if noisy: agg = clipv(agg, a.clip) + torch.randn(agg.shape, device=dev, generator=tg) * (SIGMA * a.clip / len(mem))
            eu.append(agg); en.append(n[mem].sum())
        if not eu: continue
        en = np.array(en) / sum(en); w = w + sum(float(x) * u for x, u in zip(en, eu))
        if r >= ROUNDS - a.eval_last: f1_hist.append(float(metrics(w, test_idx)[1]))
    acc, f1 = metrics(w, test_idx)
    if os.environ.get("CLASS_OUT"):                         # CLASS LOG (copy only)
        _pred = (logits_of(w, test_idx) > 0).float().cpu().numpy(); _yt = y_np[test_idx]; _tt = types[test_idx]
        _out = os.environ["CLASS_OUT"]; _new = not os.path.exists(_out)
        with open(_out, "a") as _f:
            if _new: _f.write("mode,tau,seed,attack_type,n_test,recall\n")
            for _c in classes:
                _m = _tt == _c
                if _m.sum(): _f.write(f"{_orig_mode},{tau},{seed},{_c},{int(_m.sum())},{float((_pred[_m] == _yt[_m]).mean())}\n")
        if ns is not None:
            _new2 = not os.path.exists(_out + ".noised")
            with open(_out + ".noised", "a") as _f:
                if _new2: _f.write("mode,tau,seed,client,dominant_type,severity,n_train\n")
                for _c in range(N_CL):
                    if ns[_c]: _f.write(f"{_orig_mode},{tau},{seed},{_c},{classes[int(props[_c].argmax())]},{float(sev[_c]):.4f},{len(tr[_c])}\n")
    local_f1 = [float(metrics(w, te[c])[1]) if len(te[c]) >= 20 else float("nan") for c in range(N_CL)]   # global model on each client's OWN held-out data
    sc = acc_sc.cpu().numpy(); dom = props.argmax(1)
    dom_hit = (sc.argmax(1) == dom).astype(float)
    rc = np.array([spearmanr(sc[c], props[c])[0] for c in range(N_CL)])
    nrc = np.array([np.mean([spearmanr(sc[c], rg.permutation(props[c]))[0] for _ in range(20)]) for c in range(N_CL)])   # null: class mix shuffled across classes
    pr = None
    if a.probe:
        sp = acc_pr.cpu().numpy(); pr = [(sg, [spearmanr(sp[j, c], props[c])[0] for c in range(N_CL)], [float(sp[j, c].argmax() == dom[c]) for c in range(N_CL)]) for j, sg in enumerate(a.probe_sigmas)]
    return acc, f1, sk, dom_hit, rc, nrc, pr, dict(f1_lastk=float(np.mean(f1_hist)) if f1_hist else float(f1), n_noised=n_noised, local_f1=local_f1)

configs = []
for m in a.modes:
    if m == "swadp": configs += [("swadp", t) for t in a.taus]
    elif m in ("swadp_top", "swadp_low", "swadp_rand"): configs += [(m, f) for f in a.topfracs]
    elif m == "edge_only": configs.append(("edge_only", 2.0))
    else: configs.append((m, None))
rows, prow, probe_rows = [], [], []
if a.probe: configs = [("no_dp", None)]
for mode, tau in configs:
    for sd_ in a.seeds:
        t1 = time.time(); acc, f1, sk, dh, rc, nrc, pr, ex = run("swadp" if mode == "edge_only" else mode, 0 if tau is None else tau, sd_)
        rows.append(dict(mode=mode, tau=tau, seed=sd_, global_acc=acc, global_f1=f1, f1_lastk=ex["f1_lastk"], n_noised=ex["n_noised"]))
        if pr is not None:
            for sg, rcs, dhs in pr:
                for c in range(N_CL): probe_rows.append(dict(seed=sd_, client=c, severity=sk[c]["severity"], sigma=sg, rank_corr=rcs[c], dom_hit=dhs[c]))
        for c in range(N_CL): prow.append(dict(mode=mode, tau=tau, seed=sd_, client=c, local_f1=ex["local_f1"][c], **sk[c], dom_hit=dh[c], rank_corr=rc[c], null_rc=nrc[c]))
        print(f"{mode:10s} tau={tau} seed={sd_} f1={f1:.4f} dom_hit={dh.mean():.2f} rank_corr={np.nanmean(rc):.3f} null={np.nanmean(nrc):.3f} ({time.time()-t1:.0f}s)", flush=True)
if a.probe:
    PR = pd.DataFrame(probe_rows); PR.to_csv("p_probe.csv", index=False); PR["bin"] = pd.cut(PR["severity"], [0, 0.4, 0.7, 1.0], labels=["low <0.4", "mid 0.4-0.7", "high >0.7"])
    t1 = PR.pivot_table(index="sigma", columns="bin", values="rank_corr", aggfunc="mean", observed=False).round(3); t1["ALL"] = PR.groupby("sigma")["rank_corr"].mean().round(3)
    print(f"\n=== DECOUPLED PROBE: leakage (rank_corr) when noise multiplier sigma is applied to the SAME no-DP updates ({PR.seed.nunique()} seeds, {PR.client.nunique()*PR.seed.nunique()} clients) ===")
    print("(sigma 0 = clean update; client noise std = sigma x clip; chance level of rank_corr = 0)"); print(t1.to_string())
    print("\n=== Derived: SW-ADP vs uniform at the same client noise level (mean rank_corr over ALL clients | over HIGH-severity clients) ===")
    out = []
    base0 = PR[PR.sigma == 0].set_index(["seed", "client"])["rank_corr"]
    for sg in [x for x in a.probe_sigmas if x > 0]:
        noisy = PR[PR.sigma == sg].set_index(["seed", "client"]); sev_ = noisy["severity"]; rr = noisy["rank_corr"]
        row = {"sigma_local": sg, "uniform_all": round(rr.mean(), 3), "uniform_high": round(rr[sev_ > 0.7].mean(), 3), "edge_only_all": round(base0.mean(), 3), "edge_only_high": round(base0[sev_ > 0.7].mean(), 3)}
        for tau_ in [0.45, 0.6, 0.75]:
            mix = rr.where(sev_ > tau_, base0); row[f"swadp{tau_}_all"] = round(mix.mean(), 3); row[f"swadp{tau_}_high"] = round(mix[sev_ > 0.7].mean(), 3); row[f"share_noised{tau_}"] = round((sev_ > tau_).mean(), 2)
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))
    print("\nRead: a severity-based switch is worth it if swadp*_high is close to uniform_high (severe clients hidden) while swadp*_all noises far fewer clients. Utility comes from the separate training runs.")
    raise SystemExit
R, P = pd.DataFrame(rows), pd.DataFrame(prow); R.to_csv("p_summary.csv", index=False); P.to_csv("p_per_client.csv", index=False)
pick = lambda m, t: P[(P["mode"] == m) & ((P["tau"] == t) if t is not None else P["tau"].isna())]; key = lambda m, t: f"{m} {t if t is not None else ''}".strip()
bins, labs = [0, 0.4, 0.7, 1.0], ["low <0.4", "mid 0.4-0.7", "high >0.7"]
S, B = [], {}
for m, t in configs:
    q = R[(R["mode"] == m) & ((R["tau"] == t) if t is not None else R["tau"].isna())]; pc = pick(m, t).copy(); pc["bin"] = pd.cut(pc["severity"], bins, labels=labs)
    S.append(dict(method=key(m, t), F1=round(q.global_f1.mean(), 3), F1_lastK=round(q.f1_lastk.mean(), 3), n_noised=round(q.n_noised.mean(), 1), dom_hit=round(pc.dom_hit.mean(), 3), rank_corr=round(pc.rank_corr.mean(), 3), null_rc=round(pc.null_rc.mean(), 3),
                  corr_sev_rc=round(pc[["severity", "rank_corr"]].corr(method="spearman").iloc[0, 1], 2)))
    B[key(m, t)] = pc.groupby("bin", observed=False)["rank_corr"].mean().round(3).to_dict()
print(f"\n=== PROPERTY INFERENCE (edge sigma={SIGMA:.3f}, client sigma={SIGMA_L:.3f}; chance dom_hit = {1/K:.3f}; rank_corr/null_rc = 0 means no information) ===")
print(pd.DataFrame(S).to_string(index=False))
print("\n=== rank_corr by client severity bin (higher = edge learns more about the client's attack types) ===")
print(pd.DataFrame(B).T.to_string())
print("\nRead: compare no_dp vs null_rc first. If no_dp rank_corr is not clearly above null_rc, the attack finds nothing.")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for (m, t), c in zip([("no_dp", None), ("uniform_dp", None), ("edge_only", 2.0)], ["green", "red", "purple"]):
    if m in a.modes: q = pick(m, t); ax[0].scatter(q.severity, q.rank_corr, c=c, alpha=0.5, s=18, label=m)
ax[0].axhline(0, c="k", lw=0.8); ax[0].set_xlabel("client severity"); ax[0].set_ylabel("rank_corr (edge learns client's class mix)"); ax[0].legend(); ax[0].set_title("Property leakage vs severity")
for r_ in S: ax[1].scatter(r_["F1"], r_["rank_corr"], s=60); ax[1].annotate(r_["method"], (r_["F1"], r_["rank_corr"]), fontsize=7)
ax[1].set_xlabel("global F1"); ax[1].set_ylabel("mean rank_corr (leakage)"); ax[1].set_title("Privacy-utility (property inference)")
plt.tight_layout(); plt.savefig("p_property_inference.png", dpi=150)
print("saved: p_summary.csv p_per_client.csv p_property_inference.png")
