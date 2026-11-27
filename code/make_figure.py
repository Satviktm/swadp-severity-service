# Thesis figures for SW-ADP. Run in Colab after mounting Drive.
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

R   = os.environ.get("RES", "/content/drive/MyDrive/thesis/data/results")
OUT = os.environ.get("OUT", "/content/drive/MyDrive/thesis/figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "savefig.dpi": 300})
C_U, C_S, C_N = "#555555", "#0072B2", "#D55E00"      # uniform, SW-ADP, highlight (colour-blind safe)

def load(folder, mode, tau=None):
    d = pd.read_csv(f"{R}/{folder}/p_summary.csv")
    d = d[d["mode"] == mode]
    if tau is not None: d = d[np.isclose(d["tau"], tau)]
    return d.set_index("seed")["global_f1"].sort_index()

def ci95(x):
    x = np.asarray(x, float); m = x.mean()
    h = stats.t.ppf(0.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, h

def strip(ax, xpos, vals, color, rng, w=0.12):
    # dots are centred exactly on the category position, with small symmetric jitter
    ax.scatter(xpos + rng.uniform(-w, w, len(vals)), vals, s=14, color=color, alpha=0.45,
               edgecolor="none", zorder=2)
    m, h = ci95(vals)
    ax.errorbar(xpos, m, yerr=h, fmt="D", color="black", mfc="white", ms=6, capsize=4, lw=1.4, zorder=4)

rng = np.random.default_rng(0)

# ---- Fig 1: F1 by method, alpha = 0.5 (seeds 0-19), y axis fixed to [0, 1] ----------------
u   = load("tau_sweep", "uniform_dp")
sets = [("Uniform DP", u, C_U),
        ("SW-ADP\n$\\tau$=0.5", load("tau_sweep", "swadp", 0.5), C_S),
        ("SW-ADP\n$\\tau$=0.6", load("tau_sweep", "swadp", 0.6), C_S),
        ("SW-ADP\n$\\tau$=0.7", load("fixedtau_sl0.1", "swadp", 0.7), C_S)]
fig, ax = plt.subplots(figsize=(6, 3.6))
for i, (lab, v, c) in enumerate(sets): strip(ax, i, v.values, c, rng)
ax.set_xticks(range(len(sets))); ax.set_xticklabels([s[0] for s in sets])
ax.set_ylim(0, 1.02); ax.set_ylabel("Global macro F1"); ax.set_xlim(-0.6, len(sets)-0.4)
ax.set_title("Global F1 over 20 seeds (dots = seeds, diamond = mean, bars = 95% CI)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_f1_by_method.png"); fig.savefig(f"{OUT}/fig1_f1_by_method.pdf"); plt.close(fig)

# ---- Fig 2: paired difference per seed (SW-ADP tau=0.7 minus uniform), all 40 seeds -------
a = (load("fixedtau_sl0.1", "swadp", 0.7) - u).dropna()
fu, fw = load("fresh_sl0.1", "uniform_dp"), load("fresh_sl0.1", "swadp", 0.7)
b = (fw - fu).dropna()
d = pd.concat([a, b]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6, 3.4))
x = np.arange(len(d)); order = d.sort_values().index
ax.bar(range(len(d)), d.loc[order].values,
       color=[C_S if v > 0 else C_N for v in d.loc[order].values], width=0.8)
ax.axhline(0, color="black", lw=1)
ax.set_xlabel("Seed (sorted by difference)"); ax.set_ylabel("F1 difference\n(SW-ADP $-$ uniform DP)")
ax.set_title(f"Paired difference, {len(d)} seeds: SW-ADP better on {(d>0).sum()}, worse on {(d<0).sum()}", fontsize=9)
ax.set_xlim(-1, len(d))
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_paired_difference.png"); fig.savefig(f"{OUT}/fig2_paired_difference.pdf"); plt.close(fig)

# ---- Fig 3: sensitivity to data skew alpha ------------------------------------------------
rows = [("0.1", "alpha0.1"), ("0.5", None), ("1.0", "alpha1.0")]
fig, ax = plt.subplots(figsize=(6, 3.6)); pos = 0; ticks = []; labs = []
for al, fol in rows:
    if fol: uu, ww = load(fol, "uniform_dp", None), load(fol, "swadp", 0.7)
    else:   uu, ww = u, load("fixedtau_sl0.1", "swadp", 0.7)
    strip(ax, pos-0.2, uu.values, C_U, rng, 0.08); strip(ax, pos+0.2, ww.values, C_S, rng, 0.08)
    ticks.append(pos); labs.append(f"$\\alpha$ = {al}"); pos += 1
ax.set_xticks(ticks); ax.set_xticklabels(labs); ax.set_ylim(0, 1.02); ax.set_xlim(-0.6, 2.6)
ax.set_ylabel("Global macro F1")
ax.scatter([], [], color=C_U, label="Uniform DP"); ax.scatter([], [], color=C_S, label="SW-ADP $\\tau$=0.7")
ax.legend(loc="lower right", frameon=False)
ax.set_title("Effect of data skew (smaller $\\alpha$ = more non-IID), 20 seeds each", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_alpha_sensitivity.png"); fig.savefig(f"{OUT}/fig3_alpha_sensitivity.pdf"); plt.close(fig)

# ---- Fig 4: leakage vs client noise (decoupled probe, 20 seeds) -------------------------
sig  = [0, 0.05, 0.10, 0.20, 0.30, 0.50]
high = [0.297, 0.121, 0.112, 0.015, 0.064, 0.040]
allc = [0.066, 0.007, 0.020, 0.013, 0.021, 0.007]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(sig, high, "o-", color=C_N, label="High-severity clients (severity > 0.7)")
ax.plot(sig, allc, "s--", color=C_U, label="All clients")
ax.axhline(0, color="black", lw=1, label="Chance level (no leakage)")
ax.set_xticks(sig); ax.set_xticklabels([str(v) for v in sig])
ax.set_xlim(-0.02, 0.52)
ax.set_xlabel("Client noise multiplier $\\sigma$ (noise std = $\\sigma\\times$ clip)")
ax.set_ylabel("Attack-mix leakage (rank correlation)")
ax.set_ylim(0, 0.35); ax.legend(frameon=False, loc="upper right")
ax.set_title("Leakage falls quickly once noise is added (mean over 20 seeds)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_leakage_vs_noise.png"); fig.savefig(f"{OUT}/fig4_leakage_vs_noise.pdf"); plt.close(fig)
print("saved to", OUT, sorted(os.listdir(OUT)))
