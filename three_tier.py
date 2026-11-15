"""One round of the three-tier flow on AWS using the REAL experiment data:
real per-client attack counts and real CNN updates exported from the notebook (seed SEED, first noisy round)."""
import json, sys
import boto3
import numpy as np

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
REGION, TAU = "us-east-1", 0.7
CLIP, SIGMA_LOCAL, SIGMA_EDGE = 5.0, 0.1, 0.03

meta = json.load(open(f"clients_seed{SEED}.json"))
raw = np.load(f"raw_updates_seed{SEED}.npy").astype(np.float64)
classes, counts, n_tr = meta["classes"], np.array(meta["counts"]), np.array(meta["n_train"], float)
sev_nb, eo = np.array(meta["severity"]), np.array(meta["edge_of_client"])
N_CL, K = counts.shape
lam = boto3.client("lambda", region_name=REGION)

def call(name, payload):
    resp = lam.invoke(FunctionName=name, Payload=json.dumps(payload).encode())
    return json.loads(json.loads(resp["Payload"].read())["body"])

def clip(v): return v * min(1.0, CLIP / (np.linalg.norm(v) + 1e-12))
rng = np.random.default_rng(123)
sent, clean = [], []
print(f"{'client':>6} {'edge':>4} {'sev(Lambda)':>11} {'sev(notebook)':>13} {'noise':>6} {'norm sent':>9}")
worst = 0.0
for c in range(N_CL):
    dec = call("swadp-severity-service", {"counts": {k: int(v) for k, v in zip(classes, counts[c])},
                                          "n_classes": K, "tau": TAU})
    worst = max(worst, abs(dec["severity"] - sev_nb[c]))
    u = clip(raw[c]); clean.append(u.copy())              # every client clips after warm-up
    if dec["add_noise"]:
        u = u + rng.normal(0.0, SIGMA_LOCAL * CLIP, u.shape)   # noise only above tau
    sent.append(u)
    print(f"{c:>6} {eo[c]:>4} {dec['severity']:>11.4f} {sev_nb[c]:>13.4f} {str(dec['add_noise']):>6} {np.linalg.norm(u):>9.2f}")
print(f"\nmax |severity(Lambda) - severity(notebook)| = {worst:.5f}")

def tiers(updates, sigma_edge):
    aggs, sizes = [], []
    for e in sorted(set(eo.tolist())):
        mem = [c for c in range(N_CL) if eo[c] == e]
        out = call("swadp-edge", {"updates": [np.round(updates[c], 7).tolist() for c in mem],
                                  "sizes": [float(n_tr[c]) for c in mem], "sigma": sigma_edge, "clip": CLIP, "seed": e})
        aggs.append(out["aggregate"]); sizes.append(out["n_samples"])
        print(f"  edge {e}: {out['n_clients']} clients, aggregate norm {out['norm']:.3f}")
    g = call("swadp-cloud", {"aggregates": aggs, "sizes": sizes})
    return np.array(g["global_update"]), g

print("\nWith noise (as in the experiments):")
g_noisy, g = tiers(sent, SIGMA_EDGE)
print(f"  cloud: {g['n_edges']} edges combined, global update norm {np.linalg.norm(g_noisy):.3f}")

# check: Lambda path with no noise at all equals the same aggregation computed locally
print("\nCheck (no noise anywhere): Lambda edge+cloud against a local calculation")
g_lam, _ = tiers(clean, 0.0)
loc_edges, loc_sizes = [], []
for e in sorted(set(eo.tolist())):
    mem = [c for c in range(N_CL) if eo[c] == e]
    ws = n_tr[mem] / n_tr[mem].sum(); a = sum(w * clean[c] for w, c in zip(ws, mem)); loc_edges.append(clip(a)); loc_sizes.append(n_tr[mem].sum())
wl = np.array(loc_sizes) / sum(loc_sizes); g_loc = sum(w * a for w, a in zip(wl, loc_edges))
print(f"  max |Lambda - local| over {g_loc.size} parameters = {np.abs(g_lam - g_loc).max():.2e}")