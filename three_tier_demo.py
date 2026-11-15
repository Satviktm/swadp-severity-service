"""One round of the three-tier flow on AWS: plants (this script) -> edge Lambda -> cloud Lambda.
Plant updates are random placeholders; the point is the flow and the severity-based noise decision."""
import json
import boto3
import numpy as np

REGION, TAU, K, N_CLIENTS, N_EDGES = "us-east-1", 0.7, 15, 15, 3
DIM, CLIP, SIGMA_LOCAL, SIGMA_EDGE = 1000, 5.0, 0.1, 0.03

lam = boto3.client("lambda", region_name=REGION)

def call(name, payload):
    resp = lam.invoke(FunctionName=name, Payload=json.dumps(payload).encode())
    return json.loads(json.loads(resp["Payload"].read())["body"])

rng = np.random.default_rng(2)        # same seed as demo_client.py, so the same plants
rng_u = np.random.default_rng(7)      # separate generator for the placeholder updates and noise
by_edge = {e: [] for e in range(N_EDGES)}
print(f"{'plant':>5} {'edge':>4} {'severity':>8} {'noise':>6} {'norm sent':>9}")
for c in range(N_CLIENTS):
    p = rng.dirichlet(np.full(K, 0.1))
    counts = {f"attack_{i}": int(v) for i, v in enumerate(rng.multinomial(1000, p))}
    dec = call("swadp-severity-service", {"counts": counts, "n_classes": K, "tau": TAU})
    u = rng_u.normal(0.0, 1.0, DIM)                      # placeholder local update
    u = u * min(1.0, CLIP / np.linalg.norm(u))           # clip to norm CLIP
    if dec["add_noise"]:
        u = u + rng_u.normal(0.0, SIGMA_LOCAL * CLIP, DIM)   # local noise only above tau
    by_edge[c % N_EDGES].append(u.tolist())
    print(f"{c:>5} {c % N_EDGES:>4} {dec['severity']:>8.4f} {str(dec['add_noise']):>6} {np.linalg.norm(u):>9.2f}")

aggs = []
print(f"\n{'edge':>4} {'plants':>6} {'aggregate norm':>14}")
for e in range(N_EDGES):
    out = call("swadp-edge", {"updates": by_edge[e], "sigma": SIGMA_EDGE, "clip": CLIP, "seed": e})
    aggs.append(out["aggregate"])
    print(f"{e:>4} {out['n_clients']:>6} {out['norm']:>14.2f}")

g = call("swadp-cloud", {"aggregates": aggs})
print(f"\ncloud: combined {g['n_edges']} edge aggregates, global update norm {g['norm']:.2f}")