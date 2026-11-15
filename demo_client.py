
# Calls the deployed severity Lambda for 15 simulated plants and prints each decision.
import json
import boto3
import numpy as np

FUNCTION = "swadp-severity-service"
REGION = "us-east-1"
TAU, K, N_CLIENTS = 0.7, 15, 15

lam = boto3.client("lambda", region_name=REGION)
rng = np.random.default_rng(2)          # fixed seed so the table is reproducible
rows = []
for c in range(N_CLIENTS):
    p = rng.dirichlet(np.full(K, 0.1))   # strongly skewed attack mixes
    counts = {f"attack_{i}": int(v) for i, v in enumerate(rng.multinomial(1000, p))}
    resp = lam.invoke(FunctionName=FUNCTION,
                      Payload=json.dumps({"counts": counts, "n_classes": K, "tau": TAU}).encode())
    out = json.loads(json.loads(resp["Payload"].read())["body"])
    top = max(counts, key=counts.get)
    rows.append((c, top, counts[top] / 1000, out["severity"], out["add_noise"]))

print(f"{'client':>6}  {'dominant_type':<13} {'share':>5}  {'severity':>8}  add_noise")
for c, top, share, sev, noise in rows:
    print(f"{c:>6}  {top:<13} {share:>5.2f}  {sev:>8.4f}  {noise}")
print(f"\n{sum(r[4] for r in rows)} of {N_CLIENTS} clients above tau={TAU} add noise")
