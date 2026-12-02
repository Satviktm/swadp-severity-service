import json, math, random

def lambda_handler(event, context=None):
    body = event.get("body", event)
    if isinstance(body, str):
        body = json.loads(body)
    updates, sizes = body["updates"], body["sizes"]
    sigma, clip = float(body.get("sigma", 0.03)), float(body.get("clip", 5.0))
    rng = random.Random(body.get("seed"))
    m, d, tot = len(updates), len(updates[0]), float(sum(sizes))
    agg = [sum((s / tot) * u[j] for s, u in zip(sizes, updates)) for j in range(d)]
    nrm = math.sqrt(sum(a * a for a in agg))
    f = min(1.0, clip / (nrm + 1e-12))
    agg = [a * f + rng.gauss(0.0, sigma * clip / m) for a in agg]
    out = {"aggregate": agg, "n_clients": m, "n_samples": tot,
           "norm": math.sqrt(sum(a * a for a in agg))}
    return {"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": json.dumps(out)}