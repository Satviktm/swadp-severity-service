import json, math

def lambda_handler(event, context=None):
    body = event.get("body", event)
    if isinstance(body, str):
        body = json.loads(body)
    aggs, sizes = body["aggregates"], body["sizes"]
    m, d, tot = len(aggs), len(aggs[0]), float(sum(sizes))
    upd = [sum((s / tot) * a[j] for s, a in zip(sizes, aggs)) for j in range(d)]
    out = {"global_update": upd, "n_edges": m, "norm": math.sqrt(sum(u * u for u in upd))}
    return {"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": json.dumps(out)}