import json, math, base64

def severity(counts, n_classes):
    total = sum(counts.values())
    if total <= 0 or n_classes < 2:
        return 0.0
    h = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return max(0.0, 1.0 - h / math.log(n_classes))

def decide(counts, n_classes=15, tau=0.7):
    s = severity(counts, n_classes)
    return {"severity": round(s, 4), "tau": tau, "add_noise": s > tau}

def lambda_handler(event, context=None):
    body = event.get("body", event)
    if isinstance(body, str):
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode()
        body = json.loads(body)
    out = decide(body["counts"], int(body.get("n_classes", 15)), float(body.get("tau", 0.7)))
    return {"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": json.dumps(out)}
