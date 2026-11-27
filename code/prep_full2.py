"""Build the main modelling table (variant D) from the FULL raw DNN-EdgeIIoT-dataset.csv.
Usage: python prep_full.py raw.csv out.parquet
Rules (each is a documented choice):
  1. drop frame.time, ip.src_host, ip.dst_host (timestamp + identifier shortcuts); keep all other 58 feature columns
  2. missing is coded '0' or '0.0' in the raw file: treated as the same value
  3. tcp.srcport and dns.qry.name.len: forced to numbers; text that is not a number (shifted rows) set to 0, and counted
  4. all other text columns: label-encoded with ONE dictionary over the whole file; codes follow SORTED string order, not file order (the raw file is sorted by class, so file-order codes would leak the label)
  5. rows with infinite values removed, then exact duplicate rows removed (as in Ferrag et al. 2022)
"""
import sys, time
import numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
CHUNK = 250_000
DROP = ["frame.time", "ip.src_host", "ip.dst_host"]
TEXT = ["arp.dst.proto_ipv4", "arp.src.proto_ipv4", "http.file_data", "http.request.uri.query", "http.request.method",
        "http.referer", "http.request.full_uri", "http.request.version", "tcp.options", "tcp.payload",
        "mqtt.conack.flags", "mqtt.msg", "mqtt.protoname", "mqtt.topic"]
FORCE_NUM = ["tcp.srcport", "dns.qry.name.len"]
LABELS = ["Attack_label", "Attack_type"]

vocab = {c: {} for c in TEXT}
bad = {c: 0 for c in FORCE_NUM}; coerced = {}
parts = []; n_in = 0; n_inf = 0; t0 = time.time()
for ch in pd.read_csv(src, chunksize=CHUNK, low_memory=False, dtype={c: str for c in TEXT + DROP}):
    n_in += len(ch); ch = ch.drop(columns=DROP)
    for c in TEXT:
        s = ch[c].fillna("0").astype(str).replace({"0.0": "0"})
        v = vocab[c]
        for u in s.unique():
            if u not in v: v[u] = len(v)
        ch[c] = s.map(v).astype("float32")
    for c in FORCE_NUM:
        n = pd.to_numeric(ch[c], errors="coerce"); bad[c] += int(n.isna().sum()); ch[c] = n.fillna(0)
    num = [c for c in ch.columns if c not in TEXT + FORCE_NUM + LABELS]
    for c in num:
        n = pd.to_numeric(ch[c], errors="coerce"); k = int(n.isna().sum())
        if k: coerced[c] = coerced.get(c, 0) + k
        ch[c] = n.fillna(0)
    feats = [c for c in ch.columns if c not in LABELS]
    ch[feats] = ch[feats].astype("float32")
    fin = np.isfinite(ch[feats].to_numpy()).all(axis=1); n_inf += int((~fin).sum()); ch = ch[fin]
    ch["Attack_label"] = ch["Attack_label"].astype("int8"); ch["Attack_type"] = ch["Attack_type"].astype(str)
    parts.append(ch); print(f"  read {n_in:,} rows ({time.time()-t0:.0f}s)", flush=True)
df = pd.concat(parts, ignore_index=True); del parts
# Re-code each text column by SORTED string order. Codes assigned in order of first appearance would follow the file order,
# and the raw file is sorted by attack type, so for columns with many distinct values the code itself would reveal the class.
for c in TEXT:
    keys = sorted(vocab[c]); remap = np.empty(len(keys), dtype=np.int64)
    for rank, k in enumerate(keys): remap[vocab[c][k]] = rank
    df[c] = remap[df[c].to_numpy().astype(np.int64)].astype("float32")
n_before = len(df); df = df.drop_duplicates().reset_index(drop=True)
print(f"rows read: {n_in:,} | removed (infinite values): {n_inf:,} | removed (duplicates): {n_before-len(df):,} | kept: {len(df):,}")
print("rows with broken (non-numeric) values set to 0:", bad)
if coerced: print("other numeric columns with non-numeric cells set to 0:", coerced)
print("distinct codes per text column:", {c: len(v) for c, v in vocab.items()})
print("feature columns:", df.shape[1] - 2); print(df["Attack_type"].value_counts().to_string())
df.to_parquet(out, index=False); print("saved", out)
