import json, os, sys, glob, math, collections
import numpy as np

d = sys.argv[1]
files = sorted(glob.glob(os.path.join(d, "*.json")))
print("json files:", len(files))

rows = []
shape_types = collections.Counter()
labels = collections.Counter()
radii = collections.defaultdict(list)
mismatch = []
for f in files:
    j = json.load(open(f))
    base = os.path.basename(f)[:-5]
    val_s, ts_s = base.split("_")
    val, ts = int(val_s), int(ts_s)
    coins = []
    others = []
    for s in j["shapes"]:
        shape_types[s["shape_type"]] += 1
        labels[s["label"]] += 1
        if not s["label"].isdigit():
            others.append(s["label"]); continue
        p = np.array(s["points"], float)
        if s["shape_type"] == "circle":
            c = p[0]; r = float(np.linalg.norm(p[1] - p[0]))
            radii[s["label"]].append(r)
            coins.append((s["label"], "circle", c[0], c[1], r))
        else:
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            coins.append((s["label"], s["shape_type"], (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2))
    tot = sum(int(c[0]) for c in coins)
    if tot != val:
        mismatch.append((base, val, tot, [c[0] for c in coins]))
    # contact: any pair with center distance < r1 + r2 + 2
    touch = False
    for a in range(len(coins)):
        for b in range(a + 1, len(coins)):
            dd = math.hypot(coins[a][2] - coins[b][2], coins[a][3] - coins[b][3])
            if dd < coins[a][4] + coins[b][4] + 2:
                touch = True
    rows.append(dict(name=base, value=val, ts=ts, n=len(coins), touch=touch, others=others,
                     npoly=sum(c[1] != "circle" for c in coins), w=j["imageWidth"], h=j["imageHeight"]))

print("shape types:", shape_types)
print("labels:", labels)
for k in sorted(radii, key=int):
    r = np.array(radii[k]); print(f"radius {k:>3}: n={len(r)} mean={r.mean():.1f} std={r.std():.1f} min={r.min():.1f} p5={np.percentile(r,5):.1f} p95={np.percentile(r,95):.1f} max={r.max():.1f}")
print("label-sum mismatches:", len(mismatch))
for m in mismatch[:15]:
    print("  ", m)
n = np.array([r["n"] for r in rows])
print("coins per image:", collections.Counter(n.tolist()))
print("images single:", (n == 1).sum(), "multi:", (n > 1).sum())
print("touching images:", sum(r["touch"] for r in rows), " (multi:", sum(r["touch"] for r in rows if r["n"] > 1), ")")
print("images with polygon (partial coin):", sum(r["npoly"] > 0 for r in rows))
print("images with non-coin labels:", sum(len(r["others"]) > 0 for r in rows), collections.Counter(o for r in rows for o in r["others"]))
print("sizes:", collections.Counter((r["w"], r["h"]) for r in rows))
vals = collections.Counter(r["value"] for r in rows)
print("value range:", min(vals), max(vals), "distinct:", len(vals))

# sessions by time gap
ts = np.array(sorted(r["ts"] for r in rows))
gaps = np.diff(ts)
print("time span (days):", (ts[-1] - ts[0]) / 86400)
for thr in [60, 300, 900, 1800, 3600, 4 * 3600]:
    print(f"gap>{thr}s -> sessions:", (gaps > thr).sum() + 1)
print("gap percentiles (s):", np.percentile(gaps, [50, 75, 90, 95, 99]).round(1))
import datetime
# print sessions with gap > 1800
order = sorted(rows, key=lambda r: r["ts"])
sess = 0; cur = []
out = []
prev = None
for r in order:
    if prev is not None and r["ts"] - prev > 1800:
        out.append(cur); cur = []
    cur.append(r); prev = r["ts"]
out.append(cur)
for i, s in enumerate(out):
    t0 = datetime.datetime.utcfromtimestamp(s[0]["ts"]); t1 = datetime.datetime.utcfromtimestamp(s[-1]["ts"])
    ns = sum(x["n"] == 1 for x in s); nm = len(s) - ns
    print(f"S{i:02d} {t0:%Y-%m-%d %H:%M}->{t1:%H:%M} imgs={len(s):4d} single={ns:4d} multi={nm:4d} touch={sum(x['touch'] for x in s):3d}")
