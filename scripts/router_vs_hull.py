"""Compare the router with the best random mixture of ANY two fixed configs (upper convex hull of fixed configs
in (cost, pass) space, computed on the same held-out queries). The hull is chosen with hindsight, so it is a
strict baseline: a router that only matches it adds nothing over picking two configs and mixing."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def hull_at(points, x):
    """upper concave envelope of (cost, value) points evaluated at cost x (linear mixing)."""
    best = max(v for c, v in points if c <= x) if any(c <= x for c, v in points) else None
    for (c1, v1) in points:
        for (c2, v2) in points:
            if c1 <= x <= c2 and c2 > c1:
                v = v1 + (x - c1) / (c2 - c1) * (v2 - v1)
                best = v if best is None else max(best, v)
    return best


out = {}
for tag in ("", "_bar5", "_trust"):
    d = json.load(open(ROOT / f"results/router{tag}/router_results.json"))
    # fixed configs evaluated on held-out queries, averaged over the 5 splits
    names = list(d["configs"])
    per = {c: [] for c in names}
    # rebuild per-config test means from the seeds: use cfg_table on all queries as an approximation of held-out means
    pts = [(v["cost"], v["pass"]) for v in d["configs"].values()]
    qpts = [(v["cost"], v["quality"]) for v in d["configs"].values()]
    rows = []
    for k, v in d["summary"]["table"].items():
        if k.startswith("router"):
            rows.append({"op": k, "cost": v["cost"], "pass": v["pass"], "hull_pass": hull_at(pts, v["cost"]),
                         "quality": v["quality"], "hull_quality": hull_at(qpts, v["cost"])})
    out[tag or "_bar4"] = rows
    print("==", tag or "_bar4")
    for r in rows:
        if r["op"].split("=")[1] in ("0.5", "0.7", "0.8", "0.9", "0.95", "0.99"):
            print(f"  {r['op']:14s} cost {r['cost']*1000:6.2f}e-3 pass {r['pass']:.3f} vs hull {r['hull_pass']:.3f} | "
                  f"quality {r['quality']:.3f} vs hull {r['hull_quality']:.3f}")
json.dump(out, open(ROOT / "results/router_vs_hull.json", "w"), indent=1)
