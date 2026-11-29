"""Cumulative API cost from logs/cost.jsonl, split by phase tag and model.

Usage: python scripts/cost_report.py [--markdown]
"""
import collections
import json
import sys
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "logs" / "cost.jsonl"
BUDGET = 30.0


def main():
    by_phase = collections.defaultdict(lambda: [0.0, 0, 0, 0, 0])  # cost, calls, cached, in, out
    by_model = collections.defaultdict(lambda: [0.0, 0, 0, 0, 0])
    if LOG.exists():
        for line in open(LOG, encoding="utf-8"):
            r = json.loads(line)
            ph = r.get("tag", "misc").split(".")[0]
            for d, key in ((by_phase, ph), (by_model, r["model"])):
                a = d[key]
                if r.get("cached"):
                    a[2] += 1
                else:
                    a[0] += r["cost_usd"]; a[1] += 1; a[3] += r["input_tokens"]; a[4] += r["output_tokens"]
    total = sum(v[0] for v in by_phase.values())
    md = "--markdown" in sys.argv
    for title, d in (("phase", by_phase), ("model", by_model)):
        if md:
            print(f"\n| {title} | cost USD | API calls | cache hits | input tok | output tok |\n|---|---:|---:|---:|---:|---:|")
            for k, v in sorted(d.items()):
                print(f"| {k} | {v[0]:.4f} | {v[1]} | {v[2]} | {v[3]} | {v[4]} |")
        else:
            print(f"\n== by {title}")
            for k, v in sorted(d.items()):
                print(f"{k:32s} ${v[0]:8.4f}  calls={v[1]:6d} cache_hits={v[2]:6d} in={v[3]:9d} out={v[4]:8d}")
    print(f"\nTOTAL ${total:.4f} / ${BUDGET:.0f} ({100 * total / BUDGET:.1f}%)")


if __name__ == "__main__":
    main()
