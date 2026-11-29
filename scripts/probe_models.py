"""Probe candidate models on the Letsur Responses endpoint: status, text, usage, latency."""
import os, sys, time, json, requests
from dotenv import load_dotenv
load_dotenv(".env")
URL = os.environ["LETSUR_GATEWAY_URL"]; TOK = os.environ["AI_GATEWAY_TOKEN"]
q = "Answer with one word: what is the capital of France?"
for m in sys.argv[1:]:
    t = time.time()
    try:
        r = requests.post(URL, headers={"Authorization": f"Bearer {TOK}"},
                          json={"model": m, "input": q, "max_output_tokens": 400}, timeout=120)
        dt = time.time() - t
        if r.status_code != 200:
            print(f"{m:30s} HTTP {r.status_code} {r.text[:200]}"); continue
        d = r.json()
        txt = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message" for c in o.get("content", []))
        u = d.get("usage") or {}
        rt = (u.get("output_tokens_details") or {}).get("reasoning_tokens")
        print(f"{m:30s} {dt:5.1f}s in={u.get('input_tokens')} out={u.get('output_tokens')} reason={rt} status={d.get('status')} text={txt.strip()[:40]!r}")
    except Exception as e:
        print(f"{m:30s} ERR {type(e).__name__} {str(e)[:150]}")
