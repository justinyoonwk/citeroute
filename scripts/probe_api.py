"""Phase 0 probe of the Letsur gateway. Never prints secret values."""
import json
import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv()
URL = os.environ["LETSUR_GATEWAY_URL"]
TOK = os.environ["AI_GATEWAY_TOKEN"]
BASE = URL.rsplit("/responses", 1)[0]


def show(r):
    body = r.text
    for s in (TOK,):
        body = body.replace(s, "***")
    print(r.status_code, body[:1500])


mode = sys.argv[1]
if mode == "models":
    for hdr in ({"Authorization": f"Bearer {TOK}"}, {"cf-aig-authorization": f"Bearer {TOK}"}):
        r = requests.get(BASE + "/models", headers=hdr, timeout=60)
        print("header:", list(hdr)[0])
        show(r)
elif mode == "resp":
    model = sys.argv[2]
    which = sys.argv[3] if len(sys.argv) > 3 else "auth"
    hdr = {"Authorization": f"Bearer {TOK}"} if which == "auth" else {"cf-aig-authorization": f"Bearer {TOK}"}
    hdr["Content-Type"] = "application/json"
    r = requests.post(URL, headers=hdr, json={"model": model, "input": "Say 'pong' and nothing else.",
                                             "max_output_tokens": 16}, timeout=120)
    show(r)
