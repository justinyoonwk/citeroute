"""Citation verifier: does a cited abstract support a statement?

Labels: supported / partially / unsupported.
Backends
  NLIVerifier      local DeBERTa-v3 NLI cross-encoder; p(entail) thresholds -> label
  LLMVerifier      an LLM (API or local vLLM) with a short rubric prompt
  CascadeVerifier  NLI first; if p(entail) is confidently high or low, stop; otherwise ask the LLM
Each verify() call returns {"label", "p_entail", "backend", "cost", "latency_ms"}.
"""
from __future__ import annotations

import time

from .. import llm

LABELS = ("supported", "partially", "unsupported")


class NLIVerifier:
    def __init__(self, model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", t_sup=0.5, t_part=0.2,
                 device=None, batch_size=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForSequenceClassification.from_pretrained(model).to(self.dev).eval()
        if self.dev == "cuda":
            self.m.half()
        lab = {v.lower(): k for k, v in self.m.config.id2label.items()}
        self.i_ent = lab.get("entailment", 0)
        self.i_con = lab.get("contradiction", 2)
        self.t_sup, self.t_part, self.bs = t_sup, t_part, batch_size
        self.name = model

    def probs(self, pairs):
        """pairs: [(premise, hypothesis)] -> list of (p_entail, p_contra)."""
        import torch
        out = []
        for i in range(0, len(pairs), self.bs):
            chunk = pairs[i:i + self.bs]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                pr = self.m(**enc).logits.float().softmax(-1).cpu()
            out += [(float(r[self.i_ent]), float(r[self.i_con])) for r in pr]
        return out

    def label(self, p_ent):
        return "supported" if p_ent >= self.t_sup else "partially" if p_ent >= self.t_part else "unsupported"

    def verify_many(self, pairs):
        t0 = time.perf_counter()
        ps = self.probs(pairs)
        ms = (time.perf_counter() - t0) * 1000 / max(1, len(pairs))
        return [{"label": self.label(pe), "p_entail": pe, "p_contra": pc, "backend": "nli", "cost": 0.0,
                 "latency_ms": ms} for pe, pc in ps]


LLM_SYS = """You check whether a paper abstract supports a statement that cites it.
- supported: the abstract states or directly implies everything in the statement (numbers and scope included).
- partially: the abstract supports part of the statement, or supports a weaker/narrower version, but some detail (a number, a scope, a second claim) is not backed.
- unsupported: the abstract does not back the statement, is about something else, or contradicts it.
Reply with JSON only: {"label": "supported|partially|unsupported", "reason": "<= 15 words"}"""


class LLMVerifier:
    def __init__(self, model="gemini-2.5-flash-lite", tag="p3.verify"):
        self.model, self.tag = model, tag

    def verify_one(self, premise, hypothesis):
        user = f"Abstract:\n{premise}\n\nStatement:\n{hypothesis}"
        kw = {"temperature": None, "reasoning": "minimal"} if self.model.startswith("gpt-5") else {"temperature": 0.0}
        r = llm.call(self.model, user, LLM_SYS, max_tokens=120, tag=self.tag, **kw)
        try:
            lab = str(llm.parse_json(r.text).get("label", "")).strip().lower()
        except ValueError:
            lab = ""
        if lab not in LABELS:
            low = r.text.lower()
            lab = next((l for l in ("unsupported", "partially", "supported") if l in low), "unsupported")
        return {"label": lab, "p_entail": None, "backend": f"llm:{self.model}", "cost": r.cost_usd,
                "cost_est": llm.price(self.model, r.input_tokens, r.output_tokens),  # cache-proof cost
                "latency_ms": r.latency_s * 1000, "cached": r.cached}

    def verify_many(self, pairs, workers=8):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda p: self.verify_one(*p), pairs))


class CascadeVerifier:
    """NLI decides when p(entail) >= hi (supported) or <= lo (unsupported); the band in between goes to the LLM."""

    def __init__(self, nli: NLIVerifier, llm_v: LLMVerifier, lo=0.05, hi=0.9):
        self.nli, self.llm_v, self.lo, self.hi = nli, llm_v, lo, hi

    def verify_many(self, pairs):
        res = self.nli.verify_many(pairs)
        unsure = [i for i, r in enumerate(res) if self.lo < r["p_entail"] < self.hi]
        if unsure:
            lr = self.llm_v.verify_many([pairs[i] for i in unsure])
            for i, r in zip(unsure, lr):
                r["p_entail"] = res[i]["p_entail"]
                r["backend"] = "cascade->" + r["backend"]
                r["latency_ms"] += res[i]["latency_ms"]
                res[i] = r
        for r in res:
            if r["backend"] == "nli":
                r["label"] = "supported" if r["p_entail"] >= self.hi else "unsupported"
                r["backend"] = "cascade->nli"
        return res
