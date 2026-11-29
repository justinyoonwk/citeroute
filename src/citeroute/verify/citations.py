"""Sentence-level citation checking of agent answers + ALCE-style citation recall/precision.

ALCE (Gao et al. 2023) definitions, with our verifier as the entailment function phi:
  recall(s)    = 1 iff s has >= 1 citation and phi(concat(C_s), s)
  citation c irrelevant iff not phi(c, s) and phi(concat(C_s minus c), s)
  precision(c) = 1 iff recall(s) = 1 and c is not irrelevant
Our phi(premise, s) = (verifier label == 'supported'); 'partially' counts as not entailed (strict).
Concat approximation: the NLI model truncates at 512 tokens, so phi(concat) is computed as
  any(phi(c_i)) OR phi(concat of the cited abstracts, each cut to 120 words).
"""
from __future__ import annotations

import re

CITE = re.compile(r"\[(\d+)\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])(?:\s*(?:\[\d+\])+)?\s+(?=[A-Z(])")


def split_sentences(answer: str):
    """Split into sentences, keeping trailing citation markers attached to their sentence."""
    text = re.sub(r"\s+", " ", answer.strip())
    if not text:
        return []
    out, start = [], 0
    for m in re.finditer(r"[.!?](\s*(?:\[\d+\])+)?\s+(?=[A-Z(])", text):
        out.append(text[start:m.end()].strip())
        start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def strip_cites(s: str) -> str:
    return re.sub(r"\s*(\[\d+\])+", "", s).strip()


def _cut(t, n=120):
    w = t.split()
    return " ".join(w[:n])


class CitationChecker:
    def __init__(self, verifier):
        self.v = verifier  # any object with verify_many(pairs) -> [{"label", ...}]

    def check(self, answer: str, passages: list) -> dict:
        by_n = {p["n"]: f"{p['title']}. {p['abstract']}" for p in passages}
        sents = split_sentences(answer)
        # collect all verifier queries first, then batch them
        reqs, plan = {}, []
        for s in sents:
            nums = [int(x) for x in CITE.findall(s) if int(x) in by_n]
            nums = list(dict.fromkeys(nums))
            claim = strip_cites(s)
            item = {"sentence": s, "claim": claim, "cites": nums}
            if nums:
                for n in nums:
                    reqs[(by_n[n], claim)] = None
                if len(nums) > 1:
                    reqs[(" ".join(_cut(by_n[n]) for n in nums), claim)] = None
                    for n in nums:
                        rest = [m for m in nums if m != n]
                        reqs[(" ".join(_cut(by_n[m]) for m in rest), claim)] = None
            plan.append(item)
        keys = list(reqs)
        results = self.v.verify_many(keys) if keys else []
        for k, r in zip(keys, results):
            reqs[k] = r
        cost = sum(r.get("cost", 0.0) for r in results if not r.get("cached"))
        cost_est = sum(r.get("cost_est", 0.0) for r in results)
        n_llm = sum("llm" in r.get("backend", "") for r in results)

        def phi(premise_nums, claim):
            if not premise_nums:
                return False
            if len(premise_nums) == 1:
                return reqs[(by_n[premise_nums[0]], claim)]["label"] == "supported"
            if any(reqs[(by_n[n], claim)]["label"] == "supported" for n in premise_nums):
                return True
            return reqs[(" ".join(_cut(by_n[n]) for n in premise_nums), claim)]["label"] == "supported"

        rec, prec = [], []
        for it in plan:
            nums, claim = it["cites"], it["claim"]
            it["labels"] = {n: reqs[(by_n[n], claim)]["label"] for n in nums}
            r = phi(nums, claim)
            it["recall"] = int(r)
            rec.append(int(r))
            for n in nums:
                irrelevant = (not phi([n], claim)) and len(nums) > 1 and phi([m for m in nums if m != n], claim)
                prec.append(int(r and not irrelevant))
            # sentence verdict for the agent loop
            labs = list(it["labels"].values())
            it["verdict"] = ("supported" if r else "partially" if "partially" in labs else
                             "uncited" if not nums else "unsupported")
        return {"sentences": plan, "citation_recall": sum(rec) / len(rec) if rec else 0.0,
                "citation_precision": sum(prec) / len(prec) if prec else 0.0,
                "n_sentences": len(plan), "n_citations": len(prec), "verifier_calls": len(keys),
                "verifier_llm_calls": n_llm, "verifier_cost": cost, "verifier_cost_est": cost_est}
