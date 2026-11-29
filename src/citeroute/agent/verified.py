"""Verifier-in-the-loop answering.

strategy='delete'   : drop sentences whose citations do not support them (no extra LLM generation)
strategy='research' : for unsupported/partial sentences, search again with the claim text, add the new
                      abstracts, regenerate once with feedback, re-verify, then drop what is still unsupported.
Sentences without citations that are pure disclaimers ("the abstracts do not ...") are kept.
"""
from __future__ import annotations

import re
import time

from .agent import ANSWER_SYS, AgentResult, ResearchAgent, _fmt_passages, _norm_title
from ..verify.citations import CitationChecker

DISCLAIMER = re.compile(r"\b(do(es)? not|don't|no (information|evidence)|not (mention|cover|address|discuss)|insufficient|unclear)\b", re.I)

NO_VERIFIED = ("I could not verify any statement against the retrieved abstracts, so I cannot give a cited answer "
               "to this question from the current search results.")

REVISE_SYS = ANSWER_SYS + (
    " A checker found that some sentences of your previous answer were not supported by the abstracts they cite. "
    "Write a corrected answer: keep supported content, fix or remove unsupported claims, and use the new abstracts "
    "if they help. Cite only abstracts that support each sentence."
)


def _prune(check: dict) -> str:
    keep = []
    for it in check["sentences"]:
        if it["verdict"] == "supported" or (it["verdict"] == "uncited" and DISCLAIMER.search(it["sentence"])):
            keep.append(it["sentence"])
    return " ".join(keep)


def run_verified(agent: ResearchAgent, checker: CitationChecker, question: str, strategy: str = "research",
                 base: AgentResult | None = None) -> tuple[AgentResult, dict]:
    t0 = time.time()
    res = base if base is not None else agent.run(question)
    info = {"strategy": strategy, "verifier_cost": 0.0, "verifier_cost_est": 0.0, "verifier_calls": 0,
            "verifier_llm_calls": 0, "regenerated": False}
    if res.error or not res.answer:
        info["after"] = {"citation_recall": 0.0, "citation_precision": 0.0, "n_sentences": 0}
        info["verdicts_before"] = []
        return res, info
    c1 = checker.check(res.answer, res.passages)
    info.update({"before": {k: c1[k] for k in ("citation_recall", "citation_precision", "n_sentences")},
                 "verdicts_before": [s["verdict"] for s in c1["sentences"]]})
    for k in ("verifier_cost", "verifier_cost_est", "verifier_calls", "verifier_llm_calls"):
        info[k] += c1[k]
    bad = [s for s in c1["sentences"] if s["verdict"] in ("unsupported", "partially")
           or (s["verdict"] == "uncited" and not DISCLAIMER.search(s["sentence"]))]
    final_check = c1
    if bad and strategy == "research":
        pool = {p["id"]: p for p in res.passages}
        seen = {_norm_title(p["title"]) for p in res.passages}
        new = []
        for s in bad[:3]:
            hits, t = agent.s.search(s["claim"][:300], agent.method, k=3, sources=agent.sources)
            res.search_ms += t["total_ms"]
            res.n_searches += 1
            for h in hits:
                if h.id not in pool and _norm_title(h.title) not in seen:
                    seen.add(_norm_title(h.title))
                    pool[h.id] = {"id": h.id, "title": h.title, "year": h.year, "abstract": h.abstract}
                    new.append(h.id)
        passages = list(res.passages) + [pool[i] for i in new][:4]
        for i, p in enumerate(passages):
            p["n"] = i + 1
        res.passages = passages
        feedback = "\n".join(f"- \"{s['claim']}\" ({s['verdict']})" for s in bad)
        user = (f"Question: {question}\n\nAbstracts:\n\n{_fmt_passages(passages)}\n\nPrevious answer:\n{res.answer}\n\n"
                f"Sentences the checker flagged:\n{feedback}\n\nCorrected answer:")
        # passage numbers of the previous answer stay valid: old passages keep their numbers
        revised = agent._llm(res, "revise", REVISE_SYS, user, agent.max_answer_tokens).strip()
        info["regenerated"] = True
        if revised:
            res.answer = revised
            c2 = checker.check(res.answer, res.passages)
            for k in ("verifier_cost", "verifier_cost_est", "verifier_calls", "verifier_llm_calls"):
                info[k] += c2[k]
            final_check = c2
        else:  # empty revision: fall back to pruning the first draft
            info["revise_empty"] = True
    if bad:
        pruned = _prune(final_check)
        if pruned:
            res.answer = pruned
            final_check = checker.check(res.answer, res.passages)
        else:  # nothing verifiable is left: say so instead of returning an empty answer
            res.answer = NO_VERIFIED
            info["nothing_verified"] = True
    nums = {int(n) for n in re.findall(r"\[(\d+)\]", res.answer)}
    res.cited_ids = [p["id"] for p in res.passages if p["n"] in nums]
    info["after"] = ({k: final_check[k] for k in ("citation_recall", "citation_precision", "n_sentences")}
                     if res.answer and not info.get("nothing_verified") else
                     {"citation_recall": 0.0, "citation_precision": 0.0, "n_sentences": 0})
    info["verify_s"] = round(time.time() - t0, 2)
    return res, info
