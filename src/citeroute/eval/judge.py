"""Pointwise LLM judge for research answers.

The judge sees the question, the numbered abstracts the agent was given, and the answer, and scores
1-5 on four criteria plus an overall score. The judge never sees which system produced the answer.
Judge models are from a different family than every generator (see DECISIONS.md).
"""
from __future__ import annotations

import re

from .. import llm
from ..agent.agent import _fmt_passages

PRIMARY = "gpt-5-mini"
SECOND = "deepseek-v4.1-flash-1017"

JUDGE_SYS = """You are a strict evaluator of answers to research questions about computer science literature.
The answer was written from the numbered paper abstracts shown to you, and it cites them like [3].
Score each criterion from 1 (very poor) to 5 (excellent):

- relevance: does the answer address the question that was asked?
- groundedness: is every factual claim supported by the abstracts it cites (no outside facts, no distortion of numbers or findings, no over-generalization)? An answer that honestly says the abstracts are insufficient is grounded.
- citation_quality: does each factual sentence carry a citation, and does each citation point to an abstract that actually supports that sentence?
- completeness: given what the abstracts contain, does the answer cover the main points needed (for a comparison both sides, for a multi-part question every part)?
- overall: your overall judgment of answer quality for a researcher who needs a trustworthy answer (not an average; weight groundedness heavily).

Reply with JSON only:
{"relevance": n, "groundedness": n, "citation_quality": n, "completeness": n, "overall": n, "rationale": "one or two sentences"}"""

CRITERIA = ("relevance", "groundedness", "citation_quality", "completeness", "overall")


def judge(question: str, answer: str, passages: list, model: str = PRIMARY, tag: str = "p2.judge") -> dict:
    user = (f"Question: {question}\n\nAbstracts given to the answerer:\n\n{_fmt_passages(passages)}\n\n"
            f"Answer to evaluate:\n{answer if answer.strip() else '(empty answer)'}")
    kw = {"temperature": None, "reasoning": "low"} if model.startswith("gpt-5") else {"temperature": 0.0}
    cost = tin = tout = 0
    for max_tokens in (2500, 6000):  # reasoning judges sometimes exhaust 2500 tokens before the JSON
        r = llm.call(model, user, JUDGE_SYS, max_tokens=max_tokens, tag=tag, **kw)
        cost, tin, tout = cost + r.cost_usd, tin + r.input_tokens, tout + r.output_tokens
        out = _parse(r.text)
        if out is not None:
            break
    if out is None:
        out = {c: None for c in CRITERIA}
        out["rationale"] = "PARSE_ERROR: " + r.text[:200]
    out.update({"judge_model": model, "judge_cost": cost, "judge_in": tin, "judge_out": tout,
                "judge_cost_est": llm.price(model, tin, tout)})
    return out


def _parse(text):
    try:
        d = llm.parse_json(text)
        out = {c: float(d[c]) for c in CRITERIA}
        out["rationale"] = str(d.get("rationale", ""))[:500]
        return out
    except (ValueError, KeyError, TypeError):
        pass
    # truncated JSON: recover the numeric fields if all are present
    found = {c: re.search(rf'"{c}"\s*:\s*([1-5](?:\.\d)?)', text) for c in CRITERIA}
    if all(found.values()):
        out = {c: float(m.group(1)) for c, m in found.items()}
        out["rationale"] = "(recovered from truncated JSON)"
        return out
    return None
