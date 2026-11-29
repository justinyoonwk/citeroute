"""Research agent: decompose -> search -> (check sufficiency -> search again) -> answer with citations.

Every LLM call goes through citeroute.llm.call, so tokens and cost are logged; the agent also returns a
per-run trace with call counts, tokens, cost, and latency so Phase 4 can attribute cost to configs.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from .. import llm
from ..search.client import Hit, Searcher

DECOMPOSE_SYS = (
    "You plan literature searches over a database of computer science paper abstracts. "
    "Given a research question, write 1 to 3 short keyword-style search queries that together cover it. "
    "Use 1 query for a simple lookup, more for comparisons or multi-part questions. "
    'Reply with JSON only: {"queries": ["...", "..."]}'
)
CHECK_SYS = (
    "You check whether retrieved papers are enough to answer a research question. "
    "You see the question and the titles of the papers found so far. "
    "If important aspects are missing, propose up to 2 new search queries for them. "
    'Reply with JSON only: {"sufficient": true|false, "queries": ["..."]}'
)
ANSWER_SYS = (
    "You answer research questions using ONLY the numbered paper abstracts provided. "
    "Rules: (1) Every sentence that states a fact must end with one or more citations like [2] or [1][4] "
    "pointing to the abstracts that support it. (2) Do not use outside knowledge; if the abstracts do not "
    "contain the answer, say so plainly. (3) Do not cite an abstract for something it does not say. "
    "(4) Be concise: at most 8 sentences, about 200 words. Plain text, no headings, no bullet lists."
)


@dataclass
class AgentResult:
    question: str
    answer: str
    passages: list  # [{n, id, title, year, abstract}]
    cited_ids: list
    sub_queries: list
    calls: list = field(default_factory=list)  # [{step, model, in, out, cost, latency, cached}]
    search_ms: float = 0.0
    gpu_search_ms: float = 0.0  # embed + rerank time (GPU), part of search_ms (inflated under contention)
    n_searches: int = 0
    total_s: float = 0.0
    error: str | None = None

    @property
    def cost_usd(self):
        return sum(c["cost"] for c in self.calls)

    def to_dict(self):
        d = asdict(self)
        d["cost_usd"] = self.cost_usd
        return d


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())[:80]


def _fmt_passages(passages, max_words=170):
    out = []
    for p in passages:
        words = p["abstract"].split()
        ab = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        yr = f" ({p['year']})" if p.get("year") else ""
        out.append(f"[{p['n']}] {p['title']}{yr}\n{ab}")
    return "\n\n".join(out)


class ResearchAgent:
    def __init__(self, searcher: Searcher, model: str, method: str = "hybrid_rrf", sources=("arxiv", "litsearch"),
                 k_per_query: int = 6, max_passages: int = 10, max_rounds: int = 2, tag: str = "p2.agent",
                 max_answer_tokens: int = 1200):
        self.s, self.model, self.method, self.sources = searcher, model, method, list(sources)
        self.k, self.max_passages, self.max_rounds, self.tag = k_per_query, max_passages, max_rounds, tag
        self.max_answer_tokens = max_answer_tokens

    # -- LLM helper that records each call
    def _llm(self, res: AgentResult, step: str, system: str, user: str, max_tokens: int):
        kw = {}
        if self.model.startswith("gpt-5"):
            kw = {"temperature": None, "reasoning": "minimal"}
        elif self.model == "gemini-2.5-flash" or self.model.startswith("claude-"):
            # non-thinking generators: gemini-2.5-flash thinks ~760 tokens by default; claude-*-5-5 does hidden
            # adaptive thinking (no reasoning_tokens reported) that truncated 15/108 haiku answers at 1,200 tokens
            kw = {"reasoning": "minimal"}
        r = llm.call(self.model, user, system, max_tokens=max_tokens, tag=f"{self.tag}.{step}", **kw)
        res.calls.append({"step": step, "model": self.model, "in": r.input_tokens, "out": r.output_tokens,
                          "cost": r.cost_usd, "latency": round(r.latency_s, 3), "cached": r.cached,
                          "gpu_s": round((r.raw_usage or {}).get("gpu_s", 0.0), 3)})
        return r.text

    def _search(self, res: AgentResult, queries, pool: dict, seen_titles: set):
        for q in queries:
            hits, t = self.s.search(q, self.method, k=self.k, sources=self.sources)
            res.search_ms += t["total_ms"]
            res.gpu_search_ms += t["embed_ms"] + t["rerank_ms"]
            res.n_searches += 1
            for rank, h in enumerate(hits):
                nt = _norm_title(h.title)
                if h.id in pool or nt in seen_titles:
                    continue
                seen_titles.add(nt)
                pool[h.id] = (rank, len(pool), h)

    def run(self, question: str) -> AgentResult:
        t0 = time.time()
        res = AgentResult(question, "", [], [], [])
        try:
            try:
                plan = llm.parse_json(self._llm(res, "decompose", DECOMPOSE_SYS, question, 300))
                queries = [q for q in plan.get("queries", []) if isinstance(q, str) and q.strip()][:3] or [question]
            except ValueError:
                queries = [question]
            res.sub_queries = list(queries)
            pool, seen = {}, set()
            self._search(res, queries, pool, seen)
            for _ in range(self.max_rounds - 1):
                titles = "\n".join(f"- {h.title}" for _, _, h in pool.values())
                try:
                    chk = llm.parse_json(self._llm(res, "check", CHECK_SYS,
                                                   f"Question: {question}\n\nPapers found:\n{titles}", 400))
                except ValueError:
                    break
                if chk.get("sufficient", True) or not chk.get("queries"):
                    break
                more = [q for q in chk["queries"] if isinstance(q, str)][:2]
                res.sub_queries += more
                self._search(res, more, pool, seen)
            # interleave by within-query rank so every sub-query contributes, then cap
            ordered = sorted(pool.values(), key=lambda x: (x[0], x[1]))[:self.max_passages]
            res.passages = [{"n": i + 1, "id": h.id, "title": h.title, "year": h.year, "abstract": h.abstract}
                            for i, (_, _, h) in enumerate(ordered)]
            user = f"Question: {question}\n\nAbstracts:\n\n{_fmt_passages(res.passages)}\n\nAnswer:"
            res.answer = self._llm(res, "answer", ANSWER_SYS, user, self.max_answer_tokens).strip()
            nums = {int(n) for n in re.findall(r"\[(\d+)\]", res.answer)}
            res.cited_ids = [p["id"] for p in res.passages if p["n"] in nums]
        except llm.BudgetExceeded:
            raise
        except Exception as e:  # keep the run, record the failure
            res.error = f"{type(e).__name__}: {e}"[:300]
        res.total_s = time.time() - t0
        return res
