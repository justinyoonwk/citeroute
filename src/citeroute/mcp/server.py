"""MCP server exposing CiteRoute search and citation-verified answers as tools.

It is a thin client of the FastAPI service (src/citeroute/serve/app.py), which must be running:
  .venv/Scripts/uvicorn citeroute.serve.app:app --port 8090
Register with Claude Code:
  claude mcp add citeroute -- <repo>/.venv/Scripts/python -m citeroute.mcp.server
Cursor: add the same command under "mcpServers" in ~/.cursor/mcp.json.
"""
from __future__ import annotations

import os

import httpx
from mcp.server.mcpserver import MCPServer  # mcp 2.x (FastMCP was renamed)

API = os.environ.get("CITEROUTE_API", "http://127.0.0.1:8090")
mcp = MCPServer("citeroute")


@mcp.tool()
def search_papers(query: str, k: int = 10, method: str = "hybrid_rerank", year_min: int = 0) -> str:
    """Search ~1.04M arXiv cs.* abstracts (Vespa hybrid BM25 + dense, optional cross-encoder rerank).

    method: bm25 | dense | hybrid_linear | hybrid_rrf | hybrid_rerank. Returns id, year, title per hit.
    """
    r = httpx.get(f"{API}/search", params={"q": query, "k": max(k, 1) * (2 if year_min else 1), "method": method,
                                           "sources": "arxiv"}, timeout=60)
    r.raise_for_status()
    hits = [h for h in r.json()["hits"] if h["year"] >= year_min][:k]
    lines = [f"{i + 1}. [{h['id'].removeprefix('ax:')}] ({h['year']}) {h['title']}" for i, h in enumerate(hits)]
    return "\n".join(lines) or "no results"


@mcp.tool()
def verified_answer(question: str, config: str | None = None) -> str:
    """Answer a research question from retrieved abstracts, with every sentence checked against its citations.

    config: '<retrieval>__<llm>__<verify>' e.g. 'rerank__haiku__on'; omit to let the cost-aware router choose.
    Unsupported sentences are re-searched or removed before returning. Costs a few tenths of a cent per call.
    """
    r = httpx.post(f"{API}/answer", json={"question": question, "config": config}, timeout=300)
    r.raise_for_status()
    d = r.json()
    refs = "\n".join(f"[{c['n']}] arXiv:{c['id'].removeprefix('ax:')} ({c.get('year')}) {c['title']}"
                     for c in d["citations"])
    v = d.get("verifier") or {}
    after = v.get("after", {})
    ver = (f"\n\nverifier: citation recall {after.get('citation_recall', float('nan')):.2f}, "
           f"precision {after.get('citation_precision', float('nan')):.2f}") if after else ""
    return f"{d['answer']}\n\nReferences:\n{refs}{ver}\n(config {d['config']}, est. cost ${d['cost_usd']:.4f})"


if __name__ == "__main__":
    mcp.run()
