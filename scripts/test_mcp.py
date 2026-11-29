"""End-to-end MCP check: spawn the CiteRoute MCP server over stdio (as Claude Code / Cursor would), list tools,
call search_papers and verified_answer. Requires the FastAPI service on :8090."""
import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


async def main():
    params = StdioServerParameters(command=sys.executable, args=["-m", "citeroute.mcp.server"], cwd=str(ROOT),
                                   env={"PYTHONUTF8": "1", "SYSTEMROOT": "C:\Windows"})
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools])
            res = await s.call_tool("search_papers", {"query": "citation verification for retrieval-augmented generation", "k": 5,
                                                      "year_min": 2024})
            print("search_papers ->\n" + res.content[0].text)
            res = await s.call_tool("verified_answer", {"question": "What methods have been proposed since 2024 to verify citations in LLM-generated answers?",
                                                        "config": "rerank__haiku__on"})
            txt = res.content[0].text
            print("verified_answer ->\n" + txt[:1500])
            out = ROOT / "results/mcp_demo.txt"
            out.write_text("tools: " + json.dumps([t.name for t in tools.tools]) + "\n\n" + txt, encoding="utf-8")


asyncio.run(main())
