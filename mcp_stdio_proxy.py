#!/usr/bin/env python3
"""
Local stdio MCP proxy for Claude Desktop.

Claude Desktop launches this locally. It speaks stdio MCP to Claude
and forwards tool calls to the remote NeoCog server via HTTP.

Install locally:  pip install mcp httpx

Usage in claude_desktop_config.json:
{
  "mcpServers": {
    "neocog-eeg": {
      "command": "python3",
      "args": ["/path/to/mcp_stdio_proxy.py"]
    }
  }
}
"""

import asyncio
import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

SERVER_URL = "http://serrep9.clps.brown.edu:8080"

server = Server("neocog-eeg")


@server.list_tools()
async def list_tools():
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(f"{SERVER_URL}/api/tools")
        resp.raise_for_status()
        tools_data = resp.json()
    return [
        Tool(name=t["name"], description=t["description"], inputSchema=t["inputSchema"])
        for t in tools_data
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{SERVER_URL}/api/call_tool",
            json={"name": name, "arguments": arguments},
        )
        resp.raise_for_status()
        data = resp.json()
    return [TextContent(type="text", text=data.get("text", str(data)))]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
