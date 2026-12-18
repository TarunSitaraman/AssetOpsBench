"""Spawn the battery server over MCP stdio and check what an agent sees.

No network: BATTERY_DATA_PATH points at a missing file, so the server must still
start, list its tools, and answer with the standard unavailable-data error.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import (
    StdioServerParameters,
    get_default_environment,
    stdio_client,
)

from servers.db_errors import DATA_UNAVAILABLE

_SRC = Path(__file__).resolve().parents[3]


@pytest.mark.anyio
async def test_stdio_tools_and_unavailable_data(tmp_path):
    env = get_default_environment()
    env["PYTHONPATH"] = str(_SRC)
    env["BATTERY_DATA_PATH"] = str(tmp_path / "missing.csv")
    env["OTEL_SDK_DISABLED"] = "true"
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "servers.battery.main"], env=env
    )
    with anyio.fail_after(30):
        async with (
            stdio_client(params) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
            assert tools == {"list_battery_cells", "get_soh_history"}
            result = await session.call_tool("get_soh_history", {"cell_id": "v4"})
            assert json.loads(result.content[0].text) == {"error": DATA_UNAVAILABLE}
