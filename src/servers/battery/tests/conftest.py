import hashlib
import json
from pathlib import Path

import pytest

from servers.battery import data

# A small table in the pinned CSV's layout (not real measurements).
FIXTURE_CSV = """Battery_ID,RPT_Number,Test_Date,Capacity_Ah,SOH_Percent
w10,1,2023-01-10,4.512345,100.0
w10,2,2023-02-09,4.498761,99.69876
w10,3,2023-06-01,4.505,99.84444
w8,1,2023-01-10,4.41,100.0
w8,2,2023-02-09,4.39,99.5465
g1,2,2023-02-08,4.80123,99.91234
g1,1,2023-01-09,4.805,100.0
"""


async def call_tool(mcp_instance, tool_name: str, args: dict) -> dict:
    """Helper: call an MCP tool and return parsed JSON response."""
    contents, _ = await mcp_instance.call_tool(tool_name, args)
    return json.loads(contents[0].text)


@pytest.fixture(autouse=True)
def _fresh_table():
    data.load_table.cache_clear()
    yield
    data.load_table.cache_clear()


@pytest.fixture
def fixture_table(tmp_path: Path, monkeypatch) -> Path:
    """Serve FIXTURE_CSV as the pinned table."""
    raw = FIXTURE_CSV.encode("utf-8")
    path = tmp_path / data.CSV_NAME
    path.write_bytes(raw)
    monkeypatch.setattr(data, "CSV_SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setenv("BATTERY_DATA_PATH", str(path))
    return path
