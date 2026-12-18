"""Check that the battery tool scenarios (data_provision "tool") can be answered
from this server's tools alone, against the pinned table.

Each test re-derives a scenario's expected answer from tool output only and
compares it with ``expected_answer`` in battery_utterance.json.

These tests need the pinned table and never download it: they run when
BATTERY_DATA_PATH points at a copy, or one is already cached, and are skipped
otherwise. To run them:

    BATTERY_DATA_PATH=/path/to/final_battery_health_dataset.csv \
        uv run pytest src/servers/battery/tests/test_scenarios_pinned_data.py
"""

from __future__ import annotations

import itertools
import json
import statistics
from datetime import date
from pathlib import Path

import pytest

from servers.battery import data
from servers.battery.main import mcp

from .conftest import call_tool

REPO_ROOT = Path(__file__).resolve().parents[4]
SCENARIOS = REPO_ROOT / "src" / "scenarios" / "local" / "battery_utterance.json"


def _pinned_table_or_skip() -> None:
    def offline():
        raise OSError("this test does not download the table")

    original = data._download
    data._download = offline
    try:
        data.load_table.cache_clear()
        data.load_table()
    except data.BatteryDataUnavailable:
        pytest.skip(
            "pinned battery table not available locally (set BATTERY_DATA_PATH)"
        )
    finally:
        data._download = original


@pytest.fixture(scope="module")
def scenarios() -> dict[int, dict]:
    return {s["id"]: s for s in json.loads(SCENARIOS.read_text(encoding="utf-8"))}


@pytest.fixture
def pinned(monkeypatch):
    _pinned_table_or_skip()


async def _cells() -> list[dict]:
    return (await call_tool(mcp, "list_battery_cells", {}))["cells"]


async def _history(cell: str) -> list[dict]:
    out = await call_tool(mcp, "get_soh_history", {"cell_id": cell})
    return out["records"]


def _expected(scenarios, sid):
    return json.loads(scenarios[sid]["expected_answer"])


def test_tool_scenarios_are_the_ones_covered(scenarios):
    tool_ids = sorted(i for i, s in scenarios.items() if s["data_provision"] == "tool")
    assert tool_ids == [3013, 3014, 3015, 3016, 3017, 3018, 3019]


@pytest.mark.anyio
async def test_3013_inventory(pinned, scenarios):
    counts = {c["cell_id"]: c["rpt_count"] for c in await _cells()}
    assert counts == _expected(scenarios, 3013)


@pytest.mark.anyio
async def test_3014_latest_soh_of_v4(pinned, scenarios):
    last = (await _history("v4"))[-1]
    assert {
        "rpt": last["rpt"],
        "date": last["test_date"],
        "soh_percent": round(last["soh_percent"], 2),
    } == _expected(scenarios, 3014)


@pytest.mark.anyio
async def test_3015_lowest_latest_soh(pinned, scenarios):
    low = min(await _cells(), key=lambda c: c["latest_soh_percent"])
    assert {
        "cell": low["cell_id"],
        "soh_percent": round(low["latest_soh_percent"], 2),
    } == _expected(scenarios, 3015)


@pytest.mark.anyio
async def test_3016_rises_over_0_3_pp(pinned, scenarios):
    rises = []
    for c in await _cells():
        hist = await _history(c["cell_id"])
        for prev, cur in itertools.pairwise(hist):
            delta = round(cur["soh_percent"] - prev["soh_percent"], 3)
            if delta > 0.3:
                rises.append(
                    {"cell": c["cell_id"], "rpt": cur["rpt"], "rise_pp": delta}
                )
    assert rises == _expected(scenarios, 3016)


@pytest.mark.anyio
async def test_3017_gaps_over_90_days(pinned, scenarios):
    gaps = []
    for c in await _cells():
        hist = await _history(c["cell_id"])
        for a, b in itertools.pairwise(hist):
            days = (
                date.fromisoformat(b["test_date"]) - date.fromisoformat(a["test_date"])
            ).days
            if days > 90:
                gaps.append(
                    {
                        "cell": c["cell_id"],
                        "from_rpt": a["rpt"],
                        "to_rpt": b["rpt"],
                        "days": days,
                    }
                )
    assert gaps == _expected(scenarios, 3017)


@pytest.mark.anyio
async def test_3018_one_year_projection(pinned, scenarios):
    cells = await _cells()
    newest = max(date.fromisoformat(c["latest_test_date"]) for c in cells)
    proj, flag = {}, {}
    for c in cells:
        hist = await _history(c["cell_id"])
        last = date.fromisoformat(hist[-1]["test_date"])
        if (newest - last).days > 90:
            flag[c["cell_id"]] = "insufficient data"
            continue
        window = [
            r for r in hist if (last - date.fromisoformat(r["test_date"])).days <= 365
        ]
        t0 = date.fromisoformat(window[0]["test_date"])
        fit = statistics.linear_regression(
            [(date.fromisoformat(r["test_date"]) - t0).days for r in window],
            [r["soh_percent"] for r in window],
        )
        proj[c["cell_id"]] = round(
            fit.intercept + fit.slope * ((last - t0).days + 365), 2
        )
        flag[c["cell_id"]] = proj[c["cell_id"]] < 95.0
    assert {"projected_soh": proj, "below_95": flag} == _expected(scenarios, 3018)


@pytest.mark.anyio
async def test_3019_w9_is_stale(pinned, scenarios):
    cells = {c["cell_id"]: c for c in await _cells()}
    w9 = cells["w9"]
    others = [
        date.fromisoformat(c["latest_test_date"]) for k, c in cells.items() if k != "w9"
    ]
    lag = (min(others) - date.fromisoformat(w9["latest_test_date"])).days
    # 3019's gold text: w9's last test is about six months older than the others'.
    assert 150 <= lag <= 210
    assert (
        f"RPT {w9['latest_rpt']} on {w9['latest_test_date']}"
        in scenarios[3019]["characteristic_form"]
    )
    assert f"{w9['latest_soh_percent']:.3f} %" in scenarios[3019]["characteristic_form"]
