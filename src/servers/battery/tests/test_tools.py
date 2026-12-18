"""Tests for the battery MCP server tools, on a small fixture table."""

import ast
import hashlib
import importlib.util
from pathlib import Path

import pytest

from servers.battery import data
from servers.battery.main import mcp
from servers.db_errors import DATA_UNAVAILABLE

from .conftest import FIXTURE_CSV, call_tool

REPO_ROOT = Path(__file__).resolve().parents[4]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_battery_scenarios.py"


class TestListBatteryCells:
    @pytest.mark.anyio
    async def test_lists_cells_in_natural_order(self, fixture_table):
        out = await call_tool(mcp, "list_battery_cells", {})
        assert out["total"] == 3
        assert [c["cell_id"] for c in out["cells"]] == ["g1", "w8", "w10"]

    @pytest.mark.anyio
    async def test_summary_fields(self, fixture_table):
        out = await call_tool(mcp, "list_battery_cells", {})
        w10 = next(c for c in out["cells"] if c["cell_id"] == "w10")
        assert w10 == {
            "cell_id": "w10",
            "rpt_count": 3,
            "first_rpt": 1,
            "first_test_date": "2023-01-10",
            "latest_rpt": 3,
            "latest_test_date": "2023-06-01",
            "latest_soh_percent": 99.844,
        }

    @pytest.mark.anyio
    async def test_dataset_attribution(self, fixture_table):
        out = await call_tool(mcp, "list_battery_cells", {})
        assert out["dataset"]["license"] == "CC BY 4.0"
        assert "first RPT" in out["dataset"]["soh_reference"]


class TestGetSohHistory:
    @pytest.mark.anyio
    async def test_history_in_rpt_order_and_rounded(self, fixture_table):
        out = await call_tool(mcp, "get_soh_history", {"cell_id": "g1"})
        assert out["cell_id"] == "g1"
        assert out["total"] == 2
        assert out["records"] == [
            {
                "rpt": 1,
                "test_date": "2023-01-09",
                "capacity_ah": 4.805,
                "soh_percent": 100.0,
            },
            {
                "rpt": 2,
                "test_date": "2023-02-08",
                "capacity_ah": 4.8012,
                "soh_percent": 99.912,
            },
        ]

    @pytest.mark.anyio
    async def test_cell_id_is_case_insensitive(self, fixture_table):
        out = await call_tool(mcp, "get_soh_history", {"cell_id": " W10 "})
        assert out["cell_id"] == "w10"
        assert out["total"] == 3

    @pytest.mark.anyio
    async def test_date_window_is_inclusive(self, fixture_table):
        out = await call_tool(
            mcp,
            "get_soh_history",
            {"cell_id": "w10", "start": "2023-02-09", "end": "2023-06-01"},
        )
        assert [r["rpt"] for r in out["records"]] == [2, 3]

    @pytest.mark.anyio
    async def test_unknown_cell_lists_known_cells(self, fixture_table):
        out = await call_tool(mcp, "get_soh_history", {"cell_id": "b7"})
        assert "unknown cell_id" in out["error"]
        assert "g1, w8, w10" in out["error"]

    @pytest.mark.anyio
    async def test_bad_date(self, fixture_table):
        out = await call_tool(
            mcp, "get_soh_history", {"cell_id": "g1", "start": "last May"}
        )
        assert "ISO date" in out["error"]


class TestDataSource:
    @pytest.mark.anyio
    async def test_missing_local_file_is_unavailable(self, tmp_path, monkeypatch):
        monkeypatch.setenv("BATTERY_DATA_PATH", str(tmp_path / "nope.csv"))
        monkeypatch.setattr(data, "_download", _no_network)
        out = await call_tool(mcp, "list_battery_cells", {})
        assert out == {"error": DATA_UNAVAILABLE}

    @pytest.mark.anyio
    async def test_checksum_mismatch_is_unavailable(self, tmp_path, monkeypatch):
        path = tmp_path / "table.csv"
        path.write_text(FIXTURE_CSV)
        monkeypatch.setenv("BATTERY_DATA_PATH", str(path))
        out = await call_tool(mcp, "get_soh_history", {"cell_id": "g1"})
        assert out == {"error": DATA_UNAVAILABLE}

    @pytest.mark.anyio
    async def test_download_failure_is_unavailable(self, tmp_path, monkeypatch):
        monkeypatch.delenv("BATTERY_DATA_PATH", raising=False)
        monkeypatch.setenv("BATTERY_CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(data, "_download", _no_network)
        out = await call_tool(mcp, "list_battery_cells", {})
        assert out == {"error": DATA_UNAVAILABLE}

    def test_download_is_checked_and_cached(self, tmp_path, monkeypatch):
        raw = FIXTURE_CSV.encode()
        monkeypatch.delenv("BATTERY_DATA_PATH", raising=False)
        monkeypatch.setenv("BATTERY_CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(data, "CSV_SHA256", hashlib.sha256(raw).hexdigest())
        calls = []
        monkeypatch.setattr(data, "_download", lambda: calls.append(1) or raw)

        assert list(data.load_table()) == ["g1", "w8", "w10"]
        data.load_table.cache_clear()
        assert list(data.load_table()) == ["g1", "w8", "w10"]
        assert calls == [1]
        assert len(list(tmp_path.glob(f"*{data.CSV_NAME}"))) == 1


class TestMatchesScenarioBuildScript:
    """The server must read the same table, the same way, as the script that
    computes the battery scenarios' expected answers."""

    def test_pinned_source_constants_match(self):
        tree = ast.parse(BUILD_SCRIPT.read_text(encoding="utf-8"))
        script = {
            node.targets[0].id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
        }
        for name in ("HF_REPO", "HF_REVISION", "CSV_NAME", "CSV_SHA256"):
            assert getattr(data, name) == script[name], name

    def test_parse_matches_build_script(self):
        spec = importlib.util.spec_from_file_location("_bbs", BUILD_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        theirs = module.parse(FIXTURE_CSV)
        ours = data.parse(FIXTURE_CSV)
        assert set(theirs) == set(ours)
        for cell, records in ours.items():
            assert {
                r.rpt: {"date": r.test_date, "cap": r.capacity_ah, "soh": r.soh_percent}
                for r in records
            } == theirs[cell]


def _no_network():
    raise OSError("network disabled in tests")
