"""battery MCP Server.

Read-only access to the reference performance test (RPT) history of
second-life lithium-ion cells: which cells exist, and each cell's capacity and
relative state of health (SOH) at every check. Analysis (fade rates, forecasts,
screening) is left to the agent.

The data is a small pinned table, not a CouchDB collection; see ``data.py``.
"""

from __future__ import annotations

import logging
import os
from datetime import date

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from servers.db_errors import DATA_UNAVAILABLE

from .data import DATASET, BatteryDataUnavailable, RptRecord, load_table

load_dotenv()

_log_level = getattr(
    logging, os.environ.get("LOG_LEVEL", "WARNING").upper(), logging.WARNING
)
logging.basicConfig(level=_log_level)
logger = logging.getLogger("battery-mcp-server")

mcp = FastMCP(
    "battery",
    instructions=(
        "Battery cell health records: list second-life Li-ion cells and read each "
        "cell's reference performance test history (capacity and SOH relative to "
        "its first test)."
    ),
)


# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------


class ErrorResult(BaseModel):
    error: str


class CellSummary(BaseModel):
    cell_id: str
    rpt_count: int
    first_rpt: int
    first_test_date: str
    latest_rpt: int
    latest_test_date: str
    latest_soh_percent: float


class CellListResult(BaseModel):
    dataset: dict[str, str]
    total: int
    cells: list[CellSummary]


class RptRow(BaseModel):
    rpt: int
    test_date: str
    capacity_ah: float
    soh_percent: float


class SohHistoryResult(BaseModel):
    cell_id: str
    soh_reference: str
    total: int
    records: list[RptRow]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _table() -> dict[str, list[RptRecord]] | ErrorResult:
    try:
        return load_table()
    except BatteryDataUnavailable as exc:
        logger.warning("battery data unavailable: %s", exc)
        return ErrorResult(error=DATA_UNAVAILABLE)


def _parse_day(value: str | None, name: str) -> date | None:
    if value is None or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}")


def _resolve_cell(table: dict[str, list[RptRecord]], cell_id: str) -> str | None:
    wanted = (cell_id or "").strip().lower()
    for known in table:
        if known.lower() == wanted:
            return known
    return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool(title="List Battery Cells")
def list_battery_cells() -> CellListResult | ErrorResult:
    """List the second-life battery cells with records, with each cell's number of
    reference performance tests (RPTs), first and latest test dates, and SOH at
    the latest test. SOH is relative to the cell's first RPT."""
    table = _table()
    if isinstance(table, ErrorResult):
        return table
    cells = [
        CellSummary(
            cell_id=cell,
            rpt_count=len(records),
            first_rpt=records[0].rpt,
            first_test_date=records[0].test_date.isoformat(),
            latest_rpt=records[-1].rpt,
            latest_test_date=records[-1].test_date.isoformat(),
            latest_soh_percent=records[-1].soh_percent,
        )
        for cell, records in table.items()
    ]
    return CellListResult(dataset=DATASET, total=len(cells), cells=cells)


@mcp.tool(title="Get Battery SOH History")
def get_soh_history(
    cell_id: str,
    start: str | None = None,
    end: str | None = None,
) -> SohHistoryResult | ErrorResult:
    """Return a cell's reference performance test history in test order: RPT
    number, test date, measured capacity (Ah) and SOH (%) relative to the cell's
    first RPT.

    Args:
        cell_id: Cell identifier, e.g. "v4" (see list_battery_cells).
        start: Optional ISO date; only tests on or after it.
        end: Optional ISO date; only tests on or before it.
    """
    table = _table()
    if isinstance(table, ErrorResult):
        return table
    cell = _resolve_cell(table, cell_id)
    if cell is None:
        return ErrorResult(
            error=f"unknown cell_id {cell_id!r}; known cells: {', '.join(table)}"
        )
    try:
        lo = _parse_day(start, "start")
        hi = _parse_day(end, "end")
    except ValueError as exc:
        return ErrorResult(error=str(exc))
    rows = [
        RptRow(
            rpt=r.rpt,
            test_date=r.test_date.isoformat(),
            capacity_ah=r.capacity_ah,
            soh_percent=r.soh_percent,
        )
        for r in table[cell]
        if (lo is None or r.test_date >= lo) and (hi is None or r.test_date <= hi)
    ]
    return SohHistoryResult(
        cell_id=cell,
        soh_reference=DATASET["soh_reference"],
        total=len(rows),
        records=rows,
    )


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
