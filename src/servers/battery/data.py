"""Pinned second-life battery RPT table for the battery MCP server.

The table is ``final_battery_health_dataset.csv``, one row per cell and reference
performance test (RPT), with SOH relative to each cell's first RPT. It is the
same pinned file that ``scripts/build_battery_scenarios.py`` computes the
battery scenario answers from, read the same way, so tool output and expected
answers cannot drift apart.

Source: K. Moy et al., "Second-life lithium-ion battery aging dataset based on
grid storage cycling", Data in Brief 57 (2024) 111046,
doi:10.1016/j.dib.2024.111046; dataset doi:10.17605/OSF.IO/8JNR5 (CC BY 4.0).

Where the table comes from, in order:

1. ``BATTERY_DATA_PATH``: a local copy of the CSV.
2. A cached copy in ``BATTERY_CACHE_DIR`` (default: ``<tmp>/assetopsbench-battery``).
3. The pinned Hugging Face revision, downloaded once into the cache.

Every copy is checked against the pinned SHA-256 before use.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger("battery-mcp-server")

# Keep in step with scripts/build_battery_scenarios.py (a test checks this).
HF_REPO = "TarunSitaraman/second-life-ev-battery-datasets"
HF_REVISION = "040def2f14ccada33bbb31babf88b394780b879b"
CSV_NAME = "final_battery_health_dataset.csv"
CSV_SHA256 = "99b478f148a1a023f023281b4e318752f654d74a4e11ce6951a0d964a739bf18"

DATASET = {
    "name": "Stanford second-life Li-ion (NMC) cells, monthly reference performance tests",
    "citation": (
        "K. Moy et al., Data in Brief 57 (2024) 111046, doi:10.1016/j.dib.2024.111046; "
        "dataset doi:10.17605/OSF.IO/8JNR5"
    ),
    "license": "CC BY 4.0",
    "table": f"{CSV_NAME} from huggingface.co/datasets/{HF_REPO}@{HF_REVISION[:7]}",
    "soh_reference": (
        "soh_percent is relative to each cell's first RPT (RPT 1 = 100 %), "
        "not to nominal or datasheet capacity"
    ),
}


class BatteryDataUnavailable(RuntimeError):
    """The pinned table could not be read or failed its checksum."""


@dataclass(frozen=True)
class RptRecord:
    rpt: int
    test_date: date
    capacity_ah: float
    soh_percent: float


def _cache_dir() -> Path:
    default = Path(tempfile.gettempdir()) / "assetopsbench-battery"
    return Path(os.environ.get("BATTERY_CACHE_DIR", default))


def _download() -> bytes:
    url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{CSV_NAME}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def _checked(raw: bytes, origin: str) -> bytes:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != CSV_SHA256:
        raise BatteryDataUnavailable(f"{CSV_NAME} from {origin}: SHA-256 mismatch")
    return raw


def _read_raw() -> bytes:
    local = os.environ.get("BATTERY_DATA_PATH")
    if local:
        try:
            return _checked(Path(local).read_bytes(), "BATTERY_DATA_PATH")
        except OSError as exc:
            raise BatteryDataUnavailable(
                f"BATTERY_DATA_PATH unreadable: {exc}"
            ) from exc

    cached = _cache_dir() / f"{HF_REVISION[:12]}-{CSV_NAME}"
    if cached.is_file():
        try:
            return _checked(cached.read_bytes(), "cache")
        except BatteryDataUnavailable:
            logger.warning(
                "cached battery table failed its checksum; downloading again"
            )

    try:
        raw = _checked(_download(), "Hugging Face")
    except BatteryDataUnavailable:
        raise
    except Exception as exc:
        raise BatteryDataUnavailable(f"download failed ({type(exc).__name__})") from exc
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(cached)
    except OSError as exc:
        logger.warning("could not cache battery table: %s", exc)
    return raw


def parse(text: str) -> dict[str, list[RptRecord]]:
    """cell -> RPT records in RPT order, rounded as in the scenario build script."""
    cells: dict[str, list[RptRecord]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        cells.setdefault(row["Battery_ID"], []).append(
            RptRecord(
                rpt=int(row["RPT_Number"]),
                test_date=date.fromisoformat(row["Test_Date"]),
                capacity_ah=round(float(row["Capacity_Ah"]), 4),
                soh_percent=round(float(row["SOH_Percent"]), 3),
            )
        )
    return {
        cell: sorted(records, key=lambda r: r.rpt)
        for cell, records in sorted(cells.items(), key=lambda kv: _cell_key(kv[0]))
    }


def _cell_key(cell_id: str) -> tuple[str, int]:
    """Order g1, v4, v5, w8, w9, w10 rather than w10 before w8."""
    prefix = cell_id.rstrip("0123456789")
    digits = cell_id[len(prefix) :]
    return prefix, int(digits) if digits else -1


@lru_cache(maxsize=1)
def load_table() -> dict[str, list[RptRecord]]:
    """Load, verify and parse the pinned table once per process."""
    return parse(_read_raw().decode("utf-8"))
