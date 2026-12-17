"""Schema checks for src/scenarios/local/battery_utterance.json.

Follows docs/guideline/utterance_design_guideline.md (required fields) and
loads the file through the evaluation pipeline's own loader.
Expected answers are produced by scripts/build_battery_scenarios.py.
"""

import json
from pathlib import Path

from evaluation.loader import load_scenarios

LOCAL = Path(__file__).resolve().parents[1] / "local"
BATTERY = LOCAL / "battery_utterance.json"
REQUIRED = {
    "id": int,
    "text": str,
    "type": str,
    "category": str,
    "deterministic": bool,
    "characteristic_form": str,
    "group": (str, list),
    "entity": (str, list),
    "note": str,
}
GROUPS = {"retrospective", "predictive", "prescriptive"}


def _raw() -> list[dict]:
    return json.loads(BATTERY.read_text(encoding="utf-8"))


def test_loads_through_evaluation_loader():
    scenarios = load_scenarios(BATTERY)
    assert len(scenarios) == len(_raw()) > 0
    assert all(s.type == "Battery" and s.text for s in scenarios)


def test_required_guideline_fields():
    for s in _raw():
        for field, kind in REQUIRED.items():
            assert isinstance(s.get(field), kind), (s.get("id"), field)
        groups = s["group"] if isinstance(s["group"], list) else [s["group"]]
        assert set(groups) <= GROUPS, s["id"]
        assert s["data_provision"] in {"inline", "tool"}, s["id"]


def test_ids_unique_in_battery_block_and_across_local_files():
    ids = [s["id"] for s in _raw()]
    assert len(ids) == len(set(ids))
    assert all(3000 < i < 4000 for i in ids)
    others = {
        s["id"]
        for f in LOCAL.glob("*.json")
        if f != BATTERY
        for s in json.loads(f.read_text(encoding="utf-8"))
    }
    assert not others & set(ids)


def test_deterministic_scenarios_have_parsable_expected_answer():
    for s in _raw():
        if s["deterministic"]:
            assert json.loads(s["expected_answer"]) not in (None, "", [], {}), s["id"]
