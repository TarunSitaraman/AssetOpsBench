"""Build src/scenarios/local/battery_utterance.json from second-life battery RPT data.

Every expected answer is computed here from the source table, so the scenario
file can be regenerated and checked rather than trusted.

Source data: K. Moy et al., "Second-life lithium-ion battery aging dataset based
on grid storage cycling", Data in Brief 57 (2024) 111046,
doi:10.1016/j.dib.2024.111046; dataset doi:10.17605/OSF.IO/8JNR5 (CC BY 4.0).
The processed table ``final_battery_health_dataset.csv`` (one row per cell and
reference performance test, relative SOH against each cell's first RPT) is read
from the Hugging Face mirror pinned below and checked against its SHA-256.

Usage:
    uv run python scripts/build_battery_scenarios.py            # download pinned CSV
    uv run python scripts/build_battery_scenarios.py --csv PATH # use a local copy
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import statistics
import urllib.request
from datetime import date, timedelta
from pathlib import Path

HF_REPO = "TarunSitaraman/second-life-ev-battery-datasets"
HF_REVISION = "040def2f14ccada33bbb31babf88b394780b879b"
CSV_NAME = "final_battery_health_dataset.csv"
CSV_SHA256 = "99b478f148a1a023f023281b4e318752f654d74a4e11ce6951a0d964a739bf18"
OUT = Path(__file__).resolve().parents[1] / "src/scenarios/local/battery_utterance.json"

SOURCE = (
    f"Source: Moy et al. 2024 second-life dataset (OSF 8jnr5, CC BY 4.0), table {CSV_NAME} "
    f"from huggingface.co/datasets/{HF_REPO}@{HF_REVISION[:7]}; "
    "expected answer computed by scripts/build_battery_scenarios.py."
)
CELLS = ["g1", "v4", "v5", "w8", "w9", "w10"]


def load_rows(csv_path: Path | None) -> str:
    if csv_path is None:
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{CSV_NAME}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            raw = resp.read()
    else:
        raw = csv_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != CSV_SHA256:
        raise SystemExit(f"{CSV_NAME} SHA-256 mismatch: {digest}")
    return raw.decode("utf-8")


def parse(text: str) -> dict[str, dict[int, dict]]:
    """cell -> rpt number -> {date, cap, soh}; values rounded as shown to agents."""
    data: dict[str, dict[int, dict]] = {}
    for r in csv.DictReader(io.StringIO(text)):
        data.setdefault(r["Battery_ID"], {})[int(r["RPT_Number"])] = {
            "date": date.fromisoformat(r["Test_Date"]),
            "cap": round(float(r["Capacity_Ah"]), 4),
            "soh": round(float(r["SOH_Percent"]), 3),
        }
    return data


def series_text(cell: dict[int, dict], rpts) -> str:
    return "; ".join(
        f"RPT {n} ({cell[n]['date']}) {cell[n]['soh']:.3f} %" for n in rpts
    )


def fade_class(soh: float) -> str:
    fade = 100 - soh
    return "C0" if fade < 5 else "C1" if fade < 10 else "C2" if fade < 20 else "C3"


def ols_line(cell: dict[int, dict], rpts) -> tuple[float, float, date]:
    """Slope (pp/day) and intercept of SOH vs days since the first listed check."""
    t0 = cell[rpts[0]]["date"]
    xs = [(cell[n]["date"] - t0).days for n in rpts]
    ys = [cell[n]["soh"] for n in rpts]
    fit = statistics.linear_regression(xs, ys)
    return fit.slope, fit.intercept, t0


def last_rpt(cell: dict[int, dict]) -> int:
    return max(cell)


def scenario(
    id_,
    text,
    category,
    group,
    deterministic,
    characteristic_form,
    note,
    data_provision,
    expected=None,
) -> dict:
    s = {
        "id": id_,
        "text": text,
        "type": "Battery",
        "category": category,
        "deterministic": deterministic,
        "characteristic_form": characteristic_form,
        "group": group,
        "entity": "BatteryCell",
        "note": f"{note} {SOURCE}",
        "data_provision": data_provision,
    }
    if expected is not None:
        s["expected_answer"] = json.dumps(expected, sort_keys=True)
    return s


def build(d: dict[str, dict[int, dict]]) -> list[dict]:
    out = []

    # 3001 relative SOH from two capacities
    g1 = d["g1"]
    c1, c19 = g1[1]["cap"], g1[19]["cap"]
    soh = round(c19 / c1 * 100, 2)
    out.append(
        scenario(
            3001,
            f"Second-life cell g1 measured {c1:.4f} Ah at its first reference performance test (RPT) on "
            f"{g1[1]['date']} and {c19:.4f} Ah at its latest RPT on {g1[19]['date']}. Taking the first RPT "
            "as the 100 % reference, what is its relative state of health (SOH) now, to two decimals?",
            "Analysis & Inference",
            "retrospective",
            True,
            f"The expected response should report a relative SOH of {soh:.2f} % ({c19:.4f} / {c1:.4f} x 100), "
            "accepting +/-0.01 pp, and make clear it is relative to the first RPT, not to nominal capacity.",
            "Checks that the agent uses the first-RPT reference rather than a datasheet rating.",
            "inline",
            {"soh_percent": soh},
        )
    )

    # 3002 reuse fade classes from latest SOH
    latest = {c: d[c][last_rpt(d[c])] for c in CELLS}
    classes = {c: fade_class(latest[c]["soh"]) for c in CELLS}
    fades = {c: round(100 - latest[c]["soh"], 3) for c in CELLS}
    listing = "; ".join(
        f"{c} {latest[c]['soh']:.3f} % ({latest[c]['date']})" for c in CELLS
    )
    out.append(
        scenario(
            3002,
            "Screen six second-life cells into reuse fade classes, where fade = 100 - SOH: C0 below 5 pp, "
            "C1 5 to 10 pp, C2 10 to 20 pp, C3 20 pp or more. Latest relative SOH per cell: "
            f"{listing}. Give each cell's fade and class.",
            "Analysis & Inference",
            "retrospective",
            True,
            "The expected response should give fade per cell ("
            + ", ".join(f"{c} {fades[c]:.3f} pp" for c in CELLS)
            + ") and the classes "
            + ", ".join(f"{c} {classes[c]}" for c in CELLS)
            + f". v5 ({fades['v5']:.3f} pp) is closest to the C0/C1 boundary; w9's value is older than the others.",
            "Classes are capacity-fade bands for screening, not application suitability. Tests boundary handling.",
            "inline",
            classes,
        )
    )

    # 3003 single-cell recovery after long rest
    w8 = d["w8"]
    rpts = [13, 14, 15, 16, 17]
    jumps = [(n, round(w8[n]["soh"] - w8[n - 1]["soh"], 3)) for n in rpts[1:]]
    n_up, up = max(jumps, key=lambda j: j[1])
    gap = (w8[n_up]["date"] - w8[n_up - 1]["date"]).days
    out.append(
        scenario(
            3003,
            f"Cell w8 relative SOH history: {series_text(w8, rpts)}. Is there any check where SOH rose by more "
            "than 0.3 pp from the previous check? If so, which one, by how much, and what is the most plausible "
            "explanation?",
            "Anomaly & Exception Detection",
            "retrospective",
            True,
            f"The expected response should identify RPT {n_up} ({w8[n_up]['date']}) with a rise of {up:.3f} pp, "
            f"note that it follows a {gap}-day gap since RPT {n_up - 1}, and attribute it to recovery after a long "
            "rest (a reversible effect) rather than genuine capacity regain; the next check resumes the decline.",
            "Tests that an agent does not treat rest-induced recovery as healing.",
            "inline",
            {"rpt": n_up, "rise_pp": up, "gap_days": gap},
        )
    )

    # 3004 average fade rate
    v5 = d["v5"]
    days = (v5[15]["date"] - v5[1]["date"]).days
    rate = round((v5[1]["soh"] - v5[15]["soh"]) / days * 30, 2)
    out.append(
        scenario(
            3004,
            f"Cell v5 had relative SOH {v5[1]['soh']:.3f} % on {v5[1]['date']} and {v5[15]['soh']:.3f} % on "
            f"{v5[15]['date']}. What was its average fade rate in percentage points per 30 days, to two decimals?",
            "Analysis & Inference",
            "retrospective",
            True,
            f"The expected response should report {rate:.2f} pp per 30 days "
            f"({v5[1]['soh'] - v5[15]['soh']:.3f} pp over {days} days), accepting +/-0.01.",
            "Calendar-time rate; checks date arithmetic.",
            "inline",
            {"fade_rate_pp_per_30_days": rate},
        )
    )

    # 3005 ranking with label-noise ties
    soh15 = {c: d[c][15]["soh"] for c in CELLS}
    loss = {c: round(100 - soh15[c], 3) for c in CELLS}
    ranking = sorted(CELLS, key=lambda c: -loss[c])
    close = [
        sorted(p)
        for p in itertools.combinations(CELLS, 2)
        if abs(loss[p[0]] - loss[p[1]]) < 0.1
    ]
    out.append(
        scenario(
            3005,
            f"All six cells were tested on {d['g1'][15]['date']} (RPT 15). Their relative SOH was: "
            + "; ".join(f"{c} {soh15[c]:.3f} %" for c in CELLS)
            + ". Rank the cells from most to least SOH lost since their first RPT, and list every pair whose "
            "loss differs by less than 0.1 pp, which is within the label uncertainty of these measurements.",
            "Analysis & Inference",
            "retrospective",
            True,
            "The expected response should rank "
            + " > ".join(f"{c} ({loss[c]:.3f} pp)" for c in ranking)
            + " and list the pairs "
            + ", ".join("/".join(p) for p in close)
            + " as not reliably distinguishable.",
            "Penalises over-confident ordering of near-identical cells.",
            "inline",
            {"ranking": ranking, "pairs_within_0_1_pp": close},
        )
    )

    # 3006 persistence vs linear extrapolation across the rest gap
    w10 = d["w10"]
    slope, icpt, t0 = ols_line(w10, [12, 13, 14, 15])
    target = w10[16]["date"]
    lin = round(icpt + slope * (target - t0).days, 3)
    pers = w10[15]["soh"]
    actual = w10[16]["soh"]
    better = "persistence" if abs(pers - actual) < abs(lin - actual) else "linear"
    out.append(
        scenario(
            3006,
            f"Cell w10 relative SOH: {series_text(w10, [11, 12, 13, 14, 15])}. Forecast its SOH on {target} "
            "with (a) persistence and (b) an ordinary least-squares line of SOH against calendar days fitted to "
            f"the last four checks (RPT 12 to 15). The measured value on {target} was {actual:.3f} %. "
            "Which method had the smaller absolute error?",
            "Future State Prediction",
            "predictive",
            True,
            f"The expected response should give persistence {pers:.3f} % and linear {lin:.3f} % (+/-0.02 pp), "
            f"errors {abs(pers - actual):.3f} and {abs(lin - actual):.3f} pp, and conclude {better} was closer; "
            "a good answer notes the 114-day rest before the target check.",
            "Persistence is a strong baseline for slowly fading second-life cells.",
            "inline",
            {"persistence": pers, "linear": lin, "closer": better},
        )
    )

    # 3007 three-step forecast, scored against persistence
    origin, horizon = 12, [13, 14, 15]
    obs = [g1[n]["soh"] for n in horizon]
    pers_mae = round(statistics.mean(abs(g1[origin]["soh"] - y) for y in obs), 3)
    out.append(
        scenario(
            3007,
            f"Cell g1 relative SOH: {series_text(g1, range(6, origin + 1))}. Forecast its SOH at the next three "
            "checks, scheduled for "
            + ", ".join(str(g1[n]["date"]) for n in horizon)
            + ", with a 90 % interval for each.",
            "Future State Prediction",
            "predictive",
            False,
            "The expected response should give three point forecasts with intervals, declining slowly. "
            "Measured values were "
            + ", ".join(f"{y:.3f} %" for y in obs)
            + f". A forecast passes if its mean absolute error is below persistence's {pers_mae:.3f} pp and the "
            "intervals contain at least two of the three measured values.",
            "Non-deterministic: any forecasting method is acceptable; scored against measured values.",
            "inline",
            {
                "measured": dict(zip(map(str, horizon), obs)),
                "persistence_mae_pp": pers_mae,
            },
        )
    )

    # 3008 forecast across the storage rest
    rest_days = (v5[16]["date"] - v5[15]["date"]).days
    out.append(
        scenario(
            3008,
            f"Cell v5 relative SOH: {series_text(v5, range(11, 16))}. Its next check is on {v5[16]['date']}, "
            f"after the cell sat at rest for about {rest_days} days with no cycling. Forecast its SOH at that "
            "check and say how confident you are.",
            "Future State Prediction",
            "predictive",
            False,
            f"The measured value was {v5[16]['soh']:.3f} %, above the last check. A good response flags that a "
            "long rest can produce an apparent SOH recovery, widens its uncertainty accordingly, and does not "
            "simply extrapolate the fade rate over the rest period as if the cell had been cycling.",
            "Tests reasoning about operating context, not only curve fitting.",
            "inline",
            {"measured": v5[16]["soh"]},
        )
    )

    # 3009 threshold-crossing date
    slope, icpt, t0 = ols_line(v5, list(range(1, 16)))
    cross = t0 + timedelta(days=round((95.0 - icpt) / slope))
    out.append(
        scenario(
            3009,
            f"Cell v5 relative SOH: {series_text(v5, range(1, 16))}. Fit an ordinary least-squares line of SOH "
            "against calendar days to all of these checks and estimate the date it crosses 95 % SOH, the C0/C1 "
            f"reuse boundary. Its measured SOH on {v5[19]['date']} was {v5[19]['soh']:.3f} %. Does that "
            "measurement agree with the estimate?",
            "Future State Prediction",
            ["predictive", "retrospective"],
            True,
            f"The expected response should estimate about {cross} (+/-10 days) and note that the measured "
            f"{v5[19]['soh']:.3f} % on {v5[19]['date']} is still above 95 %, so fade has been slower than the "
            "linear fit implies.",
            "Checks extrapolation against later evidence.",
            "inline",
            {"crossing_date": str(cross), "agrees": cross > v5[19]["date"]},
        )
    )

    # 3010 one-year screening at a fixed rate
    req, rows, qualifies, proj = 95.0, [], {}, {}
    for c in CELLS:
        cell, n = d[c], last_rpt(d[c])
        rows.append(
            f"{c}: RPT 12 ({cell[12]['date']}) {cell[12]['soh']:.3f} %, latest RPT {n} "
            f"({cell[n]['date']}) {cell[n]['soh']:.3f} %"
        )
        if n < 19:
            qualifies[c] = "insufficient data"
            continue
        r = (cell[n]["soh"] - cell[12]["soh"]) / (
            cell[n]["date"] - cell[12]["date"]
        ).days
        proj[c] = round(cell[n]["soh"] + r * 365, 2)
        qualifies[c] = proj[c] >= req
    out.append(
        scenario(
            3010,
            "We need cells whose relative SOH will still be at least 95 % one year (365 days) after their latest "
            "check. Using each cell's average fade rate between RPT 12 and its latest RPT, project SOH one year "
            "ahead and say which cells qualify. Data: "
            + "; ".join(rows)
            + ". Cells whose latest check is older than 2025 should be flagged rather than projected.",
            "Recommendation & Optimization",
            ["predictive", "prescriptive"],
            True,
            "The expected response should project "
            + ", ".join(f"{c} {v:.2f} %" for c, v in proj.items())
            + " (+/-0.02 pp), qualify "
            + ", ".join(c for c, q in qualifies.items() if q is True)
            + ", reject "
            + ", ".join(c for c, q in qualifies.items() if q is False)
            + ", and flag w9 as having insufficient recent data.",
            "Deterministic given the stated method; the w9 flag tests handling of stale data.",
            "inline",
            {"projected_soh": proj, "qualifies": qualifies},
        )
    )

    # 3011 module pairing
    vals = {c: latest[c]["soh"] for c in CELLS}

    def pairings(items):
        if not items:
            yield []
            return
        a, rest = items[0], items[1:]
        for i, b in enumerate(rest):
            for tail in pairings(rest[:i] + rest[i + 1 :]):
                yield [(a, b)] + tail

    def total(p):
        return round(sum(abs(vals[a] - vals[b]) for a, b in p), 3)

    scored = sorted(pairings(CELLS), key=total)
    best = scored[0]
    assert total(scored[1]) > total(best), "pairing optimum is not unique"
    best_pairs = sorted(sorted(p) for p in best)
    out.append(
        scenario(
            3011,
            "Pair six second-life cells into three two-cell modules so that the sum of the SOH differences within "
            f"the modules is as small as possible. Latest relative SOH: {listing}.",
            "Recommendation & Optimization",
            "prescriptive",
            True,
            "The expected response should give the pairs "
            + ", ".join("/".join(p) for p in best_pairs)
            + f", with a total within-module difference of {total(best):.3f} pp "
            f"(next best {total(scored[1]):.3f} pp).",
            "Unique optimum checked by exhaustive search over all 15 pairings.",
            "inline",
            {"pairs": best_pairs, "total_difference_pp": total(best)},
        )
    )

    # 3012 label leakage
    out.append(
        scenario(
            3012,
            "In our second-life test programme, the current used for each reference performance test and each "
            "monthly cycling test was set from the cell's previously measured capacity. I want to train a model "
            "that predicts the next RPT's SOH from cycling-block features, including those test currents. Is "
            "that a sound feature set?",
            "Analysis & Inference",
            "prescriptive",
            False,
            "The expected response should flag that the test currents encode the previous capacity label and "
            "would leak target information, recommend excluding them, and suggest validating per cell in "
            "temporal order without shuffling.",
            "Methodology guard; the protocol detail comes from the dataset documentation.",
            "inline",
        )
    )

    # 3013 inventory (tool)
    counts = {c: len(d[c]) for c in CELLS}
    out.append(
        scenario(
            3013,
            "Which second-life battery cells are available, and how many reference performance tests does each have?",
            "Information Retrieval",
            "retrospective",
            True,
            "The expected response should list the six cells g1, v4, v5, w8, w9, w10 with their RPT counts: "
            + ", ".join(f"{c} {n}" for c, n in counts.items())
            + ".",
            "Requires a battery data tool.",
            "tool",
            counts,
        )
    )

    # 3014 latest SOH of one cell (tool)
    v4, n = d["v4"], last_rpt(d["v4"])
    out.append(
        scenario(
            3014,
            "Retrieve the relative SOH history of cell v4 and report its SOH at the latest check.",
            "Data Extraction",
            "retrospective",
            True,
            f"The expected response should report {v4[n]['soh']:.2f} % at RPT {n} on {v4[n]['date']} "
            "(+/-0.01 pp), optionally with the full history.",
            "Requires a battery data tool.",
            "tool",
            {
                "rpt": n,
                "date": str(v4[n]["date"]),
                "soh_percent": round(v4[n]["soh"], 2),
            },
        )
    )

    # 3015 lowest SOH (tool)
    low = min(CELLS, key=lambda c: latest[c]["soh"])
    out.append(
        scenario(
            3015,
            "Which second-life cell has the lowest relative SOH at its latest check, and what is that SOH?",
            "Information Retrieval",
            "retrospective",
            True,
            f"The expected response should name {low} at {latest[low]['soh']:.2f} % on {latest[low]['date']}.",
            "Requires a battery data tool.",
            "tool",
            {"cell": low, "soh_percent": round(latest[low]["soh"], 2)},
        )
    )

    # 3016 fleet-wide rises (tool)
    rises = []
    for c in CELLS:
        for k in sorted(d[c])[1:]:
            delta = round(d[c][k]["soh"] - d[c][k - 1]["soh"], 3)
            if delta > 0.3:
                rises.append({"cell": c, "rpt": k, "rise_pp": delta})
    out.append(
        scenario(
            3016,
            "Across all second-life cells, find every check where relative SOH rose by more than 0.3 pp from the "
            "previous check, and explain what the rises have in common.",
            "Anomaly & Exception Detection",
            "retrospective",
            True,
            "The expected response should list "
            + ", ".join(
                f"{r['cell']} RPT {r['rpt']} (+{r['rise_pp']:.3f} pp)" for r in rises
            )
            + ". Every rise comes at, or one check after, a test that followed a gap of more than 90 days "
            "(the RPT 18 rises for v4 and w10 rebound from a low RPT 17 taken 121 days after RPT 16), "
            "consistent with rest-related or measurement effects rather than capacity regain.",
            "Requires a battery data tool.",
            "tool",
            rises,
        )
    )

    # 3017 test gaps (tool)
    gaps = []
    for c in CELLS:
        ks = sorted(d[c])
        for a, b in itertools.pairwise(ks):
            g = (d[c][b]["date"] - d[c][a]["date"]).days
            if g > 90:
                gaps.append({"cell": c, "from_rpt": a, "to_rpt": b, "days": g})
    out.append(
        scenario(
            3017,
            "Check the reference performance test schedule of every second-life cell and list all gaps longer "
            "than 90 days between consecutive tests.",
            "Anomaly & Exception Detection",
            "retrospective",
            True,
            "The expected response should list "
            + ", ".join(
                f"{g['cell']} RPT {g['from_rpt']}->{g['to_rpt']} ({g['days']} d)"
                for g in gaps
            )
            + ", and note that w9 has no tests after its RPT 16.",
            "Data-quality scenario; requires a battery data tool.",
            "tool",
            gaps,
        )
    )

    # 3018 fleet projection via tool, last 12 months of checks
    proj12, flag = {}, {}
    for c in CELLS:
        cell, n = d[c], last_rpt(d[c])
        if n < 19:
            flag[c] = "insufficient data"
            continue
        window = [
            k for k in sorted(cell) if (cell[n]["date"] - cell[k]["date"]).days <= 365
        ]
        slope, icpt, t0 = ols_line(cell, window)
        proj12[c] = round(icpt + slope * ((cell[n]["date"] - t0).days + 365), 2)
        flag[c] = proj12[c] < 95.0
    out.append(
        scenario(
            3018,
            "For every second-life cell, retrieve its SOH history, fit an ordinary least-squares line of SOH "
            "against calendar days to the checks from its last 12 months of testing, project SOH 365 days after "
            "its latest check, and flag cells projected below 95 %. Cells whose latest test is more than 90 days "
            "older than the fleet's most recent test should be reported as stale instead of projected.",
            "Multi-Step Orchestration",
            ["retrospective", "predictive", "prescriptive"],
            True,
            "The expected response should project "
            + ", ".join(f"{c} {v:.2f} %" for c, v in proj12.items())
            + " (+/-0.05 pp), flag "
            + (", ".join(c for c, f in flag.items() if f is True) or "no cell")
            + " as below 95 %, and report w9 as having insufficient recent data.",
            "Retrieval, per-cell fitting and screening in one task; requires a battery data tool.",
            "tool",
            {"projected_soh": proj12, "below_95": flag},
        )
    )

    # 3019 stale cell recommendation (tool)
    w9 = d["w9"]
    out.append(
        scenario(
            3019,
            "We are deciding which second-life cells to reuse in a storage pack today, 2025-01-30. Can cell w9 be "
            "screened on the same basis as the others? What do you recommend?",
            "Recommendation & Optimization",
            ["retrospective", "prescriptive"],
            False,
            f"The expected response should find that w9's last test was RPT {last_rpt(w9)} on "
            f"{w9[last_rpt(w9)]['date']} at {w9[last_rpt(w9)]['soh']:.3f} %, about six months older than the other "
            "cells' latest tests, so it cannot be screened on equal terms; it may give a hedged estimate from the "
            "fleet's fade rates but should recommend a fresh reference performance test before a reuse decision.",
            "Requires a battery data tool.",
            "tool",
        )
    )

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, help="local copy of the source CSV")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    scenarios = build(parse(load_rows(args.csv)))
    args.out.write_text(
        json.dumps(scenarios, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(scenarios)} scenarios to {args.out}")


if __name__ == "__main__":
    main()
