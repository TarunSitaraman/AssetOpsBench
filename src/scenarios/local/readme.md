# Local scenarios

## battery_utterance.json

Battery health forecasting and reuse-screening scenarios (ids 3001–3019, `type: "Battery"`) for six second-life NMC cells with roughly monthly reference performance tests (RPTs). Relative SOH is capacity against each cell's first RPT.

- `data_provision: "inline"` scenarios carry their data in the question and can run with any agent today.
- `data_provision: "tool"` scenarios need a tool that serves per-cell RPT history; no server in this repository provides it yet.
- `expected_answer` is computed, not hand-written. Regenerate with `uv run python scripts/build_battery_scenarios.py`, which downloads the pinned source CSV and checks its SHA-256.

Source and licence: K. Moy, M. A. Khan, S. Fasolato, G. Pozzato, A. Allam and S. Onori, "Second-life lithium-ion battery aging dataset based on grid storage cycling", *Data in Brief* 57 (2024) 111046, doi:10.1016/j.dib.2024.111046; dataset doi:10.17605/OSF.IO/8JNR5, CC BY 4.0. Values are taken from the processed table `final_battery_health_dataset.csv` in the mirror `huggingface.co/datasets/TarunSitaraman/second-life-ev-battery-datasets`, whose RPT capacities include pulse-test charge (up to about 0.09 pp of SOH); tolerances in `characteristic_form` allow for this.
