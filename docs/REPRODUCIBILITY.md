# Reproducibility & Execution Guide

This guide clearly separates **(A)** evaluating the final tournament submission, **(B)** reproducing key benchmarks, plots, and compatibility audits, and **(C)** repeating the full multi-phase research campaign.

---

## 1. Environment & External Simulator Setup

- **Python Version:** Python `3.11+` (final audits verified on Python `3.13`).
- **`policy.py` Runtime Dependencies:** **Zero external libraries** (`base64`, `math`, `zlib` stdlib only).
- **Research & Plotting Dependencies** ([`../requirements.txt`](../requirements.txt)): `numpy>=2.0,<3.0`, `scipy>=1.13,<2.0`, `scikit-learn>=1.5,<2.0`, `matplotlib>=3.9,<4.0`.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Organizer-owned simulator directories (`updated_simulator/`, `official_simulator/`, and `cynthia_data/`) are **intentionally excluded from redistribution**. Supply them externally without copying private variant files:

- **Windows PowerShell:** `$env:CYNTHIA_SIMULATOR_DIR = "C:\path\to\updated_simulator"` (and optionally `$env:CYNTHIA_OFFICIAL_SIMULATOR_DIR = "C:\path\to\official_simulator"` if reproducing Phases 2–4).
- **Linux / macOS:** `export CYNTHIA_SIMULATOR_DIR="/path/to/updated_simulator"`.
- Or place an untracked `updated_simulator/` directory at the repository root (already covered by `.gitignore`).

Expected public updated simulator engine hash: `5ac5d8e1887017843328ffee7049bb85a62a0c1642088bcc6ad110438da9bbe7`. Never access or distribute `variants_private/`.

---

## (A) Running & Validating the Final Tournament Solution

1. **Artifact Integrity & Official Validator + Sandbox Check + 10 Public Battles:**
   ```bash
   python scripts/validate_submission.py --sim-dir /path/to/updated_simulator --smoke-battles 10
   ```
   Expected hashes checked automatically:
   - `team.json`: `d3ee7023ca0a28a41d2d45f69913ef3c1f638c331fef16f96c7d27de734845b6` (valid 6-element list, cost `40/40`)
   - `team_info.json`: `83e2c172f130ad37d6c7bad0c9618d4a4c8a40ad22a68e2fdd76dcd2c5cf197c` (matching metadata wrapper)
   - `policy.py`: `ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea` (`24,614` bytes)
   - Expected result: `"team_legal": true`, `"team_cost": 40`, `"policy_check": {"valid": true}`, `"smoke_fallbacks": 0`.

2. **Direct Organizer Policy CLI Check:**
   ```bash
   PYTHONPATH=/path/to/updated_simulator python -m engine.policy --check policy.py
   ```
   Expected result: JSON `"valid": true, "errors": []` with exit code `0`.

3. **Filtered `learnsets.csv` Legality Verification:**
   ```bash
   python scripts/validate_submission.py --sim-dir /path/to/updated_simulator --learnsets-csv /path/to/filtered/learnsets.csv --smoke-battles 0
   ```

---

## (B) Reproducing Benchmarks, Compatibility Smoke Test & Figures

1. **Regenerate All 5 Publication Figures (No simulator needed):**
   ```bash
   python scripts/generate_plots.py
   ```
   Reads curated CSV/JSON summaries under `results/` and regenerates `plots/*.png`.

2. **Reproduce the `4 × 1,000`-Seed Final Local Benchmark (`~20s`–`40s` multicore):**
   ```bash
   CYNTHIA_SIMULATOR_DIR=/path/to/updated_simulator python -m src.final_benchmark
   ```
   Writes summary CSV/JSON to `results/final_benchmark/`. Expected public win rate: `964/1000` (`96.40%`) vs `842/1000` (`84.20%`) default policy (`0` fallbacks).

3. **Reproduce the Isolated Dataset Compatibility Smoke Test (`100` Public Seeds):**
   ```bash
   python -m src.dataset_compatibility_smoke --sim-dir /path/to/updated_simulator --new-learnsets /path/to/filtered/learnsets.csv
   ```
   Expected result: `"status": "PASS"`, `"full_battle_log_sha256_matches": 100`, `"candidate_hashes_equal": true`.

---

## (C) Repeating Historical Multi-Phase Optimization Campaigns

- **Phases 7–9.6 (`updated_simulator`):** Entry modules include `src/phase7_experiment.py`, `src/phase8_intelligence.py`, `src/phase8_search.py`, `src/phase8_finalize.py`, `src/phase9_runner.py`, `src/phase9_5_stage_def.py`, and `src/phase9_6_run.py`. Require `CYNTHIA_SIMULATOR_DIR` pointing to `updated_simulator/`. Note: full Phase 8/9/9.6 campaigns originally executed tens of thousands of multiprocessing battles across large intermediate SQLite caches (excluded from this clean repository to keep artifact size compact).
- **Phases 2–4 (`official_simulator` baseline `f9153bec...`):** Modules such as `src/data_loader.py`, `src/evolutionary_search.py`, and `src/phase4_common.py` require supplying the older baseline `official_simulator/` via `CYNTHIA_OFFICIAL_SIMULATOR_DIR` and therefore cannot execute solely from `updated_simulator/`.
- **Offline Replay Limitations:** Exact historical Phase 8/9 SQLite raw battle caches (`>100 MB`), `engine_versions/` bundle manifests, and Phase 9.5 live hosted API server internals are intentionally omitted from the submission ZIP; curated JSON/CSV results under `results/` document their verified outcomes.
