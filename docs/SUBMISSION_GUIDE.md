# Organizer Handover & Submission Evaluation Guide

This short guide explains how to evaluate the submission cleanly without reading the full research archive.

---

## 1. Exact Files for Tournament Evaluation

| Artifact | Purpose | SHA-256 |
| :--- | :--- | :--- |
| [`../team.json`](../team.json) | **Official tournament team** (6-element list matching `engine.runner.parse_team` and web submission schema) | `d3ee7023ca0a28a41d2d45f69913ef3c1f638c331fef16f96c7d27de734845b6` |
| [`../policy.py`](../policy.py) | **Official tournament battle policy** (standalone `24,614`-byte Python stdlib module) | `ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea` |
| [`../team_info.json`](../team_info.json) | **Supplementary research metadata only** (preserved historical Phase 9/9.6 wrapper including tuned parameters and dev metrics; **not** a competing team) | `83e2c172f130ad37d6c7bad0c9618d4a4c8a40ad22a68e2fdd76dcd2c5cf197c` |

> **Important Note on `team.json` vs. `team_info.json`:** `team_info.json` wraps the exact same 6 Pokémon and 24 moves inside `{"label": ..., "team": [...], "params": ...}` for historical auditability, whereas `team.json` is the bare 6-element JSON list `[...]` accepted directly by the official simulator loader (`parse_team`) and the web evaluator at https://cynthias-gauntlet.onrender.com/.

---

## 2. Quick Validation & Public Practice Battles

Assuming you have an official copy of `updated_simulator/` (SHA-256 `5ac5d8e1887017843328ffee7049bb85a62a0c1642088bcc6ad110438da9bbe7`):

1. **Validate hashes, team legality (`40/40`), sandbox AST rules, and run a 10-battle public smoke check:**
   ```bash
   python scripts/validate_submission.py --sim-dir /path/to/updated_simulator --smoke-battles 10
   ```
2. **Run the organizer's built-in sandbox policy check directly:**
   ```bash
   PYTHONPATH=/path/to/updated_simulator python -m engine.policy --check policy.py
   ```
3. **Run an official practice evaluation directly using the simulator runner:**
   ```python
   import sys
   sys.path.insert(0, "/path/to/updated_simulator")
   from engine.policy import load_policy_from_source
   from engine.runner import evaluate

   pol = load_policy_from_source(open("policy.py", encoding="utf-8").read(), sandbox=True)
   res = evaluate("team.json", seeds=range(100), variant="public", policy=pol)
   print(res["win_rate"], len(res.get("fallbacks", [])))
   ```
4. **Web UI Evaluation:** Paste or upload [`team.json`](../team.json) and [`policy.py`](../policy.py) directly on https://cynthias-gauntlet.onrender.com/.

---

## 3. Where Everything Else Lives

- **Complete Methodology (Phases 1–10.2):** [`METHODOLOGY.md`](METHODOLOGY.md)
- **Full Verified Metrics & Ledgers:** [`EXPERIMENTAL_RESULTS.md`](EXPERIMENTAL_RESULTS.md)
- **Updated `learnsets.csv` Compatibility Audit:** [`DATASET_COMPATIBILITY.md`](DATASET_COMPATIBILITY.md)
- **Reproduction & Dependency Instructions:** [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- **Cryptographic Hashes & Predeclared Selection Gates:** [`../submission_manifest.json`](../submission_manifest.json)
- **Curated Research Code:** [`../src/`](../src/)
- **Curated Experimental Summaries & Plots:** [`../results/`](../results/) and [`../plots/`](../plots/)
