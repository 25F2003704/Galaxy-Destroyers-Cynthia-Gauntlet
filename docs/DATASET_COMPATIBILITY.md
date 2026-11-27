# Dataset Update & Serialization Compatibility Audit

This document summarizes two distinct compatibility audits verifying that the final submission remains unchanged, 100% legal, and bit-identical across both:

1. The organizer's updated filtered `learnsets.csv` release (Phase 10.1), and
2. Simplifying `team.json` from the historical metadata wrapper (`team_info.json`) into the bare 6-element list format (Phase 10.2).

---

## 1. Organizer `learnsets.csv` Update Audit

When the organizer released the updated pre-filtered `learnsets.csv`, we conducted a full record-by-record comparison (`results/dataset_update_audit/`) followed by a 100-seed isolated simulator replay test (`src/dataset_compatibility_smoke.py`).

### Diff Summary (`results/dataset_update_audit/file_comparison_summary.csv`, `search_space_impact.json`)

| Metric | Original `updated_simulator/cynthia_data` | Updated Filtered Dataset | Delta |
| :--- | :---: | :---: | :---: |
| Raw `learnsets.csv` rows | `29,451` | `10,001` | `-19,450` |
| Semantic `added` / `modified` rows | `0` | `0` | `0` |
| Unique moves in `learnsets.csv` | `466` | `201` | `-265` *(all unsupported)* |
| Other 4 CSVs (`pokemon`, `moves`, `costs`, `type_chart`) | Baseline | Identical | **0 byte/record diff** |
| Eligible Gen 1–4 non-legendary species (`>= 4` supported moves) | `443` | `443` | **`0`** |
| Supported `(pokemon, move)` pairs (458 eligible-class species) | `8,868` | `8,868` | **`0`** |
| Total 4-move search combinations across 443 species | `3,746,377` | `3,746,377` | **`0`** |
| Champion 24 moves legal | `24 / 24` | `24 / 24` | **`0` changes** |
| Cynthia canonical 9 supported learnsets (`canonical_nine_impact.csv`) | Unchanged | Unchanged | **`0` supported changes** |

- **Why zero impact occurred:** All `19,450` removed rows belong strictly to the `265` unsupported moves already present in `config/unsupported_moves.json` and filtered out at load time by `engine.data.is_move_supported()`. Every legal battle move (`201` moves) and method metadata entry remained identical.
- **Conclusion:** **Severity `GREEN`** — zero reoptimization or retraining required.

### Isolated 100-Seed Battle & Candidate-Ordering Smoke Test (`results/dataset_compatibility_smoke/smoke_test_report.json`)

Using an ephemeral copy of `updated_simulator/` with `cynthia_data/learnsets.csv` swapped for the new filtered `learnsets.csv` across seeds `0..99` (`CynthiaBot(variant="public")`):
- **Frozen team legal & cost `40/40`:** `True` under both datasets.
- **Sandbox AST & policy check:** `valid=True`, `0` errors under both datasets.
- **Per-species supported move lists & `P2_mean_threat` candidate rankings (`443` species):** Exact SHA-256 identity across all 5 ordering hashes.
- **Battle traces (`100` public seeds):** **`100/100` identical complete `battle.log` SHA-256 digests** (`99/100` wins on both, `0` fallbacks, `1,836` damage events matched, `129` critical-hit events matched).

---

## 2. Distinct Check: Simplified `team.json` vs. Historical `team_info.json` Serialization Test

During Phase 10.2 packaging, the metadata-rich champion file (`team_info.json`, `{"label": ..., "team": [...], "params": ...}`, SHA-256 `83e2c172f130ad37d6c7bad0c9618d4a4c8a40ad22a68e2fdd76dcd2c5cf197c`) was preserved cleanly as supplementary documentation, while [`../team.json`](../team.json) (`d3ee7023ca0a28a41d2d45f69913ef3c1f638c331fef16f96c7d27de734845b6`) was formatted as the bare 6-element list `[{"species": ..., "moves": [...]}, ...]`.

- **Why simplification mattered:** `engine.runner.parse_team()` expects either a raw JSON list or `{"pokemon": [...]}`, so passing the metadata dict directly returns `0` Pokémon (`len == 0`), whereas simplified `team.json` parses cleanly (`len == 6`, cost `40/40`, `validate_team == True`).
- **Paired Serialization Verification (Seeds `8100000..8100099`, `200` invocations):** Running both the historical equivalent from `team_info["team"]` and simplified `team.json` with frozen `policy.py` against public Cynthia produced **`100/100` identical complete battle traces** (`97/100` wins on both, `0` fallbacks, `1,870` damage events matched, `123` critical-hit events matched, `100/100` exact `battle.log` digests).
