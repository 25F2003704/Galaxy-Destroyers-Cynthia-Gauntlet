# Experimental Results & Cumulative Accounting

All experimental metrics below come directly from verified result summaries under `results/`. **Simulator versions are never mixed inside a controlled comparison:** Phases 2–4 reflect `official_simulator/` (`f9153bec...`), whereas Phases 6–10.2 reflect `updated_simulator/` (`5ac5d8e1...`). Synthetic critical-hit modifiers (`C1..C5`) and adversarial behaviors (`B1..B10`) are **hypothetical research stress environments**, not private organizer tournament configurations.

---

## 1. Final Post-Packaging Local Benchmark (`results/final_benchmark/`)

Evaluated across **`1,000` fresh common seeds (`7000000..7000999`) per arm** using the frozen champion team and [`../policy.py`](../policy.py):

| Benchmark Arm | Battles | Wins / Losses | Win % (Wilson 95% CI) | Avg Winning Turns | Canonical Macro / Q10 / Worst | Fallbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Public Cynthia + Custom `policy.py`** | `1,000` | `964 / 36` | **`96.40%`** `[95.06%, 97.39%]` | `12.988` | — | `0` |
| **2. Public Cynthia + Default `P0` Policy** | `1,000` | `842 / 158` | `84.20%` `[81.81%, 86.33%]` | `13.089` | — | `0` |
| **3. Balanced Canonical `C0` + Custom `policy.py`** | `1,000` | `968 / 32` | **`96.80%`** `[95.52%, 97.72%]` | `12.814` | `96.83%` / `91.67%` / `83.33%` | `0` |
| **4. Balanced Canonical `C3` (`+0.20` crit) + Custom** | `1,000` | `958 / 42` | **`95.80%`** `[94.37%, 96.88%]` | `11.711` | `95.83%` / `85.83%` / `75.00%` | `0` |

- **Custom-Policy Improvement Over Same-Team Default `P0`:** **`+12.20` percentage points** (`96.40%` vs `84.20%`, paired 95% bootstrap CI **`[+9.70, +14.70]` pp**; `812` both win, `6` both lose, `152` custom-only wins vs `30` default-only wins, exact two-sided McNemar $p = 7.70 \times 10^{-21}$).
- **Sensitivity to Hypothetical Additive `+0.20` Crit Shift (`C3` vs `C0`):** `-1.00 pp` (paired 95% CI `[-2.60, +0.60] pp`, exact McNemar $p = 0.2604$; not statistically significant).

---

## 2. Historical Progression Across Project Phases

| Phase | Simulator Engine | Champion Team (`cost`) | Policy | Official Public | Canonical Macro (84 Rosters) | Notes |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 2** | `official_simulator` | Analytical `team_01` (`40`) | `P0` | `72.80%` (`728/1000`) | — | Static matchup heuristic |
| **Phase 3** | `official_simulator` | `ralts/gyarados/slaking/feebas/kadabra/gallade` (`40`) | `P0` | **`91.47%`** (`9147/10000`) | — | Exhaustive order + local GA |
| **Phase 7** | `updated_simulator` | 4 core teams benchmarked | `P2_mean_threat` | `59.50%` (`n=400`) | **`73.59%`** (`n=1344`) | `org_best_ref`: `71.43%`, `P0`: `55.73%` |
| **Phase 8** | `updated_simulator` | `azurill/slaking/weavile/marill/kadabra/heracross` (`40`) | `P2` co-adapted | **`96.50%`** (`193/200`) | **`96.03%`** (`1936/2016`) | Worst roster `79.17%`, `Q10 = 88.75%` |
| **Phase 9** | `updated_simulator` | Frozen Phase 8 Champion (`40`) | `policy.py` | **`96.20%`** (`1924/2000`) | **`96.68%`** (`8121/8400`) | Worst roster **`85.00%`**, practice `96.60%` |
| **Phase 9.6** | `updated_simulator` | **Finalist A (`azurill`, retained)** | `policy.py` | **`96.20%`** (`1924/2000`) | **`96.59%`** (`2434/2520`) | Final paired selection vs Ralts |
| **Final Benchmark** | `updated_simulator` | Frozen Submission (`40`) | `policy.py` | **`96.40%`** (`964/1000`) | **`96.80%`** (`968/1000` balanced) | `+12.20 pp` over default `P0` (`842/1000`) |

---

## 3. Phase 8 Surrogate Cross-Validation & Evolutionary Metrics

From `results/phase8/surrogate_validation.csv` (strict `GroupKFold` by sorted 6-species roster) and `results/phase8/architecture_comparison.csv`:

| Stage-C Samples (`N` / Rosters) | `baseline_analytical` $\rho$ | `compact_ridge_5` $\rho$ | `ridge_14` $\rho$ / RMSE | `nonlinear_gbr` $\rho$ / RMSE |
| :---: | :---: | :---: | :---: | :---: |
| Gen 0 (`38` / `38`) | `0.5320` | `0.6315` | **`0.6790`** / `0.1630` | `0.6173` / `0.1696` |
| Gen 6 (`86` / `64`) | `0.6437` | `0.7336` | `0.7795` / `0.1642` | **`0.8791`** / `0.1361` |
| Gen 16 (`166` / `108`) | `0.5308` | `0.7449` | **`0.8158`** / `0.1549` | `0.7950` / `0.1339` |
| Gen 21 (`212` / `135`) | `0.5213` | `0.7447` | `0.7775` / `0.1473` | **`0.7924`** / **`0.1177`** |

Across 10 tested architectures, **`slaking` cores (`141` elites)** reached `F = 0.94514` (`97.62%` dev canonical), compared to `three_carry` (`0.57922`), `four_combat` (`0.56039`), `five_combat` (`0.52579`), `balanced` (`0.42379`), and `defensive_pivot` (`0.08864`).

---

## 4. Phase 9 & Phase 9.6 Robustness, Finalist Selection & Sandbox Parity

- **Phase 9 Practice Personalities (`300` seeds each):** `public` `96.67%`, `offensive` `97.67%`, `defensive` `96.33%`, `speed` `95.67%`, `status` `96.67%` (mean **`96.60%`**, `0` fallbacks).
- **Phase 9 Adversarial Stress Suites (`300` battles each):** ranged from **`88.00%`** (`adv_priority_speed_rush` & `adv_defensive_l6_switcher`) up to **`96.33%`** (`adv_high_acc_mixed_coverage`) with **`0` fallbacks**.

| Phase 9.6 Paired Stratum | Battles (`Clusters`) | Finalist A (`Azurill`) | Finalist B (`Ralts`) | Paired `B - A` (Cluster 95% CI) | McNemar Exact $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `public_2000` | `2,000` (`2,000`) | `96.20%` (`1924/2000`) | **`96.90%`** (`1938/2000`) | `+0.70 pp` (`[+0.00, +1.40]`) | `0.0595` |
| `C0_2520` (`p_orig`) | `2,520` (`420`) | **`96.59%`** (`2434/2520`) | `96.39%` (`2429/2520`) | `-0.20 pp` (`[-0.95, +0.56]`) | `0.6570` |
| `C1_1008` (`1.2 * p_orig`) | `1,008` (`336`) | `96.33%` (`971/1008`) | `96.33%` (`971/1008`) | `+0.00 pp` (`[-1.19, +1.19]`) | `1.0000` |
| `C2_1008` (`max(p, 0.20)`) | `1,008` (`336`) | `96.23%` (`970/1008`) | **`96.92%`** (`977/1008`) | `+0.69 pp` (`[-0.30, +1.69]`) | `0.2478` |
| `C3_2520` (`min(1, p + 0.20)`) | `2,520` (`420`) | **`95.83%`** (`2415/2520`) | `95.28%` (`2401/2520`) | `-0.56 pp` (`[-1.27, +0.12]`) | `0.1843` |
| `C4_1008` (flat `0.20`) | `1,008` (`336`) | `95.14%` (`959/1008`) | **`96.23%`** (`970/1008`) | `+1.09 pp` (`[-0.20, +2.38]`) | `0.1263` |
| `B_adv_1008` (4 behaviors @ `C3`) | `1,008` (`1,008`) | **`92.36%`** (`931/1008`) | `90.08%` (`908/1008`) | **`-2.28 pp`** (`[-3.87, -0.79]`) | **`0.0052`** |
| `C5_stress_1008` *(sep)* (`p+0.2875`) | `1,008` (`336`) | **`97.22%`** (`980/1008`) | `97.12%` (`979/1008`) | `-0.10 pp` (`[-1.09, +0.79]`) | `1.0000` |
| **Overall Predeclared `F_robust`** | `10,080` core | **`0.945000`** | `0.943122` | **`-0.001878`** (`[-0.00699, +0.00212]`) | `P(B>A)=0.1446` |

- **Phase 9.6 Complete Sandbox Parity (`results/phase9_6/sandbox_verification.json`):** **`120 / 120`** battle parity, **`1,989 / 1,989`** decision parity, **`0`** fallbacks/timeouts/exceptions/illegal actions, `24,614` bytes, **`0.606 ms`** steady-state mean latency (`0.905 ms` p95), and **`88.50 ms`** mean true cold-start latency (`5` spawns).

---

## 5. Compatibility Verification & Cumulative Simulation Accounting

- **Organizer Dataset Update Test (`Phase 10.1`):** `100/100` identical complete battle traces (`99/100` public wins, `0` fallbacks) and identical candidate rankings across all `443` eligible species ([`DATASET_COMPATIBILITY.md`](DATASET_COMPATIBILITY.md)).
- **Simplified `team.json` Serialization Test (`Phase 10.2`):** `100/100` identical complete battle traces (`97/100` public wins on seeds `8100000..8100099`, `0` fallbacks, `1,870` damage events, `123` critical hits) comparing `team_info["team"]` vs simplified `team.json`.

| Phase | Actual Battle Invocations | Recorded Cache Hits / Reuse | Notes |
| :--- | :---: | :---: | :--- |
| Phase 3 (`official_simulator`) | — *(unledgered)* | `10,450` SQLite rows | Pre-ledger SQLite cache |
| Phase 4 (`official_simulator`) | `64,499` | — | Persistent ledger |
| Phase 6 (`updated_simulator`) | `4,865` | `4,400` SQLite rows | Integration & V2 baseline |
| Phase 7 (`updated_simulator`) | `35,732` | `992+` | Policy engineering & ablation |
| Phase 8 (`updated_simulator`) | `87,989` | `25,401` | Surrogate GA (`84,577` SQLite rows) |
| Phase 9 (`updated_simulator`) | `31,914` | `2,684` | Large validation & stress suites |
| Phase 9.5 (`updated_simulator` + exp) | `68,026` | `14,874` | Crit shifts, `B1..B10` & Ralts challenger |
| Phase 9.6 (`updated_simulator` + exp) | `29,640` | `59,040` *(resume hits)* | Final Azurill vs Ralts & 120-battle parity |
| Post-Packaging Benchmark (`Phase 10`) | `4,000` | `0` | Fresh `4 × 1,000` uncached benchmark |
| Compatibility Smoke Tests (`10.1` + `10.2`) | `400` | `0` | `200` dataset smoke + `200` serialization test |
| **Ledgered / Recorded Total (Phases 4, 6–10.2)** | **`327,065`** | **`101,999+`** | Strictly separated from SQLite cache hits |
