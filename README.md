<div align="center">

<img src="./GALAXY_DESTROYERS.png" alt="Galaxy Destroyers Logo" width="280" />

# GALAXY DESTROYERS

### Surrogate-Assisted Evolutionary Optimization & Robust Pokémon Battle AI

**Cynthia's Gauntlet 2026** · **Custodia × WiTS, IIT Madras**

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![Generation IV](https://img.shields.io/badge/Generation-IV-5C6BC0?style=flat-square)
![Team Budget 40/40](https://img.shields.io/badge/Team%20Budget-40%2F40-2E7D32?style=flat-square)
![Local Public Win Rate 96.40%](https://img.shields.io/badge/Local%20Public%20Win%20Rate-96.40%25-1565C0?style=flat-square)
![Local Canonical Win Rate 96.80%](https://img.shields.io/badge/Local%20Canonical%20Win%20Rate-96.80%25-00838F?style=flat-square)

*Note: Reported win rates reflect controlled local benchmark evaluations (`1,000` common seeds per arm), not actual hidden tournament results.*

</div>

---

## Official Tournament Submission Files

| Role | File | Notes |
| :--- | :--- | :--- |
| **Official Team** | **[`team.json`](team.json)** | **Submit / evaluate this file.** Official 6-element JSON list (`SHA-256: d3ee7023ca0a28a41d2d45f69913ef3c1f638c331fef16f96c7d27de734845b6`, budget **40 / 40**). |
| **Official Battle Policy** | **[`policy.py`](policy.py)** | **Submit / evaluate this file.** Standalone pure-stdlib policy (`24,614` bytes, `SHA-256: ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea`). |
| Supplementary Metadata | [`team_info.json`](team_info.json) | Preserved Phase 9–10 champion metadata wrapper (`83e2c172...`, parameters & dev metrics). **Not a separate team**; verified 100/100 battle-trace equivalent to `team.json`. |

> **Important Distinction:** `policy.py` runs exclusively on the Python standard library (`base64`, `math`, `zlib`) inside the tournament sandbox with **zero external machine learning dependencies**. The modules under [`src/`](src/) implement the offline research pipeline used to discover `team.json` and export `policy.py`.

---

## Quick Start (Organizer Evaluation)

1. **Hosted Simulator UI:** Upload or paste [`team.json`](team.json) and [`policy.py`](policy.py) at **https://cynthias-gauntlet.onrender.com/**.
2. **Local Official Simulator Verification** (with your local copy of `updated_simulator/`):
   ```bash
   # Verify artifact hashes, schema equivalence, team legality (40/40), AST sandbox check, and 10 public battles
   python scripts/validate_submission.py --sim-dir /path/to/updated_simulator --smoke-battles 10

   # Run the official simulator policy checker directly
   PYTHONPATH=/path/to/updated_simulator python -m engine.policy --check policy.py
   ```
   See [`docs/SUBMISSION_GUIDE.md`](docs/SUBMISSION_GUIDE.md) for a 1-page evaluation walkthrough.

---

## 1. Hackathon Objective & Constraints

Design a legal 6-Pokémon Gen 4 team ($\le 40$ points) and standalone battle policy maximizing tournament win rate against configurable Cynthia teams drawn from her nine canonical species (`garchomp`, `spiritomb`, `lucario`, `milotic`, `roserade`, `gastrodon`, `togekiss`, `glaceon`, `porygon-z`):

- **Roster & Move Rules:** Six unique Gen 1–4 default non-legendary/non-mythical Pokémon (`443` eligible species), four distinct Gen 4 engine-supported moves per Pokémon (`201` supported damaging moves out of `467` total), normalized Level 50 stats (Hardy nature, 31 IVs, 0 EVs, no abilities/items/weather, 200-turn player-loss limit).
- **Sandbox Constraints:** `policy.py` must pass strict AST scanning, depend only on allowed `Battle.observation("a")` fields, fit cleanly within sandbox size/runtime limits (`< 1s/turn`), and emit zero fallbacks.

---

## 2. Final Team ([`team.json`](team.json), 40 / 40 Points)

| Slot | Pokémon | Cost | Exact 4 Moveset | Tactical Role |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **Azurill** | `1` | `body-slam`, `surf`, `ice-beam`, `iron-tail` | Tempo sacrificial pivot: absorbs lead pressure so carries enter cleanly at 100% HP (`0` early Slaking faints). |
| **2** | **Slaking** | `13` | `ice-punch`, `earthquake`, `strength`, `brick-break` | Core wallbreaker (`Rank #1` analytical offense): un-throttled without Gen 4 *Truant*, paired with 225 Lv.50 HP. |
| **3** | **Weavile** | `9` | `ice-punch`, `brick-break`, `night-slash`, `iron-tail` | High-speed cleaner (`100%` speed win rate vs canonical 9) threatening Garchomp, Togekiss, Roserade, Spiritomb. |
| **4** | **Marill** | `2` | `aqua-jet`, `ice-beam`, `surf`, `brick-break` | Budget priority (`aqua-jet`) finisher & secondary Water/Ice/Fighting check freeing budget for triple carries. |
| **5** | **Kadabra** | `6` | `psychic`, `energy-ball`, `signal-beam`, `shadow-ball` | Fast special sweeper punching through Roserade, Gastrodon, Milotic, Spiritomb, and Lucario. |
| **6** | **Heracross** | `9` | `megahorn`, `brick-break`, `stone-edge`, `earthquake` | Physical coverage closer covering Spiritomb, Milotic, Gastrodon, Glaceon, Porygon-Z, Togekiss, and Lucario. |

---

## 3. Custom Battle Policy ([`policy.py`](policy.py))

`policy.py` packages our selected **`P2` Calibrated Damage-Aware Greedy** controller (`agg_mix=0.70`, `ko_opp_reward=1.80`, `risk_aversion=0.10`) alongside compressed (`zlib` + `base85`) Gen 4 species/move/type tables (`24,614` bytes total):
- Replicates exact Gen 4 16-roll damage distributions, burn halving, stage-ignoring crits, multi-hit distributions, fixed damage, and OHKO probabilities from public stats (`ExactDamageModel`).
- Filters candidate opponent move hypotheses deterministically against `obs["opponent_active"]["known_moves"]` (`CalibratedOpponentModel`) and scores legal actions by survival-to-act probability $p_{\text{exec}}$, capped HP damage, KO reward, avoided retaliation HP, priority, drain/recoil, and forced-replacement survival.
- **Why simpler calibrated greedy beat deeper search:** Bounded 1-turn CVaR Expectimax (`P4`), 2-ply Beam Search (`P5`), Adaptive Hybrid Lookahead (`P6`), and voluntary tactical switching (`P3`) were all implemented and benchmarked, but consistently *lost* win rate on high-tempo cores (voluntary switching `-14.2 pp` in Phase 9.5 screening and `-194.1` IPW net wins in Phase 9 counterfactuals) due to surrendered initiative and rollout error compounding.

---

## 4. Research Contributions

```
  443 Eligible Species ──▶ Exact Gen 4 Screening & Analytical Features
                                    │
         Online Surrogates ◀────────┼──── Evolutionary Search (5,054 Teams)
     (Ridge-14 + GBR, GroupKFold)   │
                                    ▼
  Multi-Fidelity Simulation (21 -> 84 Rosters + Policy Co-Adaptation)
                                    │
                                    ▼
  Independent Validation, Crit/Behavior Stress & Paired Azurill vs Ralts Audit
```

Specifically, our optimization pipeline implements and connects:
1. **Constrained Combinatorial & Analytical Screening (`src/data_loader.py`, `src/matchup.py`, `src/canonical_intelligence.py`):** Exact search-space construction across `443` eligible species (`3,746,377` legal 4-move combinations) and exact expected-damage/KO probability profiling (`ExactDamageModel`).
2. **Bayesian-Inspired Opponent Filtering (`src/phase7_opponent_model.py`):** Dynamic $K=12$ plausible moveset hypothesis elimination conditioned on observed opponent moves.
3. **Genetic Algorithms, Evolutionary Search & Local Search (`src/evolutionary_search.py`, `src/phase8_search.py`):** Ordered team evolution with swap/moveset mutations, lead-order sweeps (`720` permutations), and structural architecture exploration (`10` team templates).
4. **Surrogate Modeling (`Ridge` & `GradientBoostingRegressor`, `src/phase8_surrogate.py`):** Online `GroupKFold`-validated surrogates (grouped strictly by sorted 6-species roster, reaching Spearman $\rho = 0.8791$ for GBR and $0.8158$ for Ridge vs $0.52$ baseline heuristic) driving multi-fidelity screening (`5,016` predicted -> `884` Stage-B 21-roster -> `212` Stage-C 84-roster elites).
5. **Adversarial & Distribution-Shift Validation (`src/phase9_runner.py`, `src/phase9_5_crit_engine.py`, `src/phase9_6_run.py`):** Disjoint-seed canonical sweeps across all $\binom{9}{6} = 84$ rosters, hypothetical symmetric critical-hit shifts (`C0..C5`), adversarial AI personalities (`B1..B10`), cluster-bootstrapped finalist comparisons, and `100%`-coverage subprocess sandbox verification.

*(Integrity Note: We did **not** implement reinforcement learning, neural networks, or Monte Carlo Tree Search. Synthetic critical-hit shifts and adversarial opponent suites are independent stress models, not accessed private tournament files.)*

---

## 5. Headline Experimental Results

![Historical Progression](plots/historical_progression.png)

### Final Post-Packaging Local Benchmark (`1,000` Fresh Common Seeds per Arm, `0` Fallbacks)

| Benchmark Evaluation Arm | Wins / Battles | Win Rate (Wilson 95% CI) | Comparison / Notes |
| :--- | :---: | :---: | :--- |
| **Public Cynthia + Custom `policy.py`** | `964 / 1,000` | **`96.40%`** `[95.06%, 97.39%]` | **`+12.20 pp`** vs Default `P0` (`95% CI [+9.70, +14.70]`, exact McNemar $p = 7.70 \times 10^{-21}$) |
| **Public Cynthia + Default `P0` Policy** | `842 / 1,000` | `84.20%` `[81.81%, 86.33%]` | Same team, official default baseline |
| **Canonical Balanced 9-Species (`C0`)** | `968 / 1,000` | **`96.80%`** `[95.52%, 97.72%]` | Macro `96.83%`, Q10 `91.67%`, Worst roster `83.33%` |
| **Hypothetical Additive `+0.20` Crit (`C3`)** | `958 / 1,000` | **`95.80%`** `[94.37%, 96.88%]` | `-1.00 pp` vs `C0` ($p = 0.2604$) |

### Earlier Large-Scale Validation, Sandbox & Compatibility Highlights

- **Phase 9 Independent Validation:** **`96.68%`** (`8,121/8,400` across all 84 canonical rosters, worst roster `85.00%`); **`96.20%`** (`1,924/2,000`) on untouched fair public seeds.
- **Phase 9.6 Paired Champion Selection (`Azurill` vs `Ralts`, `29,640` battles):** `Azurill` led robust objective `F_robust` (`0.945000` vs `0.943122`, CI `[-0.00699, +0.00212]`) and outperformed `Ralts` on combined adversarial behaviors (`92.36%` vs `90.08%`, $p = 0.00515$); overall difference was statistically inconclusive, triggering predeclared retention of `Azurill`.
- **Phase 9.6 Complete Sandbox Parity:** **`120/120`** battle parity & **`1,989/1,989`** decision parity (`0` fallbacks/timeouts/illegal actions, **`0.606 ms`** steady-state mean latency, **`88.50 ms`** cold start).
- **Updated Filtered `learnsets.csv` & Simplified `team.json` Audits:** `19,450` removed rows in the organizer's updated `learnsets.csv` were exclusively unsupported moves (`0` supported changes, `443` eligible species unchanged); both compatibility smoke tests yielded **`100/100`** identical battle traces (`99/100` wins for dataset check; `97/100` wins for `team.json` vs `team_info["team"]` check).

| | |
| :---: | :---: |
| ![Evolution & Surrogate](plots/evolution_and_surrogate.png) | ![Crit & Adversarial](plots/crit_and_adversarial.png) |
| ![Azurill vs Ralts & Bonus](plots/azurill_vs_ralts_and_bonus.png) | ![Canonical Roster Distribution](plots/canonical_roster_dist.png) |

---

## 6. Repository Navigation & Reproduction

- [`docs/SUBMISSION_GUIDE.md`](docs/SUBMISSION_GUIDE.md) — Organizer quick-evaluation guide.
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — Full Phases 1–10.2 narrative, rejected approaches, and fixes.
- [`docs/EXPERIMENTAL_RESULTS.md`](docs/EXPERIMENTAL_RESULTS.md) — Complete cross-phase metrics & cumulative invocation ledger (`327,065` actual battles vs `101,999+` cache hits).
- [`docs/DATASET_COMPATIBILITY.md`](docs/DATASET_COMPATIBILITY.md) — Updated `learnsets.csv` & simplified `team.json` audit proofs.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — Dependency installation, external simulator setup, and command reference.

```bash
pip install -r requirements.txt
python scripts/validate_submission.py --sim-dir /path/to/updated_simulator --smoke-battles 10
python scripts/generate_plots.py
```

---

## 7. Limitations

- All public/canonical benchmarks reflect locally reconstructed `official_simulator/` / `updated_simulator/` environments and synthetic stress suites; **hidden private tournament variants and hidden seeds were never accessed**, so public/synthetic metrics do not guarantee private tournament ranking.
- Exact hosted server source for https://cynthias-gauntlet.onrender.com/ could not be inspected (matched local `updated_simulator` on `3/3` tested seeds).
- Large historical raw SQLite caches (`>100 MB`) and external organizer simulator bundles are intentionally omitted; Phases 2–4 additionally depend on supplying the older baseline `official_simulator/`.

---

## 8. Credits & Acknowledgements

### Team Information

**Team Name:** Galaxy Destroyers

**Institution:** Indian Institute of Technology Madras (IIT Madras)

**Team Members:**

| Name | Student ID |
| :--- | :--- |
| Suraj Kumar Singh | `25F2003704` |
| Abhay Singh | `25F2007362` |
| Saurabh Kumar | `25F2007534` |

### Competition, Data & Open-Source Credits

- **Organizers & Simulator Authors:** **Cynthia's Gauntlet** hackathon organizers (**Custodia × WiTS**, IIT Madras) and the official simulator and dataset developers.
- **Dataset Sources:** PokeAPI (`data/v2/csv`, BSD-3-Clause license; `Pokémon` and character names are trademarks of Nintendo) reverted to Generation 4 mechanics via organizer-supplied `cynthia_data/`.
- **Libraries & Ecosystem:** Python Standard Library, NumPy, SciPy, scikit-learn, Matplotlib.

### AI-Assisted Research & Development Tools

The following tools were used strictly as AI-assisted research and software engineering aids (not human team members):

- **ChatGPT (OpenAI):** Research planning, optimization strategy discussions, mathematical modelling guidance, experimental design, statistical interpretation, research report reviews, coding-agent prompt development and documentation guidance.
- **OpenAI Codex:** Code implementation, debugging and research infrastructure assistance.
- **Google Antigravity:** Code implementation, experimental automation, simulation execution, statistical verification, reproducibility checks and final submission packaging assistance.
