# Research Methodology (Phases 1 through 10.2)

This document traces the complete engineering progression, modeling decisions, unsuccessful experiments, and methodological corrections behind our **Cynthia's Gauntlet** submission ([`../team.json`](../team.json) + [`../policy.py`](../policy.py)).

---

## 1. Engine Discovery & Mechanics Foundations (Phases 1–2)

Inspection of the organizer's initial public simulator (`official_simulator/` SHA-256 `f9153bec...`, later superseded by `updated_simulator/` SHA-256 `5ac5d8e1...`) established the ground-truth ruleset:

- **Static Gen 4 Battle Environment:** Level 50 stats, neutral Hardy nature, 31 IVs, 0 EVs, **no abilities, no held items, no weather, and no secondary status/stat-stage move handlers** (`201` supported physical/special damaging moves out of `467` total; `266` unsupported moves). Notably, Pokémon whose high stats are checked by abilities in mainline games (`Slaking` lacking *Truant*, `13` pts) retain every turn.
- **Turn Order & Default Baseline Weakness:** `team[0]` always leads. The default baseline `P0` policy never switches voluntarily and evaluates moves purely by `power × accuracy × STAB × type_effectiveness`, ignoring offensive/defensive stats, physical/special split, KO probability, priority, and drain/recoil.
- **Analytical Screening (Phase 2):** Ranked all `443` team-eligible species and legal movesets, producing an initial 40-point team (`72.80%` public win rate on `official_simulator`).

---

## 2. Evolutionary Team Search on the Original Simulator (Phase 3)

On `official_simulator/`, we built a multiprocessing GA (`180` population × `17` generations + `5,817`-candidate local neighborhood search + exhaustive `720`-permutation order optimization) under `P0`:
- Proved lead ordering (`team[0]`) alone shifted public win rate by `+10.6 pp` (`84.45%` vs `73.80%` on identical species/movesets).
- Reached **`91.47%` (`9,147/10,000`)** on untouched public holdout seeds (`results/phase3/champion.json`).

---

## 3. Canonical Opponent Bank Construction & Methodology Correction (Phase 4)

Because the public practice team is only one fixed 6-Pokémon lineup, we constructed an independent synthetic research benchmark enumerating all $\binom{9}{6} = 84$ six-species rosters drawn from Cynthia's canonical Gen 4 species (`garchomp`, `spiritomb`, `lucario`, `milotic`, `roserade`, `gastrodon`, `togekiss`, `glaceon`, `porygon-z`).

- **Methodological Correction (Factor-Pairing Confound):** In early Phase 4 development, opponent moveset family, behavior, and roster axes were inadvertently coupled to modulo-indexed seed patterns rather than decoupled independently. We detected and documented the confound, separated seed axes cleanly via per-axis HMAC/deterministic RNG (`_axis_rng`), and built an observation-only policy prototype (`V2`).

---

## 4. Updated Simulator Transition & Battle Policy Engineering (Phases 6–7)

When the organizer released `updated_simulator/` (`5ac5d8e1...`)—introducing stronger tactical AI (`ai_core.py`, `ai_search.py`), five opponent personalities, a `"policy"` redirect boss mode, and an AST + subprocess sandbox validator (`< 25 KB` recommended standalone code)—Phase 3 teams dropped to `21%–53%` under `P0`.

In **Phase 7**, we engineered a calibrated Gen 4 decision suite constrained strictly to public `Battle.observation("a")` fields:
1. **`ExactDamageModel`** (`src/phase7_damage_model.py`): Exact integer-floored 16-roll Gen 4 calculator matching `damage.py` bit-for-bit across `570` test matchups (including burn halving, crit stage-ignoring, multi-hit `(2: 3/8, 3: 3/8, 4: 1/8, 5: 1/8)`, fixed damage, and 30% OHKO checks).
2. **`CalibratedOpponentModel`** (`src/phase7_opponent_model.py`): Maintains $K=12$ plausible 4-move hypotheses per canonical species and eliminates inconsistent hypotheses from `obs["opponent_active"]["known_moves"]` while blending aggressive and safety-oriented action probabilities.
3. **Competing Policy Families (`P2–P6`) & Why Lookahead/Switching Lost:** We implemented and compared `P2` (calibrated damage-aware greedy), `P3` (voluntary tactical switching), `P4` (1-turn CVaR Expectimax), `P5` (bounded 2-ply beam search), and `P6` (adaptive hybrid lookahead). Both voluntary switching (`P3`) and multi-ply lookahead (`P4–P6`) underperformed `P2`: switching surrendered free momentum against high-tempo cores, and 2-ply search amplified unrevealed-moveset uncertainty. `P2_mean_threat` won independent holdout (`73.59%` canonical macro across 4 core teams vs `71.43%` organizer reference and `55.73%` `P0`) and compressed into `24,614` bytes via stdlib `zlib` + `base85`.

*(Clarification: reinforcement learning, neural networks, and MCTS were never used.)*

---

## 5. Surrogate-Assisted Evolutionary Co-Optimization (Phase 8)

We paired `P2` with a surrogate-assisted genetic algorithm exploring **`5,054` legal 40-point teams** across 10 structural architectures (`src/phase8_search.py`, `src/phase8_surrogate.py`):
- **Accounting / Bug Fix (1-HP Healing Inflation):** Early Phase 8 screening initially inflated `Shedinja` because `expected_heal / own_hp` exceeded `1.0`; clamping fractional healing to `<= 1.0` removed the distortion cleanly.
- **Grouped-CV Online Surrogates:** Trained `Ridge` (14 engineered features) and `GradientBoostingRegressor` models every 2 generations using strict `GroupKFold` grouped by sorted 6-species roster so surrogate accuracy measured genuine cross-roster generalization (up to `rho = 0.8791` GBR and `0.8158` Ridge vs `0.52` unlearned baseline heuristic).
- **Multi-Fidelity Pipeline:** `5,016` surrogate screens (`60%` top-predicted / `20%` high-uncertainty / `20%` random) -> `884` Stage-B 21-roster evaluations -> `212` Stage-C full 84-roster elites -> co-adapted `P2` calibration (`agg_mix = 0.70`, `ko_opp_reward = 1.80`, `risk_aversion = 0.10`).
- **Discovered Champion:** `azurill | slaking | weavile | marill | kadabra | heracross` (`40/40`) lifted canonical holdout win rate to **`96.03%`** (`1,936/2,016`) and public holdout to **`96.50%`** (`193/200`).

---

## 6. Independent Audits, Crit Shifts & Finalist Selection (Phases 9–9.6)

- **Phase 9 (`31,914` battles):** Audited the Phase 8 champion on fresh `8,400` canonical (`96.68%`, worst roster `85.0%`), `2,000` public (`96.20%`), `1,500` personality (`96.60%`), and `2,400` adversarial (`88.0%–96.33%`) runs. Counterfactual tests showed leading with `slaking` (`-94.3` IPW net wins) or `weavile` (`-159.6`) or enabling voluntary switching (`-194.1`) hurt significantly compared to `1`-pt `azurill` acting as sacrificial tempo pivot. An initial `ralts` lead looked better on dev (`0.964` vs `0.949`) but lost on fresh validation (`0.945` vs `0.955`).
- **Phase 9.5 (`68,026` battles):** Organizer clarifications confirmed Cynthia's final pool is strictly the nine canonical species (Giratina excluded), private cases apply an additive/around-`0.2` symmetric critical-hit shift, and extra behaviors appear. Hosted `POST /api/battle` matched local `updated_simulator/` across 3 seeds (`[11, 42, 107]`); synthetic `C0..C5` crit sweeps and `B1..B10` behaviors revealed that crit-retrained policies (`P_C..P_E`) regressed (`0.764–0.916` vs `0.926` frozen `P2`). A revised `ralts` lead (`psychic/thunderbolt/ice-punch/fire-punch`) posted a small holdout lead (`F_robust 0.94195` vs `0.93766`), requiring a decisive paired trial.
  *(Accounting transparency: Phase 9.5 sampled turn-decision parity on 20/300 sandbox battles = `323/323` turns; Phase 9.6 removed sampling with `100%` `120/120` & `1,989/1,989` parity coverage.)*
- **Phase 9.6 Predeclared Selection (`29,640` battles):** In a fresh paired cluster-bootstrapped test between Finalist A (`azurill`) and Finalist B (`ralts`) using identical frozen `policy.py`, Ralts edged public (`+0.70 pp`, `96.90%` vs `96.20%`, $p=0.0595$) and some high-crit slices, whereas Azurill won `C0` (`96.59%` vs `96.39%`), `C3` (`95.83%` vs `95.28%`), and significantly dominated adversarial switching/lookahead opponents (`92.36%` vs `90.08%`, McNemar $p=0.00515$; `B6_defensive_switch +5.56 pp`, $p=0.00131$) with wider bonus over `P0` (`+10.00–13.57 pp`). Overall $\Delta F_{\text{robust}} = -0.00188$ (95% CI `[-0.00699, +0.00212]`) failed the predeclared promotion gate, so **Azurill was retained**.

---

## 7. Packaging, Post-Benchmark, Dataset & Serialization Audits (Phases 10–10.2)

- **Phase 10 Final Benchmark (`4,000` fresh common seeds `7000000..7000999`):** Verified `96.40%` public (`+12.20 pp` over same-team `P0`'s `84.20%`, exact McNemar $p = 7.70 \times 10^{-21}$), `96.80%` canonical nominal `C0`, and `95.80%` additive crit `C3` with `0` fallbacks.
- **Phase 10.1 Dataset Update Verification:** Confirmed the organizer's pre-filtered `learnsets.csv` (`29,451 -> 10,001` rows) removed `19,450` unsupported move rows only—`0` supported move changes, `0` search-space changes (`443` species, `3,746,377` 4-move combos), `24/24` champion legality, and `100/100` identical battle traces ([`DATASET_COMPATIBILITY.md`](DATASET_COMPATIBILITY.md)).
- **Phase 10.2 Simplified `team.json` Audit:** Separated metadata wrapper [`../team_info.json`](../team_info.json) (`83e2c172...`) from bare official 6-element list [`../team.json`](../team.json) (`d3ee7023...`), confirming official `engine.runner.parse_team` + `validate_team` compatibility (`6/6`, cost `40/40`) and `100/100` exact battle trace identity (`200` paired invocations).

---

## 8. Scope & Uncertainty Disclosure

- **Exact private tournament mechanics remain undisclosed:** Exact crit formulas, high-crit interactions, and private Cynthia AI configurations are unknown; our synthetic `C1..C5` and `B1..B10` suites are independently constructed stress environments—never recovered hidden tournament variants.
- **Hosted server:** Live API traces matched `updated_simulator/` across 3 tested seeds; full server source cannot be verified from client observation alone.
