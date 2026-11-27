# Phase 9.5 Final Submission Recommendation

## Recommended Submission Package

- **Decision:** **Promote `T23_azurill_to_ralts` + Frozen Phase 9 `final_policy.py` (`P2`, `threat_mode="mean"`, `ko_opp_reward=1.80`, `risk_aversion=0.10`, `agg_mix=0.70`)** over the frozen Phase 9 `azurill`-lead team.
- **Final Team File:** [final_team.json](file:///results/phase9_5/final_team.json) (`SHA-256: a14b9bc6ef9c282971a065bded1cb24ef2a260749d74e3635a9f491ba1d53c87`, cost `40/40`, verified legal)
- **Final Policy File:** [final_policy.py](file:///results/phase9_5/final_policy.py) (`SHA-256: ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea`, `24,614` bytes `< 25 KB`, **byte-for-byte identical** to frozen Phase 9 policy)
- **Same-Team Default Reference:** [final_default_team.json](file:///results/phase9_5/final_default_team.json)

### Ordered Team (40 / 40 points)

1. `ralts` (`1` pt): `psychic`, `thunderbolt`, `ice-punch`, `fire-punch` *(replaces `azurill` (`1` pt), which produced `0` KOs across 336 Stage B canonical battles)*
2. `slaking` (`13` pts): `ice-punch`, `earthquake`, `strength`, `brick-break`
3. `weavile` (`9` pts): `ice-punch`, `brick-break`, `night-slash`, `iron-tail`
4. `marill` (`2` pts): `aqua-jet`, `ice-beam`, `surf`, `brick-break`
5. `kadabra` (`6` pts): `psychic`, `energy-ball`, `signal-beam`, `shadow-ball`
6. `heracross` (`9` pts): `megahorn`, `brick-break`, `stone-edge`, `earthquake`

## Head-to-Head Evidence Summary (Validation + Untouched Final Holdout)

| Metric | Frozen Phase 9 (`azurill`) | Promoted (`ralts`) | Delta (`ralts - azurill`) |
| :--- | :--- | :--- | :--- |
| **Independent Validation `F_robust`** | `0.92598` | **`0.94136`** | **`+0.01538`** |
| **Untouched Holdout `F_robust` (Primary)** | `0.93766` | **`0.94195`** | **`+0.00429`** |
| **Untouched Holdout `F_uniform_plausible`** | `0.93905` | **`0.94235`** | **`+0.00330`** |
| **Untouched Holdout `F_nominal_only`** | `0.92781` | **`0.93849`** | **`+0.01068`** |
| **Untouched Holdout `F_additive_heavy`** | `0.93702` | **`0.94144`** | **`+0.00442`** |
| **Official Fair Public (n=1,000, untouched)** | `959/1000` (`95.90%`, CI `[94.49%, 96.96%]`) | **`965/1000` (`96.50%`, CI `[95.17%, 97.47%]`)** | **`+0.60 pp`** |
| **Exp Public `C3` (`p+0.20`, n=200)** | `187/200` (`93.50%`) | **`194/200` (`97.00%`)** | **`+3.50 pp`** |
| **Holdout Canonical `C0` (n=504, 84 rosters)** | `95.44%` (Worst roster `50.00%`) | **`95.83%` (Worst roster `66.67%`)** | **`+0.39 pp` (`+16.67 pp` worst)** |
| **Holdout Canonical `C3` (`p+0.20`, n=504)** | `97.62%` (Worst `66.67%`) | `97.02%` (Worst `66.67%`) | `-0.60 pp` |
| **Holdout `B3_crit_aware @ C3` (n=168)** | `88.10%` | **`90.48%`** | **`+2.38 pp`** |
| **Holdout `B8_bounded_two_ply @ C3` (n=168)** | `92.26%` | `91.67%` | `-0.59 pp` |
| **Holdout `B6_defensive_switch @ C3` (n=168)** | `95.83%` | `90.48%` | `-5.35 pp` |
| **100-Battle 34/33/33 `P(custom > P0)`** | `99.99%` (`P0 = 81.37%`, raw `96.30%`) | **`99.86%` (`P0 = 84.52%`, raw `96.48%`)** | **`+0.18 pp` raw; effective `1.0612x` with 10% bonus** |
| **Live Subprocess Sandbox (n=300)** | — *(baseline frozen)* | **`290/300` (`96.67%`, 0 fallbacks, 323/323 parity, mean `0.526 ms`)** | Verified cleanly |

## Custom Policy Recommendation

- **Keep [final_policy.py](file:///results/phase9_5/final_policy.py) enabled:** On the exact promoted `ralts` team across untouched holdout seeds, the custom policy beats `P0` by **`+9.70 pp`** on fair public (`96.50%` vs `86.80%`), **`+11.71 pp`** on `C0` canonical (`95.83%` vs `84.13%`), and **`+14.48 pp`** on `C3` canonical (`97.02%` vs `82.54%`), outperforming `P0` in **`99.86%`** of 100-battle 34/33/33 tournament resamples.
- All policy variants that added crit-aware adjustments (`P_B..P_H`) scored worse than `P_A_frozen_p9` on independent Stage D validation (`0.9111–0.9172` vs `0.9260`), confirming that modifying the battle policy risks overfitting while retaining `final_policy.py` preserves reliability and beats `P0` decisively.
