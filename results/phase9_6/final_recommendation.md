# Phase 9.6 Final Champion Recommendation

## Final Selection Decision

- **Selected Champion:** **Finalist A — Frozen Phase 9 Champion (`azurill` lead)** ([final_team.json](file:///results/phase9_6/final_team.json), `SHA-256: 83e2c172f130ad37d6c7bad0c9618d4a4c8a40ad22a68e2fdd76dcd2c5cf197c`, cost `40/40`, verified legal).
- **Custom Battle Policy:** **Frozen Phase 9 Policy** ([final_policy.py](file:///results/phase9_6/final_policy.py), `SHA-256: ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea`, `24,614` bytes `< 25 KB`, **byte-for-byte identical** to Phase 9).
- **Decision Basis:** On our fresh `29,640`-invocation Phase 9.6 paired head-to-head experiment (`11,088` paired Task 2+C5 battles per finalist + `2,680` paired `P0` baseline checks per finalist + `120` complete-parity sandbox battles), **Finalist B (`ralts`) failed the predeclared robustness promotion gate**:
  - $\Delta F_{\text{robust}} = F_{\text{robust}}(B) - F_{\text{robust}}(A) = -0.00188$ (95% simultaneous paired bootstrap CI `[-0.00699, +0.00212]`, `P(F_robust(B) > F_robust(A)) = 0.1446`), favoring **Azurill** (`0.94500` vs `0.94312`) across **all 4** predeclared weighting schemes (`F_robust`, `F_uniform_plausible`, `F_nominal_only`, `F_additive_heavy`).
  - While Ralts edged Azurill by `+0.70 pp` on fair public (`96.90%` vs `96.20%`, McNemar exact $p = 0.0595$), Azurill led on `C0` (`96.59%` vs `96.39%`), `C3` (`95.83%` vs `95.28%`), `C5` extreme stress (`97.22%` vs `97.12%`), and significantly dominated adversarial opponents (`B_adv_1008`: **`92.36%` vs `90.08%`**, $-2.28\text{ pp}$, McNemar exact $p = 0.00515$), driven specifically by defensive switchers (`B6`: `93.65%` vs `88.10%`, $p = 0.00131$) and 2-ply lookahead bots (`B8`: `90.87%` vs `87.30%`, $p = 0.04904$).
  - Additionally, Azurill carries a substantially wider custom-over-baseline margin vs `P0` (`+10.00 pp` public, `+10.71 pp` `C0`, `+13.57 pp` `C3` vs Ralts `+7.20 pp`, `+8.69 pp`, `+8.09 pp`).

## Selected Ordered Team (40 / 40 points)

1. `azurill` (`1` pt): `body-slam`, `surf`, `ice-beam`, `iron-tail`
2. `slaking` (`13` pts): `ice-punch`, `earthquake`, `strength`, `brick-break`
3. `weavile` (`9` pts): `ice-punch`, `brick-break`, `night-slash`, `iron-tail`
4. `marill` (`2` pts): `aqua-jet`, `ice-beam`, `surf`, `brick-break`
5. `kadabra` (`6` pts): `psychic`, `energy-ball`, `signal-beam`, `shadow-ball`
6. `heracross` (`9` pts): `megahorn`, `brick-break`, `stone-edge`, `earthquake`

## Final Verification Snapshot

- **Complete Sandbox Parity (`120` live subprocess battles):** **`120/120` battle parity**, **`1,989/1,989` (100%) turn-level parity**, **`0` illegal actions / timeouts / exceptions / fallbacks**, true cold-start mean **`88.50 ms`** (`5` fresh spawns: `79.89–94.05 ms`), steady-state mean **`0.606 ms`** (`p95 = 0.905 ms`, `max = 73.058 ms`), and clean isolated directory `engine.policy --check` exit `0`.
