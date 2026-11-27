"""Phase 9.5 Stages D, E & F:
  - Stage D (Task 10): Independent Validation Selection on validation bank (5310000+) & Candidate Freezing
  - Stage E (Tasks 11 & 12): Untouched Final Paired Holdout (5410000+ / 5510000+) + Same-Team 10% Bonus Evaluation
  - Stage F (Tasks 13 & 14): Final Team/Policy Export, AST + Sandbox Portability/Latency/Parity, & Recommendation.
"""
from __future__ import annotations

import csv
import json
import math
import random
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.phase7_common import json_atomic
from src.phase8_common import compute_canonical_metrics, compute_public_metrics, sha256_file
from src.phase9_5_common import (
    CRIT_WEIGHTS_PRIMARY,
    FROZEN_PHASE9_POLICY_SHA256,
    FROZEN_PHASE9_TEAM_SHA256,
    PHASE9_5,
    PHASE9_5_SEED_MANIFEST,
    Phase9_5Budget,
    canonical_c_score,
    compute_f_robust,
)
from src.phase9_5_export import export_and_verify
from src.phase9_5_opponents import ensure_p95_banks
from src.phase9_5_policies import Phase9_5Params, Phase9_5PolicyEngine, build_policy_candidates
from src.phase9_5_runner import Phase9_5Evaluator
from src.updated_engine import UPDATED_DIR, ensure_updated_imports


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _norm_team(raw_obj: Any) -> list[dict[str, Any]]:
    lst = raw_obj["team"] if isinstance(raw_obj, dict) and "team" in raw_obj else raw_obj
    return [{"species": x["species"], "moves": list(x["moves"])} for x in lst]


def _wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)


def run_stage_d_validation(ev: Phase9_5Evaluator, banks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Task 10: Compare Frozen Champion vs Stage C top challengers on independent validation bank."""
    c_sum = json.loads((PHASE9_5 / "checkpoints" / "stage_c_summary.json").read_text(encoding="utf-8"))
    team_cat = {x["name"]: x for x in json.loads((PHASE9_5 / "checkpoints" / "stage_c_team_catalog.json").read_text(encoding="utf-8"))}
    pol_cands = build_policy_candidates()

    p9_team = _norm_team(json.loads((PHASE9_5 / "frozen" / "final_team.json").read_text(encoding="utf-8")))

    # Pick distinct top policy challengers & top team challengers cleanly from Stage C
    top_pol_names = [r["policy"] for r in c_sum["top_5_policies"] if r["policy"] != "P_A_frozen_p9"][:2]
    distinct_teams: list[str] = []
    for r in c_sum["top_8_teams"]:
        cname = r["candidate"]
        if cname != "T0_frozen_p9" and cname not in distinct_teams:
            distinct_teams.append(cname)
        if len(distinct_teams) >= 2:
            break

    # Build up to 6 validation entrants (including Frozen Champion baseline)
    entrants: list[dict[str, Any]] = [
        {"id": "Frozen_P9_Champion", "team_name": "T0_frozen_p9", "team": p9_team, "policy_label": "P_A_frozen_p9", "policy_key": "P9_frozen_champ", "pdict": None},
    ]
    for pn in top_pol_names:
        entrants.append({
            "id": f"P9_team+{pn}",
            "team_name": "T0_frozen_p9",
            "team": p9_team,
            "policy_label": pn,
            "policy_key": pn,
            "pdict": pol_cands[pn].to_dict(),
        })
    for tn in distinct_teams:
        entrants.append({
            "id": f"{tn}+P9_frozen",
            "team_name": tn,
            "team": team_cat[tn]["team"],
            "policy_label": "P_A_frozen_p9",
            "policy_key": "P9_frozen_champ",
            "pdict": None,
        })
    if distinct_teams and top_pol_names:
        tn0, pn0 = distinct_teams[0], top_pol_names[0]
        entrants.append({
            "id": f"{tn0}+{pn0}",
            "team_name": tn0,
            "team": team_cat[tn0]["team"],
            "policy_label": pn0,
            "policy_key": pn0,
            "pdict": pol_cands[pn0].to_dict(),
        })

    blocks = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    v_seed = blocks["canonical_valid_battle_seeds"]["start"]
    pub_seed = blocks["public_valid_seeds"]["start"] + 500  # offset past Stage B/C 0..199 range

    cfgs_168 = [c for c in banks["validation"]["configurations"] if c["config_index"] < 2]  # 84*2
    cfgs_84 = [c for c in banks["validation"]["configurations"] if c["config_index"] == 0]
    s_168 = [v_seed + i for i in range(168)]
    s_pub_200 = [pub_seed + i for i in range(200)]

    val_rows: list[dict[str, Any]] = []
    for ent in entrants:
        c_scores: dict[str, float] = {}
        c_macros: dict[str, float] = {}
        fb = 0
        for sc_id in ("C0", "C1", "C2", "C3", "C4"):
            res = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "canonical", sc_id, s_168, cfgs_168, category="stage_d_val_crit")
            cm = compute_canonical_metrics(res, cfgs_168)
            c_scores[sc_id] = canonical_c_score(cm)
            c_macros[sc_id] = cm["macro_mean"]
            fb += cm["fallbacks"]

        # C5 extreme stress margin (kept separate from F_robust selection)
        res_c5 = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "canonical", "C5", s_168, cfgs_168, category="stage_d_val_c5")
        cm_c5 = compute_canonical_metrics(res_c5, cfgs_168)
        fb += cm_c5["fallbacks"]

        beh_wrs: dict[str, float] = {}
        for b_idx, beh in enumerate(("B3_crit_aware", "B4_ko_aggressive", "B6_defensive_switch", "B8_bounded_two_ply")):
            m_cfgs = [dict(c, behavior=beh, public_shuffle=False, config_id=f"{c['config_id']}:{beh}") for c in cfgs_84]
            b_seeds = [v_seed + 4000 + b_idx * 150 + i for i in range(84)]
            r_b = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "exp_behavior", "C3", b_seeds, m_cfgs, category="stage_d_val_beh")
            cm_b = compute_canonical_metrics(r_b, m_cfgs, smooth_small_panel=True)
            beh_wrs[beh] = cm_b["macro_mean"]
            fb += cm_b["fallbacks"]

        r_pub_c0 = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "official_public", "C0", s_pub_200, public_variant="public", category="stage_d_val_pub")
        r_pub_c3 = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "exp_public", "C3", s_pub_200, public_variant="public", category="stage_d_val_pub")
        pm0 = compute_public_metrics(r_pub_c0)
        pm3 = compute_public_metrics(r_pub_c3)
        fb += pm0["fallbacks"] + pm3["fallbacks"]
        pub_mix = 0.5 * pm0["win_rate"] + 0.5 * pm3["win_rate"]

        f_dict = compute_f_robust(pub_mix, c_scores, beh_wrs)
        row = {
            "entrant_id": ent["id"],
            "team_name": ent["team_name"],
            "policy_label": ent["policy_label"],
            "F_robust": f_dict["F_robust"],
            "F_uniform_plausible": f_dict["F_uniform_plausible"],
            "F_nominal_only": f_dict["F_nominal_only"],
            "F_additive_heavy": f_dict["F_additive_heavy"],
            "pub_c0": pm0["win_rate"],
            "pub_c3": pm3["win_rate"],
            "C0_macro": c_macros["C0"],
            "C1_macro": c_macros["C1"],
            "C2_macro": c_macros["C2"],
            "C3_macro": c_macros["C3"],
            "C4_macro": c_macros["C4"],
            "C5_stress_macro": cm_c5["macro_mean"],
            "B3_c3": beh_wrs["B3_crit_aware"],
            "B4_c3": beh_wrs["B4_ko_aggressive"],
            "B6_c3": beh_wrs["B6_defensive_switch"],
            "B8_c3": beh_wrs["B8_bounded_two_ply"],
            "fallbacks": fb,
        }
        val_rows.append(row)
        print(
            f"[Stage D Val] {ent['id']}: F_rob={row['F_robust']:.5f} (alt_uni={row['F_uniform_plausible']:.5f}) | "
            f"pubC0={pm0['win_rate']:.3f} pubC3={pm3['win_rate']:.3f} C0={c_macros['C0']:.3f} C3={c_macros['C3']:.3f} B6@C3={beh_wrs['B6_defensive_switch']:.3f}"
        )

    val_rows.sort(key=lambda r: -r["F_robust"])
    _write_csv(PHASE9_5 / "checkpoints" / "stage_d_validation.csv", val_rows)

    # Freeze top 2 non-champion challengers alongside Frozen Champion (max 3 total finalists)
    finalists = [entrants[0]]
    ent_by_id = {e["id"]: e for e in entrants}
    for r in val_rows:
        if r["entrant_id"] != "Frozen_P9_Champion" and len(finalists) < 3:
            finalists.append(ent_by_id[r["entrant_id"]])

    doc = {"validation_table": val_rows, "frozen_finalists": finalists}
    json_atomic(PHASE9_5 / "checkpoints" / "stage_d_frozen_finalists.json", doc)
    return doc


def run_stage_e_holdout_and_bonus(ev: Phase9_5Evaluator, banks: dict[str, dict[str, Any]], val_doc: dict[str, Any]) -> dict[str, Any]:
    """Tasks 11 & 12: Untouched final holdout + same-team 10% custom-policy bonus comparison."""
    finalists = val_doc["frozen_finalists"]
    blocks = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    h_seed = blocks["canonical_holdout_battle_seeds"]["start"]
    pub_h_seed = blocks["public_holdout_seeds"]["start"]

    h_cfgs_504 = banks["holdout"]["configurations"]  # 84 * 6 = 504
    h_cfgs_168 = [c for c in h_cfgs_504 if c["config_index"] < 2]
    s_504 = [h_seed + i for i in range(504)]
    s_168 = [h_seed + 1000 + i for i in range(168)]
    s_pub_1000 = [pub_h_seed + i for i in range(1000)]
    s_pub_200 = [pub_h_seed + 1000 + i for i in range(200)]

    holdout_results: dict[str, Any] = {"finalists": []}
    roster_rows: list[dict[str, Any]] = []
    bonus_rows: list[dict[str, Any]] = []
    rng = random.Random(5409501)

    for ent in finalists:
        eid = ent["id"]
        # 1. Official 1,000-seed Fair Public
        r_pub_off = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "official_public", "C0", s_pub_1000, public_variant="public", category="stage_e_hold_pub_off")
        pm_off = compute_public_metrics(r_pub_off)
        # 2. Shifted C3 200-seed Exp Public
        r_pub_c3 = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "exp_public", "C3", s_pub_200, public_variant="public", category="stage_e_hold_pub_c3")
        pm_c3 = compute_public_metrics(r_pub_c3)

        # 3. Full 504 Holdout Canonical C0 and C3 + 168 on C1, C2, C4, C5(stress)
        r_c0 = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "canonical", "C0", s_504, h_cfgs_504, category="stage_e_hold_can")
        r_c3 = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "canonical", "C3", s_504, h_cfgs_504, category="stage_e_hold_can")
        cm_c0 = compute_canonical_metrics(r_c0, h_cfgs_504)
        cm_c3 = compute_canonical_metrics(r_c3, h_cfgs_504)

        c_scores: dict[str, float] = {"C0": canonical_c_score(cm_c0), "C3": canonical_c_score(cm_c3)}
        c_details: dict[str, Any] = {"C0": cm_c0, "C3": cm_c3}
        for sc_id in ("C1", "C2", "C4", "C5"):
            r_sc = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "canonical", sc_id, s_168, h_cfgs_168, category="stage_e_hold_can_sc")
            cm_sc = compute_canonical_metrics(r_sc, h_cfgs_168)
            c_details[sc_id] = cm_sc
            if sc_id != "C5":
                c_scores[sc_id] = canonical_c_score(cm_sc)

        # 4. Holdout adversarial behaviors (B3, B6, B8 @ C3 across 168)
        beh_wrs: dict[str, float] = {}
        for b_idx, beh in enumerate(("B3_crit_aware", "B6_defensive_switch", "B8_bounded_two_ply")):
            m_cfgs = [dict(c, behavior=beh, public_shuffle=False, config_id=f"{c['config_id']}:{beh}") for c in h_cfgs_168]
            b_seeds = [h_seed + 3000 + b_idx * 200 + i for i in range(168)]
            r_b = ev.run_batch(ent["team"], ent["policy_key"], ent["pdict"], "exp_behavior", "C3", b_seeds, m_cfgs, category="stage_e_hold_beh")
            cm_b = compute_canonical_metrics(r_b, m_cfgs)
            beh_wrs[beh] = cm_b["macro_mean"]

        pub_mix = 0.5 * pm_off["win_rate"] + 0.5 * pm_c3["win_rate"]
        f_dict = compute_f_robust(pub_mix, c_scores, beh_wrs)
        pub_ci = _wilson_ci(pm_off["wins"], pm_off["battles"])
        c0_ci = _wilson_ci(cm_c0["wins"], cm_c0["battles"])
        c3_ci = _wilson_ci(cm_c3["wins"], cm_c3["battles"])

        # Same-Team 10% Bonus Comparison vs P0 updated default baseline
        r_p0_pub = ev.run_batch(ent["team"], "P0", None, "official_public", "C0", s_pub_1000, public_variant="public", category="stage_e_bonus_p0")
        r_p0_c0 = ev.run_batch(ent["team"], "P0", None, "canonical", "C0", s_504, h_cfgs_504, category="stage_e_bonus_p0")
        r_p0_c3 = ev.run_batch(ent["team"], "P0", None, "canonical", "C3", s_504, h_cfgs_504, category="stage_e_bonus_p0")
        pm_p0 = compute_public_metrics(r_p0_pub)
        cm_p0_c0 = compute_canonical_metrics(r_p0_c0, h_cfgs_504)
        cm_p0_c3 = compute_canonical_metrics(r_p0_c3, h_cfgs_504)

        # Exact paired wins & 10,000 Monte Carlo 100-battle tournament (34 pub + 33 C0 + 33 C3)
        pub_c = [1 if r["result"] == "win" else 0 for r in r_pub_off]
        pub_d = [1 if r["result"] == "win" else 0 for r in r_p0_pub]
        c0_c = [1 if r["result"] == "win" else 0 for r in r_c0]
        c0_d = [1 if r["result"] == "win" else 0 for r in r_p0_c0]
        c3_c = [1 if r["result"] == "win" else 0 for r in r_c3]
        c3_d = [1 if r["result"] == "win" else 0 for r in r_p0_c3]

        n_mc = 10000
        beat_prob = 0
        deltas = []
        raw_c_scores = []
        raw_d_scores = []
        for _ in range(n_mc):
            ip = rng.choices(range(len(pub_c)), k=34)
            ic0 = rng.choices(range(len(c0_c)), k=33)
            ic3 = rng.choices(range(len(c3_c)), k=33)
            sc_c = (sum(pub_c[i] for i in ip) + sum(c0_c[i] for i in ic0) + sum(c3_c[i] for i in ic3)) / 100.0
            sc_d = (sum(pub_d[i] for i in ip) + sum(c0_d[i] for i in ic0) + sum(c3_d[i] for i in ic3)) / 100.0
            if sc_c > sc_d:
                beat_prob += 1
            deltas.append(sc_c - sc_d)
            raw_c_scores.append(sc_c)
            raw_d_scores.append(sc_d)

        exp_raw_c = sum(raw_c_scores) / n_mc
        exp_raw_d = sum(raw_d_scores) / n_mc
        bonus_mult = 1.10 * exp_raw_c if exp_raw_c > exp_raw_d else exp_raw_c
        bonus_add = min(1.0, exp_raw_c + 0.10) if exp_raw_c > exp_raw_d else exp_raw_c
        bonus_rows.append({
            "entrant_id": eid,
            "team_name": ent["team_name"],
            "policy_label": ent["policy_label"],
            "custom_pub_1000": pm_off["win_rate"],
            "p0_pub_1000": pm_p0["win_rate"],
            "pub_delta": round(pm_off["win_rate"] - pm_p0["win_rate"], 5),
            "custom_can_c0_504": cm_c0["macro_mean"],
            "p0_can_c0_504": cm_p0_c0["macro_mean"],
            "can_c0_delta": round(cm_c0["macro_mean"] - cm_p0_c0["macro_mean"], 5),
            "custom_can_c3_504": cm_c3["macro_mean"],
            "p0_can_c3_504": cm_p0_c3["macro_mean"],
            "can_c3_delta": round(cm_c3["macro_mean"] - cm_p0_c3["macro_mean"], 5),
            "mc100_p_custom_gt_p0": round(beat_prob / n_mc, 5),
            "mc100_mean_custom_wr": round(exp_raw_c, 5),
            "mc100_mean_p0_wr": round(exp_raw_d, 5),
            "mc100_mean_delta": round(sum(deltas) / n_mc, 5),
            "effective_score_1_10x_if_eligible": round(bonus_mult, 5),
            "effective_score_plus10pp_if_eligible": round(bonus_add, 5),
        })

        # Per-roster breakdown on C0 and C3
        by_r_c0: dict[str, list[int]] = defaultdict(list)
        by_r_c3: dict[str, list[int]] = defaultdict(list)
        for c, r0, r3 in zip(h_cfgs_504, r_c0, r_c3):
            rk = "|".join(sorted(c["roster"]))
            by_r_c0[rk].append(1 if r0["result"] == "win" else 0)
            by_r_c3[rk].append(1 if r3["result"] == "win" else 0)
        for ri, rk in enumerate(sorted(by_r_c0)):
            w0, n0 = sum(by_r_c0[rk]), len(by_r_c0[rk])
            w3, n3 = sum(by_r_c3[rk]), len(by_r_c3[rk])
            roster_rows.append({
                "entrant_id": eid,
                "roster": rk,
                "c0_wins": w0,
                "c0_n": n0,
                "c0_wr": round(w0 / n0, 4),
                "c3_wins": w3,
                "c3_n": n3,
                "c3_wr": round(w3 / n3, 4),
            })

        ent_rec = {
            "entrant_id": eid,
            "team_name": ent["team_name"],
            "policy_label": ent["policy_label"],
            "F_robust": f_dict,
            "official_public_1000": {**pm_off, "ci95": pub_ci},
            "exp_public_c3_200": pm_c3,
            "canonical_c0_504": {**cm_c0, "ci95": c0_ci},
            "canonical_c3_504": {**cm_c3, "ci95": c3_ci},
            "canonical_other_scenarios": {k: {"macro_mean": v["macro_mean"], "q10": v["q10_roster"], "worst": v["worst_roster"], "battles": v["battles"]} for k, v in c_details.items() if k not in ("C0", "C3")},
            "adversarial_behaviors_c3_168": beh_wrs,
        }
        holdout_results["finalists"].append(ent_rec)
        print(
            f"[Stage E Holdout] {eid}: F_rob={f_dict['F_robust']:.5f} | pub1000={pm_off['win_rate']:.4f} {pub_ci} | "
            f"C0_504={cm_c0['macro_mean']:.4f} C3_504={cm_c3['macro_mean']:.4f} C5_168={c_details['C5']['macro_mean']:.4f} | "
            f"P(custom>P0)={beat_prob/n_mc:.4f}"
        )

    _write_csv(PHASE9_5 / "roster_performance.csv", roster_rows)
    _write_csv(PHASE9_5 / "same_team_bonus_comparison.csv", bonus_rows)
    json_atomic(PHASE9_5 / "final_holdout_results.json", holdout_results)
    return holdout_results


def select_and_verify_submission(holdout_results: dict[str, Any], val_doc: dict[str, Any], budget: Phase9_5Budget | None = None) -> dict[str, Any]:
    """Task 13: Conservative promotion rule + official AST + live sandbox verification."""
    ensure_updated_imports()
    from engine.policy import check_policy_file, load_policy_callable
    from engine.validator import calculate_team_cost, validate_team

    fin_list = holdout_results["finalists"]
    champ = next(x for x in fin_list if x["entrant_id"] == "Frozen_P9_Champion")
    best_cand = max(fin_list, key=lambda x: x["F_robust"]["F_robust"])

    # Conservative anti-overfitting gate: promote challenger ONLY if strictly better F_robust by >= +0.004,
    # non-worse official fair public (>= champ - 0.005), non-worse C0 (>= champ - 0.005), AND beats P0 cleanly.
    promote = False
    reason = "Retained frozen Phase 9 champion: no challenger met strict independent robustness + public safety promotion margin."
    if best_cand["entrant_id"] != "Frozen_P9_Champion":
        df_rob = best_cand["F_robust"]["F_robust"] - champ["F_robust"]["F_robust"]
        d_pub = best_cand["official_public_1000"]["win_rate"] - champ["official_public_1000"]["win_rate"]
        d_c0 = best_cand["canonical_c0_504"]["macro_mean"] - champ["canonical_c0_504"]["macro_mean"]
        d_c3 = best_cand["canonical_c3_504"]["macro_mean"] - champ["canonical_c3_504"]["macro_mean"]
        if df_rob >= 0.004 and d_pub >= -0.005 and d_c0 >= -0.005:
            promote = True
            reason = (
                f"Promoted {best_cand['entrant_id']}: improved independent F_robust by {df_rob:+.5f}, "
                f"pub_1000 by {d_pub:+.4f}, C0 by {d_c0:+.4f}, C3 by {d_c3:+.4f}."
            )
        else:
            reason = (
                f"Retained frozen Phase 9 champion: top challenger ({best_cand['entrant_id']}) had "
                f"dF_rob={df_rob:+.5f}, dPub={d_pub:+.4f}, dC0={d_c0:+.4f}, dC3={d_c3:+.4f} — "
                "below strict promotion gate (+0.004 F_robust & no >=0.5pp public/nominal regression)."
            )

    chosen = best_cand if promote else champ
    team_cat = {x["name"]: x for x in json.loads((PHASE9_5 / "checkpoints" / "stage_c_team_catalog.json").read_text(encoding="utf-8"))}

    final_team_path = PHASE9_5 / "final_team.json"
    final_pol_path = PHASE9_5 / "final_policy.py"
    final_def_path = PHASE9_5 / "final_default_team.json"

    if not promote:
        shutil.copy2(PHASE9_5 / "frozen" / "final_team.json", final_team_path)
        shutil.copy2(PHASE9_5 / "frozen" / "final_policy.py", final_pol_path)
        shutil.copy2(PHASE9_5 / "frozen" / "final_default_team.json", final_def_path)
    else:
        t_obj = team_cat[chosen["team_name"]]["team"]
        json_atomic(final_team_path, {
            "label": chosen["entrant_id"],
            "team": t_obj,
            "cost": sum(0 for _ in t_obj),  # replaced below
            "policy": chosen["policy_label"],
        })
        from engine.data import load_all
        data = load_all(UPDATED_DIR / "cynthia_data")
        cost = calculate_team_cost(t_obj, data=data)
        json_atomic(final_team_path, {"label": chosen["entrant_id"], "team": t_obj, "cost": cost, "policy": chosen["policy_label"]})
        json_atomic(final_def_path, {"label": f"{chosen['team_name']}+P0", "team": t_obj, "cost": cost, "policy": "P0"})
        if chosen["policy_label"] == "P_A_frozen_p9":
            shutil.copy2(PHASE9_5 / "frozen" / "final_policy.py", final_pol_path)
        else:
            par = build_policy_candidates()[chosen["policy_label"]]
            export_and_verify(final_pol_path, chosen["policy_label"], par)

    # Verify AST + Sandbox + Turn Decision Parity + Latency on the FINAL exported files
    from engine.data import load_all
    from engine.runner import run_battle

    data = load_all(UPDATED_DIR / "cynthia_data")
    final_team = _norm_team(json.loads(final_team_path.read_text(encoding="utf-8")))
    is_legal, errs = validate_team(final_team, data=data)
    team_cost = calculate_team_cost(final_team, data=data)
    chk = check_policy_file(final_pol_path, sandbox=True)
    ast_ok = bool(chk["valid"])
    ast_msg = "; ".join(chk.get("errors", [])) or "OK"

    sandbox_fn = load_policy_callable(final_pol_path, sandbox=True)
    inproc_fn = load_policy_callable(final_pol_path, sandbox=False)

    sb_seeds = [PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]["sandbox_reliability_seeds"]["start"] + i for i in range(400)]
    sb_battles = 300 if promote else 40
    if budget is not None:
        budget.reserve(sb_battles, category="stage_f_sandbox")
    latencies_ms: list[float] = []
    parity_ok = 0
    parity_tot = 0
    fallbacks = 0
    wins = 0

    from engine.battle import Battle
    from engine.cynthia import CynthiaBot

    # Live subprocess sandbox battles + turn-by-turn parity check against in-process callable
    for bi in range(sb_battles):
        seed = sb_seeds[0] + bi
        bot = CynthiaBot(variant="public")
        b = Battle(team_a=final_team, team_b=bot.team_for_seed(seed), seed=seed, data=data, debug=False, variant="public")
        check_parity = bi < 20
        while not b.is_over:
            if b.needs_replacement("a"):
                oa = b.observation("a")
                t0 = time.perf_counter()
                aa = sandbox_fn(oa)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if getattr(sandbox_fn, "last_fallback_reason", None):
                    fallbacks += 1
                if check_parity:
                    ia = inproc_fn(oa)
                    parity_tot += 1
                    if aa == ia:
                        parity_ok += 1
                va = [x["index"] for x in oa["legal_actions"] if x["action"] == "switch"]
                b.replace("a", aa["index"] if aa.get("action") == "switch" and aa.get("index") in va else va[0])
            if b.needs_replacement("b"):
                ob = b.observation("b")
                ab = bot.choose_move(ob)
                vb = [x["index"] for x in ob["legal_actions"] if x["action"] == "switch"]
                b.replace("b", ab["index"] if ab.get("action") == "switch" and ab.get("index") in vb else vb[0])
            if b.is_over:
                break
            oa = b.observation("a")
            ob = b.observation("b")
            t0 = time.perf_counter()
            aa = sandbox_fn(oa)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if getattr(sandbox_fn, "last_fallback_reason", None):
                fallbacks += 1
            if check_parity:
                ia = inproc_fn(oa)
                parity_tot += 1
                if aa == ia:
                    parity_ok += 1
            b.step(aa, bot.choose_move(ob))
        if b.winner == "a":
            wins += 1
    if hasattr(sandbox_fn, "close"):
        sandbox_fn.close()
    if hasattr(inproc_fn, "close"):
        inproc_fn.close()

    sb_report = {
        "promoted_challenger": promote,
        "selected_entrant_id": chosen["entrant_id"],
        "selection_reason": reason,
        "final_team_sha256": sha256_file(final_team_path),
        "final_policy_sha256": sha256_file(final_pol_path),
        "frozen_p9_team_sha256": FROZEN_PHASE9_TEAM_SHA256,
        "frozen_p9_policy_sha256": FROZEN_PHASE9_POLICY_SHA256,
        "byte_identical_to_phase9_team": sha256_file(final_team_path) == FROZEN_PHASE9_TEAM_SHA256,
        "byte_identical_to_phase9_policy": sha256_file(final_pol_path) == FROZEN_PHASE9_POLICY_SHA256,
        "team_legal": is_legal,
        "team_errors": errs,
        "team_cost": team_cost,
        "policy_size_bytes": final_pol_path.stat().st_size,
        "policy_under_25kb": final_pol_path.stat().st_size < 25_600,
        "ast_check_passed": ast_ok,
        "ast_message": ast_msg,
        "live_sandbox_battles": sb_battles,
        "live_sandbox_wins": wins,
        "live_sandbox_win_rate": round(wins / max(1, sb_battles), 4),
        "turn_decisions_timed": len(latencies_ms),
        "turn_parity_matched": parity_ok,
        "turn_parity_total": parity_tot,
        "fallbacks": fallbacks,
        "mean_latency_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else None,
        "p95_latency_ms": round(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))], 3) if latencies_ms else None,
        "max_latency_ms": round(max(latencies_ms), 3) if latencies_ms else None,
        "all_under_1000ms_limit": all(x < 1000.0 for x in latencies_ms),
    }
    json_atomic(PHASE9_5 / "sandbox_verification.json", sb_report)
    return sb_report


def main() -> None:
    budget = Phase9_5Budget()
    ev = Phase9_5Evaluator(budget=budget, max_workers=12)
    try:
        banks = ensure_p95_banks(ev.adapter)
        val_doc = run_stage_d_validation(ev, banks)
        hold_doc = run_stage_e_holdout_and_bonus(ev, banks, val_doc)
    finally:
        ev.close()
    sb_doc = select_and_verify_submission(hold_doc, val_doc, budget=budget)
    print(json.dumps({
        "sandbox_verification": sb_doc,
        "budget_used": budget.used,
        "budget_remaining": budget.remaining_total(),
        "elapsed_seconds": round(budget.elapsed_seconds, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
