"""Phase 9.5 Stages A & B:
  Stage A (Task 3): Archived Engine / Baseline Reproduction on untouched updated_simulator/
  Stage B (Tasks 5 & 6): Frozen Champion Critical-Hit Sensitivity (C0..C5 + C3_15X),
                         Adversarial Behavior Stress (B1..B10), Joint Crit x Behavior Matrix,
                         and Loss / Per-Pokemon Diagnostics.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.phase7_common import json_atomic
from src.phase8_common import compute_canonical_metrics, compute_public_metrics
from src.phase9_5_common import (
    PHASE9_5,
    PHASE9_5_SEED_MANIFEST,
    ROOT,
    Phase9_5Budget,
    canonical_c_score,
    freeze_phase9_baseline,
    verify_disjoint_seeds,
)
from src.phase9_5_crit_engine import CRIT_SCENARIOS, verify_crit_mechanics
from src.phase9_5_opponents import B_BEHAVIORS, ensure_p95_banks
from src.phase9_5_runner import Phase9_5Evaluator
from src.updated_engine import UPDATED_DIR, digest


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _norm_team(raw_obj: Any) -> list[dict[str, Any]]:
    lst = raw_obj["team"] if isinstance(raw_obj, dict) and "team" in raw_obj else (raw_obj["pokemon"] if isinstance(raw_obj, dict) else raw_obj)
    return [{"species": x["species"], "moves": list(x["moves"])} for x in lst]


def run_stage_a_reproduction(ev: Phase9_5Evaluator, banks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Task 3: Reproduce 6 distinct archived arms on 1,000 fair public + 168 (84x2) paired canonical battles."""
    blocks = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    pub_start = blocks["reproduction_public"]["start"]
    can_start = blocks["reproduction_canonical"]["start"]

    p9_team = _norm_team(json.loads((PHASE9_5 / "frozen" / "final_team.json").read_text(encoding="utf-8")))
    p8_r2 = _norm_team(json.loads((ROOT / "results" / "phase8" / "top_20_teams.json").read_text(encoding="utf-8"))[1])
    p3_team = _norm_team(json.loads((ROOT / "results" / "phase3" / "champion.json").read_text(encoding="utf-8")))
    ex_team = _norm_team(json.loads((UPDATED_DIR / "examples" / "team_example.json").read_text(encoding="utf-8")))

    train_cfgs = [c for c in banks["training"]["configurations"] if c["config_index"] < 2]  # 84 * 2 = 168
    pub_seeds = [pub_start + i for i in range(1000)]
    can_seeds = [can_start + i for i in range(len(train_cfgs))]

    arms = [
        ("Arm_A_phase9_frozen", p9_team, "P9_frozen_champ"),
        ("Arm_B_phase9_team_p0", p9_team, "P0"),
        ("Arm_C_phase8_rank2_p7", p8_r2, "P2_frozen_p7"),
        ("Arm_D_phase3_champ_p7", p3_team, "P2_frozen_p7"),
        ("Arm_E_phase3_champ_v2", p3_team, "P1_adapted_v2"),
        ("Arm_F_org_example_best", ex_team, "org_best"),
    ]

    rows: list[dict[str, Any]] = []
    for arm_name, team, pol in arms:
        pub_res = ev.run_batch(
            team=team,
            policy_name=pol,
            policy_params=None,
            mode="official_public",
            crit_scenario="C0",
            seeds=pub_seeds,
            public_variant="public",
            category="stage_a_repro_pub",
        )
        can_res = ev.run_batch(
            team=team,
            policy_name=pol,
            policy_params=None,
            mode="canonical",
            crit_scenario="C0",
            seeds=can_seeds,
            opp_configs=train_cfgs,
            category="stage_a_repro_can",
        )
        pm = compute_public_metrics(pub_res)
        cm = compute_canonical_metrics(can_res, train_cfgs)
        rows.append({
            "arm": arm_name,
            "team_species": "|".join(m["species"] for m in team),
            "policy": pol,
            "public_battles": pm["battles"],
            "public_wins": pm["wins"],
            "public_win_rate": pm["win_rate"],
            "public_avg_turns_in_wins": pm["avg_turns_in_wins"],
            "canonical_battles": cm["battles"],
            "canonical_wins": cm["wins"],
            "canonical_macro": cm["macro_mean"],
            "canonical_q10": cm["q10_roster"],
            "canonical_worst": cm["worst_roster"],
            "canonical_c_score": round(canonical_c_score(cm), 5),
            "total_fallbacks": pm["fallbacks"] + cm["fallbacks"],
        })
        print(f"[Stage A] {arm_name}: public={pm['wins']}/{pm['battles']} ({pm['win_rate']:.4f}), can={cm['wins']}/{cm['battles']} ({cm['macro_mean']:.4f}, Q10={cm['q10_roster']:.4f}, W={cm['worst_roster']:.4f})")

    _write_csv(PHASE9_5 / "original_engine_reproduction.csv", rows)
    return rows


def _summarize_crit_trace(res_rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(res_rows))
    ah = sum(r.get("a_hits", 0) for r in res_rows)
    ac = sum(r.get("a_crits", 0) for r in res_rows)
    bh = sum(r.get("b_hits", 0) for r in res_rows)
    bc = sum(r.get("b_crits", 0) for r in res_rows)
    kac = sum(r.get("ko_by_a_crit", 0) for r in res_rows)
    kbc = sum(r.get("ko_by_b_crit", 0) for r in res_rows)
    mon_agg: dict[str, dict[str, int]] = {}
    for r in res_rows:
        for sp, d in (r.get("mon_stats") or {}).items():
            t = mon_agg.setdefault(sp, {"hits": 0, "crits": 0, "kos": 0, "fainted_to_crit": 0})
            for k in t:
                t[k] += int(d.get(k, 0))
    return {
        "a_crit_rate": round(ac / max(1, ah), 4),
        "b_crit_rate": round(bc / max(1, bh), 4),
        "ko_by_a_crit_per_battle": round(kac / n, 4),
        "ko_by_b_crit_per_battle": round(kbc / n, 4),
        "mon_stats": mon_agg,
    }


def run_stage_b_sensitivities(ev: Phase9_5Evaluator, banks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Tasks 5 & 6: Frozen Phase 9 champion across C0..C5 + C3_15X, B1..B10, and Joint Crit x Behavior."""
    blocks = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    train_base = blocks["canonical_train_battle_seeds"]["start"]
    pub_base = blocks["public_valid_seeds"]["start"]
    p9_team = _norm_team(json.loads((PHASE9_5 / "frozen" / "final_team.json").read_text(encoding="utf-8")))

    all_train_cfgs = banks["training"]["configurations"]  # 336 configs (84 * 4)
    can_seeds_336 = [train_base + i for i in range(len(all_train_cfgs))]
    pub_seeds_200 = [pub_base + i for i in range(200)]

    # 1. Critical-Hit Sensitivity across C0..C5 + secondary C3_15X
    crit_rows: list[dict[str, Any]] = []
    mon_perf_rows: list[dict[str, Any]] = []
    all_loss_records: list[dict[str, Any]] = []

    for sc_id in ("C0", "C1", "C2", "C3", "C4", "C5", "C3_15X"):
        can_res = ev.run_batch(
            team=p9_team,
            policy_name="P9_frozen_champ",
            policy_params=None,
            mode="canonical",
            crit_scenario=sc_id,
            seeds=can_seeds_336,
            opp_configs=all_train_cfgs,
            category="stage_b_crit_can",
        )
        cm = compute_canonical_metrics(can_res, all_train_cfgs)
        ct = _summarize_crit_trace(can_res)

        if sc_id != "C3_15X":
            pub_res = ev.run_batch(
                team=p9_team,
                policy_name="P9_frozen_champ",
                policy_params=None,
                mode="exp_public",
                crit_scenario=sc_id,
                seeds=pub_seeds_200,
                public_variant="public",
                category="stage_b_crit_pub",
            )
            pm = compute_public_metrics(pub_res)
            pub_wr = pm["win_rate"]
            pub_b = pm["battles"]
        else:
            pub_wr = None
            pub_b = 0

        crit_rows.append({
            "scenario": sc_id,
            "formula": CRIT_SCENARIOS[sc_id]["formula"],
            "crit_multiplier": CRIT_SCENARIOS[sc_id]["crit_multiplier"],
            "is_stress_only": CRIT_SCENARIOS[sc_id]["is_stress_only"],
            "can_battles": cm["battles"],
            "can_wins": cm["wins"],
            "can_macro": cm["macro_mean"],
            "can_q10": cm["q10_roster"],
            "can_worst": cm["worst_roster"],
            "can_c_score": round(canonical_c_score(cm), 5),
            "can_avg_turns_in_wins": cm["avg_turns_in_wins"],
            "pub_battles": pub_b,
            "pub_win_rate": pub_wr,
            "player_crit_rate_obs": ct["a_crit_rate"],
            "opp_crit_rate_obs": ct["b_crit_rate"],
            "player_crit_ko_per_battle": ct["ko_by_a_crit_per_battle"],
            "opp_crit_ko_per_battle": ct["ko_by_b_crit_per_battle"],
            "fallbacks": cm["fallbacks"],
        })
        for sp, d in sorted(ct["mon_stats"].items()):
            mon_perf_rows.append({
                "scenario": sc_id,
                "species": sp,
                "hits": d["hits"],
                "crits": d["crits"],
                "crit_rate": round(d["crits"] / max(1, d["hits"]), 4),
                "kos": d["kos"],
                "fainted_to_crit": d["fainted_to_crit"],
            })
        for r, c, s in zip(can_res, all_train_cfgs, can_seeds_336):
            if r["result"] == "loss":
                all_loss_records.append({
                    "axis": f"crit:{sc_id}",
                    "scenario": sc_id,
                    "behavior": c["behavior"],
                    "moveset_family": c["moveset_family"],
                    "config_id": c["config_id"],
                    "seed": s,
                    "turns": r["turns"],
                    "enemy_kos": r.get("enemy_kos", 0),
                    "first_faint_a": r.get("first_faint_a"),
                    "first_faint_b": r.get("first_faint_b"),
                    "ko_by_b_crit": r.get("ko_by_b_crit", 0),
                    "ko_by_a_crit": r.get("ko_by_a_crit", 0),
                    "opp_roster": "|".join(c["roster"]),
                })
        print(f"[Stage B Crit] {sc_id}: can={cm['macro_mean']:.4f} (Q10={cm['q10_roster']:.4f}, W={cm['worst_roster']:.4f}) pub={pub_wr} opp_crit_ko/b={ct['ko_by_b_crit_per_battle']}")

    _write_csv(PHASE9_5 / "crit_sensitivity_results.csv", crit_rows)
    _write_csv(PHASE9_5 / "checkpoints" / "stage_b_mon_crit_stats.csv", mon_perf_rows)

    # 2. Synthetic Opponent Behavior Stress Suite (B1..B10, 84 rosters x 2 = 168 per behavior, nominal C0)
    can_cfgs_168 = [c for c in all_train_cfgs if c["config_index"] < 2]
    beh_rows: list[dict[str, Any]] = []
    for b_idx, beh_name in enumerate(B_BEHAVIORS):
        mod_cfgs = [dict(c, behavior=beh_name, public_shuffle=False, config_id=f"{c['config_id']}:{beh_name}") for c in can_cfgs_168]
        b_seeds = [train_base + 5000 + b_idx * 250 + i for i in range(len(mod_cfgs))]
        res = ev.run_batch(
            team=p9_team,
            policy_name="P9_frozen_champ",
            policy_params=None,
            mode="exp_behavior",
            crit_scenario="C0",
            seeds=b_seeds,
            opp_configs=mod_cfgs,
            category="stage_b_behavior",
        )
        cm = compute_canonical_metrics(res, mod_cfgs)
        ct = _summarize_crit_trace(res)
        beh_rows.append({
            "behavior": beh_name,
            "battles": cm["battles"],
            "wins": cm["wins"],
            "win_rate": cm["macro_mean"],
            "q10_roster": cm["q10_roster"],
            "worst_roster": cm["worst_roster"],
            "c_score": round(canonical_c_score(cm), 5),
            "avg_turns_in_wins": cm["avg_turns_in_wins"],
            "mean_enemy_kos": cm["mean_enemy_kos"],
            "opp_crit_ko_per_battle": ct["ko_by_b_crit_per_battle"],
            "fallbacks": cm["fallbacks"],
        })
        for r, c, s in zip(res, mod_cfgs, b_seeds):
            if r["result"] == "loss":
                all_loss_records.append({
                    "axis": "behavior:C0",
                    "scenario": "C0",
                    "behavior": beh_name,
                    "moveset_family": c["moveset_family"],
                    "config_id": c["config_id"],
                    "seed": s,
                    "turns": r["turns"],
                    "enemy_kos": r.get("enemy_kos", 0),
                    "first_faint_a": r.get("first_faint_a"),
                    "first_faint_b": r.get("first_faint_b"),
                    "ko_by_b_crit": r.get("ko_by_b_crit", 0),
                    "ko_by_a_crit": r.get("ko_by_a_crit", 0),
                    "opp_roster": "|".join(c["roster"]),
                })
        print(f"[Stage B Beh] {beh_name}: macro={cm['macro_mean']:.4f}, Q10={cm['q10_roster']:.4f}, W={cm['worst_roster']:.4f}")

    _write_csv(PHASE9_5 / "behavior_stress_results.csv", beh_rows)

    # 3. Joint Crit x Behavior Matrix (6 scenarios C0..C5 x 6 distinct behaviors x 84 rosters = 3,024 battles)
    can_cfgs_84 = [c for c in all_train_cfgs if c["config_index"] == 0]
    joint_behaviors = (
        "public_l6",
        "B2_accuracy_penalized",
        "B3_crit_aware",
        "B4_ko_aggressive",
        "B6_defensive_switch",
        "B8_bounded_two_ply",
    )
    joint_rows: list[dict[str, Any]] = []
    for jb_idx, beh_name in enumerate(joint_behaviors):
        is_l6 = beh_name == "public_l6"
        mod_cfgs = [
            dict(c, behavior=beh_name, public_shuffle=is_l6, config_id=f"p95-j-r{c['roster_index']:02d}-{beh_name}")
            for c in can_cfgs_84
        ]
        j_seeds = [train_base + 12000 + jb_idx * 120 + i for i in range(84)]
        for sc_id in ("C0", "C1", "C2", "C3", "C4", "C5"):
            res = ev.run_batch(
                team=p9_team,
                policy_name="P9_frozen_champ",
                policy_params=None,
                mode="canonical" if is_l6 else "exp_behavior",
                crit_scenario=sc_id,
                seeds=j_seeds,
                opp_configs=mod_cfgs,
                category="stage_b_joint",
            )
            cm = compute_canonical_metrics(res, mod_cfgs, smooth_small_panel=True)
            ct = _summarize_crit_trace(res)
            joint_rows.append({
                "crit_scenario": sc_id,
                "behavior": beh_name,
                "battles": cm["battles"],
                "wins": cm["wins"],
                "win_rate": cm["macro_mean"],
                "raw_worst_roster": cm["raw_worst_roster"],
                "avg_turns_in_wins": cm["avg_turns_in_wins"],
                "opp_crit_ko_per_battle": ct["ko_by_b_crit_per_battle"],
                "fallbacks": cm["fallbacks"],
            })
            for r, c, s in zip(res, mod_cfgs, j_seeds):
                if r["result"] == "loss":
                    all_loss_records.append({
                        "axis": f"joint:{sc_id}:{beh_name}",
                        "scenario": sc_id,
                        "behavior": beh_name,
                        "moveset_family": c["moveset_family"],
                        "config_id": c["config_id"],
                        "seed": s,
                        "turns": r["turns"],
                        "enemy_kos": r.get("enemy_kos", 0),
                        "first_faint_a": r.get("first_faint_a"),
                        "first_faint_b": r.get("first_faint_b"),
                        "ko_by_b_crit": r.get("ko_by_b_crit", 0),
                        "ko_by_a_crit": r.get("ko_by_a_crit", 0),
                        "opp_roster": "|".join(c["roster"]),
                    })
    _write_csv(PHASE9_5 / "joint_distribution_shift_results.csv", joint_rows)

    # 4. Aggregate loss diagnostics cleanly
    _write_csv(PHASE9_5 / "loss_diagnostics.csv", all_loss_records)
    opp_sp_counter: Counter[str] = Counter()
    first_faint_counter: Counter[str] = Counter()
    crit_loss_share: dict[str, int] = defaultdict(int)
    crit_loss_tot: dict[str, int] = defaultdict(int)
    for rec in all_loss_records:
        for sp in rec["opp_roster"].split("|"):
            opp_sp_counter[sp] += 1
        first_faint_counter[str(rec["first_faint_a"])] += 1
        sc = rec["scenario"]
        crit_loss_tot[sc] += 1
        if rec["ko_by_b_crit"] >= 1:
            crit_loss_share[sc] += 1

    diag_summary = {
        "total_losses_logged": len(all_loss_records),
        "first_faint_a_counts": dict(first_faint_counter.most_common()),
        "opp_roster_species_in_losses": dict(opp_sp_counter.most_common()),
        "losses_with_ge1_opp_crit_ko_by_scenario": {
            sc: {"losses_with_crit_ko": crit_loss_share[sc], "total_losses": crit_loss_tot[sc]}
            for sc in sorted(crit_loss_tot)
        },
    }
    json_atomic(PHASE9_5 / "checkpoints" / "stage_b_loss_summary.json", diag_summary)
    return {"crit": crit_rows, "behavior": beh_rows, "joint_count": len(joint_rows), "loss_summary": diag_summary}


def main() -> None:
    verify_disjoint_seeds()
    freeze_phase9_baseline()
    verify_crit_mechanics()
    budget = Phase9_5Budget()
    ev = Phase9_5Evaluator(budget=budget, max_workers=12)
    try:
        banks = ensure_p95_banks(ev.adapter)
        a_rows = run_stage_a_reproduction(ev, banks)
        b_out = run_stage_b_sensitivities(ev, banks)
        print(json.dumps({
            "stage_a_arms": len(a_rows),
            "stage_b_loss_summary": b_out["loss_summary"],
            "budget_used": budget.used,
            "budget_remaining": budget.remaining_total(),
            "elapsed_seconds": round(budget.elapsed_seconds, 1),
        }, indent=2))
    finally:
        ev.close()


if __name__ == "__main__":
    main()
