"""Phase 8 Tasks 10, 12, 13, 14: Final untouched holdout, boss stress test, sandbox check, and plots."""
from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.export_phase7_policies import build_standalone_policy_source
from src.phase7_common import PHASE7, json_atomic, load_player_archive
from src.phase7_damage_model import ExactDamageModel
from src.phase7_opponent_model import CalibratedOpponentModel
from src.phase7_policies import Phase7Params, Phase7PolicyEngine
from src.phase8_canonical import ensure_phase8_banks, full_84_schedule
from src.phase8_common import (
    PHASE8,
    PHASE8_SEED_MANIFEST,
    Phase8Budget,
    compute_canonical_metrics,
    compute_fitness_F,
    compute_public_metrics,
    sha256_file,
)
from src.phase8_runner import Phase8Evaluator
from src.updated_engine import UPDATED_ENGINE_HASH, UpdatedEngineAdapter, ensure_updated_imports


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _wilson(wins: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) / n + z * z / (4.0 * n * n))) / d
    return [round(c - h, 5), round(c + h, 5)]


def _stratified_canonical_se(rows: list[dict[str, Any]], configs: list[dict[str, Any]]) -> dict[str, Any]:
    """Uncertainty appropriate for fixed 84 rosters x sampled moveset/behavior configs."""
    by_r: dict[int, list[float]] = defaultdict(list)
    for r, c in zip(rows, configs):
        by_r[int(c["roster_index"])].append(1.0 if r["result"] == "win" else 0.0)
    r_means = [sum(v) / len(v) for v in by_r.values()]
    n_r = len(r_means)
    # Stratified sampling variance across the fixed 84 rosters (finite-roster conditional SE)
    strat_var = sum((p * (1.0 - p) / max(1, len(v))) for p, v in zip(r_means, by_r.values())) / (n_r ** 2)
    strat_se = math.sqrt(strat_var)
    mean_p = sum(r_means) / n_r
    sorted_r = sorted(r_means)
    return {
        "fixed_rosters": n_r,
        "configs_per_roster_evals": len(rows) // max(1, n_r),
        "stratified_macro_se": round(strat_se, 5),
        "stratified_macro_ci95_approx": [round(max(0.0, mean_p - 1.96 * strat_se), 5), round(min(1.0, mean_p + 1.96 * strat_se), 5)],
        "roster_iqr": [round(sorted_r[int(0.25 * (n_r - 1))], 5), round(sorted_r[int(0.75 * (n_r - 1))], 5)],
        "roster_median": round(sorted_r[n_r // 2], 5),
    }


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def run_sandbox_verification(champ_team: list[dict[str, Any]], champ_pol: str, champ_params: dict[str, Any], budget: Phase8Budget) -> dict[str, Any]:
    ensure_updated_imports()
    from engine.battle import Battle
    from engine.cynthia import CynthiaBot
    from engine.policy import _has_choose_move_ast, load_policy_callable, scan_policy_source

    pol_path = PHASE8 / "champion_policy.py"
    src = build_standalone_policy_source(champ_pol, champ_params)
    pol_path.write_text(src, encoding="utf-8")

    violations = scan_policy_source(src)
    has_fn = _has_choose_move_ast(src)
    size_b = pol_path.stat().st_size

    adapter = UpdatedEngineAdapter(cache_path=PHASE8 / "_sb_unused.sqlite", verify=False)
    data = adapter.data
    adapter.close()
    dm = ExactDamageModel.from_updated_data(data)
    om = CalibratedOpponentModel(dm)
    pe = Phase7PolicyEngine(dm, om)
    pobj = Phase7Params(**champ_params) if champ_params else Phase7Params()
    ref_fn = pe.choose_p3 if champ_pol == "P3" else (pe.choose_p6 if champ_pol == "P6" else pe.choose_p2)

    smoke_start = PHASE8_SEED_MANIFEST["phase8_disjoint_blocks"]["diagnostic_smoke"]["start"] + 1000
    variants = ("public", "offensive", "defensive", "speed", "status")
    sb_callable = load_policy_callable(pol_path, sandbox=True)

    fallbacks = 0
    parity_total = 0
    parity_match = 0
    first_turn_ms: list[float] = []
    steady_ms: list[float] = []
    inproc_ms: list[float] = []
    by_var: dict[str, dict[str, int]] = {}
    battle_wall = 0.0
    battles_total = 0

    try:
        # Edge-case synthetic observation tests first (no engine battle)
        edge_cases = [
            {"turn": 1, "active_pokemon": {"species": "slaking", "current_hp": 100, "max_hp": 225, "stat_stages": {}, "moves": [{"identifier": "earthquake", "pp": 5}]}, "bench": [{"index": 2, "species": "gallade", "current_hp": 140, "max_hp": 140, "fainted": False, "moves": [{"identifier": "leaf-blade", "pp": 10}]}], "opponent_active": {"species": "unexpectedmon", "hp_percent": 50.0, "stat_stages": {}, "known_moves": ["weird-move"]}, "opponent_remaining_count": 3, "legal_actions": [{"action": "switch", "index": 2}], "battle_history": []},
            {"turn": 15, "active_pokemon": {"species": "slaking", "current_hp": 50, "max_hp": 225, "stat_stages": {}, "moves": [{"identifier": "earthquake", "pp": 0}]}, "bench": [], "opponent_active": {"species": "garchomp", "hp_percent": 30.0, "stat_stages": {}, "known_moves": []}, "opponent_remaining_count": 1, "legal_actions": [{"action": "struggle"}], "battle_history": []},
        ]
        edge_ok = True
        for eo in edge_cases:
            a_sb = sb_callable(eo)
            if sb_callable.last_fallback_reason or a_sb not in eo["legal_actions"]:
                edge_ok = False

        # 50 live subprocess battles (10 per personality variant)
        budget.reserve(50, category="sandbox_verification")
        for vi, var in enumerate(variants):
            bot = CynthiaBot(variant=var)
            w_cnt = 0
            for bi in range(10):
                seed = smoke_start + vi * 50 + bi
                bot.reset()
                opp_team = bot.team_for_seed(seed)
                battle = Battle(team_a=champ_team, team_b=opp_team, seed=seed, data=data, debug=False, variant=var)
                turn_i = 0
                t_b0 = time.perf_counter()

                def _step(obs: dict[str, Any], forced: bool = False) -> dict[str, Any]:
                    nonlocal turn_i, fallbacks, parity_total, parity_match
                    t0 = time.perf_counter()
                    act = sb_callable(obs)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if sb_callable.last_fallback_reason:
                        fallbacks += 1
                    if forced:
                        val_sw = [a["index"] for a in obs.get("legal_actions", []) if a.get("action") == "switch"]
                        if not isinstance(act, dict) or act.get("action") != "switch" or act.get("index") not in val_sw:
                            fallbacks += 1
                    elif not battle._is_legal("a", act):
                        fallbacks += 1
                    if battles_total == 0 and turn_i == 0:
                        first_turn_ms.append(dt_ms)
                    else:
                        steady_ms.append(dt_ms)
                    turn_i += 1
                    tr0 = time.perf_counter()
                    ref_act = ref_fn(obs, pobj)
                    inproc_ms.append((time.perf_counter() - tr0) * 1000.0)
                    parity_total += 1
                    if act == ref_act:
                        parity_match += 1
                    return act

                while not battle.is_over:
                    if battle.needs_replacement("a"):
                        obs_a = battle.observation("a")
                        act_a = _step(obs_a, forced=True)
                        va = [x["index"] for x in obs_a["legal_actions"] if x["action"] == "switch"]
                        battle.replace("a", act_a["index"] if act_a.get("action") == "switch" and act_a.get("index") in va else va[0])
                    if battle.needs_replacement("b"):
                        obs_b = battle.observation("b")
                        act_b = bot.choose_move(obs_b)
                        vb = [x["index"] for x in obs_b["legal_actions"] if x["action"] == "switch"]
                        battle.replace("b", act_b["index"] if act_b.get("action") == "switch" and act_b.get("index") in vb else vb[0])
                    if battle.is_over:
                        break
                    if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
                        battle.step(_step(battle.observation("a"), forced=False), bot.choose_move(battle.observation("b")))
                battle_wall += time.perf_counter() - t_b0
                battles_total += 1
                if battle.winner == "a":
                    w_cnt += 1
            by_var[var] = {"battles": 10, "wins": w_cnt}
    finally:
        sb_callable.close()

    res = {
        "engine_hash": UPDATED_ENGINE_HASH,
        "policy_file": str(pol_path),
        "policy_sha256": sha256_file(pol_path),
        "policy_mode": champ_pol,
        "size_bytes": size_b,
        "under_25kb": size_b < 25600,
        "ast_violations": violations,
        "has_choose_move": has_fn,
        "edge_cases_legal_no_fallback": edge_ok,
        "live_sandbox_battles": battles_total,
        "by_variant": by_var,
        "fallbacks": fallbacks,
        "parity_decisions": parity_total,
        "parity_matches": parity_match,
        "parity_rate": round(parity_match / max(1, parity_total), 6),
        "cold_turn1_ms": round(first_turn_ms[0], 3) if first_turn_ms else None,
        "steady_mean_ms": round(sum(steady_ms) / max(1, len(steady_ms)), 3),
        "steady_p95_ms": round(_pct(steady_ms, 0.95), 3),
        "steady_max_ms": round(max(steady_ms, default=0.0), 3),
        "inproc_mean_ms": round(sum(inproc_ms) / max(1, len(inproc_ms)), 4),
        "sandbox_bps": round(battles_total / max(1e-6, battle_wall), 2),
    }
    json_atomic(PHASE8 / "sandbox_verification.json", res)
    return res


def generate_plots(holdout_arms: list[dict[str, Any]], roster_rows: list[dict[str, Any]]) -> list[str]:
    plots_dir = PHASE8 / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1. Fitness Progression across Generations
    gh_path = PHASE8 / "generation_history.csv"
    if gh_path.is_file():
        gh = list(csv.DictReader(gh_path.open(encoding="utf-8", newline="")))
        if gh:
            gens = [int(r["generation"]) for r in gh]
            best_f = [float(r["best_stage_c_F"]) for r in gh]
            top10 = [float(r["top10_mean_F"]) for r in gh]
            mac = [float(r["best_stage_c_macro"]) for r in gh]
            pub = [float(r["best_stage_c_public"]) for r in gh]
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            ax.plot(gens, best_f, marker="o", linewidth=2.2, label="Best Stage-C F")
            ax.plot(gens, top10, marker="s", linewidth=1.8, linestyle="--", label="Top-10 Mean F")
            ax.plot(gens, mac, marker="^", linewidth=1.6, alpha=0.85, label="Best Canonical Macro")
            ax.plot(gens, pub, marker="d", linewidth=1.4, alpha=0.75, label="Best Public Train WR")
            ax.set_xlabel("Generation")
            ax.set_ylabel("Score (0-1)")
            ax.set_title("Phase 8 Surrogate-Assisted Evolution Progression")
            ax.grid(True, alpha=0.3)
            ax.legend()
            out1 = plots_dir / "fitness_progression.png"
            fig.tight_layout()
            fig.savefig(out1, dpi=150)
            plt.close(fig)
            created.append(str(out1))

    # 2. Surrogate Grouped-CV Progression
    sv_path = PHASE8 / "surrogate_validation.csv"
    if sv_path.is_file():
        sv = list(csv.DictReader(sv_path.open(encoding="utf-8", newline="")))
        if sv:
            by_model: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for r in sv:
                by_model[r["model"]].append((int(r["n_samples"]), float(r["grouped_spearman"])))
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            for m, pts in sorted(by_model.items()):
                pts.sort()
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=1.8, label=m)
            ax.set_xlabel("Stage-C Training Teams (N)")
            ax.set_ylabel("Grouped-CV Spearman rho")
            ax.set_title("Phase 8 Surrogate Grouped-CV Ranking Quality by Sample Size")
            ax.grid(True, alpha=0.3)
            ax.legend()
            out2 = plots_dir / "surrogate_validation.png"
            fig.tight_layout()
            fig.savefig(out2, dpi=150)
            plt.close(fig)
            created.append(str(out2))

    # 3. Architecture Comparison
    ac_path = PHASE8 / "architecture_comparison.csv"
    if ac_path.is_file():
        ac = list(csv.DictReader(ac_path.open(encoding="utf-8", newline="")))
        if ac:
            names = [r["architecture"] for r in ac][::-1]
            bests = [float(r["best_F"]) for r in ac][::-1]
            means = [float(r["mean_F"]) for r in ac][::-1]
            y = list(range(len(names)))
            fig, ax = plt.subplots(figsize=(8.5, 5.2))
            ax.barh([v + 0.18 for v in y], bests, height=0.35, label="Best F")
            ax.barh([v - 0.18 for v in y], means, height=0.35, label="Mean F")
            ax.set_yticks(y)
            ax.set_yticklabels(names)
            ax.set_xlabel("Fitness F (Stage C)")
            ax.set_title("Phase 8 Team Architecture Family Comparison")
            ax.grid(True, axis="x", alpha=0.3)
            ax.legend()
            out3 = plots_dir / "architecture_comparison.png"
            fig.tight_layout()
            fig.savefig(out3, dpi=150)
            plt.close(fig)
            created.append(str(out3))

    # 4. 84-Roster Holdout Curve
    if roster_rows:
        arms_to_plot = [a["arm_label"] for a in holdout_arms if "phase8_champion" in a["arm_label"] or "org_best" in a["arm_label"] or "phase3_champion + P0" in a["arm_label"]][:4]
        if arms_to_plot:
            fig, ax = plt.subplots(figsize=(9.0, 4.8))
            xs = list(range(1, len(roster_rows) + 1))
            for al in arms_to_plot:
                col = f"wr_{al}"
                if col in roster_rows[0]:
                    vals = sorted(float(r[col]) for r in roster_rows)
                    ax.plot(xs, vals, linewidth=1.9, label=al)
            ax.set_xlabel("84 Canonical Rosters (Sorted Worst to Best per Arm)")
            ax.set_ylabel("Holdout Win Rate (24 Battles/Roster)")
            ax.set_title("Phase 8 Untouched 2,016-Battle Canonical Roster Distribution")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            out4 = plots_dir / "roster_performance.png"
            fig.tight_layout()
            fig.savefig(out4, dpi=150)
            plt.close(fig)
            created.append(str(out4))

    return created


def run_finalize(workers: int | None = None) -> dict[str, Any]:
    val_doc = json.loads((PHASE8 / "checkpoints" / "stageD_validation.json").read_text(encoding="utf-8"))
    champ = val_doc["frozen_champion"]
    def_champ = val_doc["frozen_default_champion"]
    finalists = val_doc["diverse_finalists"]

    adapter = UpdatedEngineAdapter(cache_path=PHASE8 / "_fin_init.sqlite", verify=False)
    try:
        banks = ensure_phase8_banks(adapter)
        archive = load_player_archive(adapter)
        if workers is None:
            wb_path = PHASE8 / "checkpoints" / "worker_benchmark.json"
            workers = int(json.loads(wb_path.read_text(encoding="utf-8"))["recommended_workers"]) if wb_path.is_file() else 10
    finally:
        adapter.close()

    by_arch_name = {a["name"]: [{"species": m["species"].lower(), "moves": [x.lower() for x in m["moves"]]} for m in a["team"]] for a in archive}
    p2_params = Phase7Params(**json.loads((PHASE7 / "policy_parameters.json").read_text())["frozen_best"]["params"]).to_dict()

    blocks = PHASE8_SEED_MANIFEST["phase8_disjoint_blocks"]
    holdout_cfgs, holdout_seeds = full_84_schedule(
        banks["holdout"],
        blocks["canonical_holdout_battle_seeds"]["start"],
        reps_per_config=4,
        max_configs_per_roster=6,
    )  # 84 * 6 * 4 = 2,016 canonical battles!
    pub_holdout_200 = [blocks["public_holdout_seeds"]["start"] + i for i in range(200)]

    # Build frozen comparison arms for untouched holdout (2,016 canonical + 200 public each)
    p3_pivot_row = next((r for r in val_doc["validation_rows"] if r["val_label"] == "p3_pivot_best"), None)
    arms: list[tuple[str, list[dict[str, Any]], str, dict[str, Any] | None]] = [
        ("phase3_champion + P0", by_arch_name["phase3_champion"], "P0", None),
        ("phase3_champion + P2_mean_threat", by_arch_name["phase3_champion"], "P2", p2_params),
        ("org_eval_script_team (run_1000) + org_best_ref", by_arch_name["run_1000_eval_team"], "org_best", None),
        ("org_example_best_team + org_best_ref", by_arch_name["org_best_team"], "org_best", None),
        ("phase8_default_champion + P0", def_champ["team"], "P0", None),
        (f"phase8_champion + {champ['policy']} ({champ['label']})", champ["team"], champ["policy"], champ["params"]),
    ]
    if champ["policy"] != "P2" or champ["params"] != p2_params:
        arms.append(("phase8_champion + P2_mean_threat", champ["team"], "P2", p2_params))
    if p3_pivot_row is not None:
        arms.append(("phase8_non_slaking_pivot + P3", p3_pivot_row["team"], p3_pivot_row["policy"], p3_pivot_row["params"]))

    budget = Phase8Budget()
    ev = Phase8Evaluator(workers=workers)
    holdout_ckpt = PHASE8 / "checkpoints" / "final_holdout_ckpt.json"

    try:
        if holdout_ckpt.is_file():
            h_doc = json.loads(holdout_ckpt.read_text(encoding="utf-8"))
            holdout_results = h_doc["holdout_results"]
            stress_rows = h_doc["stress_rows"]
            roster_rows = h_doc["roster_rows"]
        else:
            holdout_results = []
            per_roster_map: dict[int, dict[str, Any]] = {
                c["roster_index"]: {"roster_index": c["roster_index"], "roster": "|".join(c["roster"])}
                for c in banks["holdout"]["configurations"]
                if c["config_index"] == 0
            }

            for label, tm, pname, pdict in arms:
                c_items = [("canonical", tm, cfg, s, pname, pdict) for cfg, s in zip(holdout_cfgs, holdout_seeds)]
                p_items = [("fair_public", tm, "public", s, pname, pdict) for s in pub_holdout_200]
                c_res, c_w, _, _ = ev.evaluate_items(c_items, budget, "final_holdout_canonical")
                p_res, p_w, _, _ = ev.evaluate_items(p_items, budget, "final_holdout_public")

                cm = compute_canonical_metrics(c_res, holdout_cfgs, smooth_small_panel=False)
                pm = compute_public_metrics(p_res)
                f_val = compute_fitness_F(pm, cm)
                se_info = _stratified_canonical_se(c_res, holdout_cfgs)
                pub_ci = _wilson(pm["wins"], pm["battles"])

                # Per-roster breakdown across all 84 rosters (24 battles/roster)
                by_ri: dict[int, list[int]] = defaultdict(list)
                for r, c in zip(c_res, holdout_cfgs):
                    by_ri[int(c["roster_index"])].append(1 if r["result"] == "win" else 0)
                for ri, wlist in by_ri.items():
                    per_roster_map[ri][f"wr_{label}"] = round(sum(wlist) / len(wlist), 4)
                    per_roster_map[ri][f"wins_{label}"] = sum(wlist)

                holdout_results.append({
                    "arm_label": label,
                    "policy": pname,
                    "fitness_F": f_val,
                    "canonical": cm,
                    "canonical_uncertainty": se_info,
                    "public": pm,
                    "public_wilson_ci95": pub_ci,
                    "fallbacks": cm["fallbacks"] + pm["fallbacks"],
                    "wall_seconds": round(c_w + p_w, 2),
                })

            roster_rows = [per_roster_map[i] for i in sorted(per_roster_map.keys())]

            # Task 10: Public Personalities (5 x 100 seeds) + Giratina runner->policy redirect (100 seeds)
            stress_arms = [
                arms[1],  # phase3_champion + P2_mean_threat
                arms[2],  # org_eval_script_team (run_1000) + org_best_ref
                arms[4],  # phase8_default_champion + P0
                arms[5],  # phase8_champion + champion_policy
            ]
            stress_seeds = [blocks["public_holdout_seeds"]["start"] + 500 + i for i in range(100)]
            stress_rows = []
            for label, tm, pname, pdict in stress_arms:
                for var in ("public", "offensive", "defensive", "speed", "status"):
                    items = [("fair_public", tm, var, s, pname, pdict) for s in stress_seeds]
                    rlist, _, _, _ = ev.evaluate_items(items, budget, "stress_personalities")
                    m = compute_public_metrics(rlist)
                    stress_rows.append({
                        "arm_label": label,
                        "policy": pname,
                        "mode": "fair_practice",
                        "variant": var,
                        "battles": m["battles"],
                        "wins": m["wins"],
                        "losses": m["losses"],
                        "win_rate": m["win_rate"],
                        "wilson_ci95": _wilson(m["wins"], m["battles"]),
                        "avg_turns_in_wins": m["avg_turns_in_wins"],
                        "fallbacks": m["fallbacks"],
                    })
                # Separate official runner->policy boss redirect
                r_items = [("runner_policy_redirect", tm, "public", s, pname, pdict) for s in stress_seeds]
                rlist, _, _, _ = ev.evaluate_items(r_items, budget, "stress_policy_boss_redirect")
                m = compute_public_metrics(rlist)
                stress_rows.append({
                    "arm_label": label,
                    "policy": pname,
                    "mode": "runner_policy_redirect",
                    "variant": "policy (Giratina boss)",
                    "battles": m["battles"],
                    "wins": m["wins"],
                    "losses": m["losses"],
                    "win_rate": m["win_rate"],
                    "wilson_ci95": _wilson(m["wins"], m["battles"]),
                    "avg_turns_in_wins": m["avg_turns_in_wins"],
                    "fallbacks": m["fallbacks"],
                })

            json_atomic(holdout_ckpt, {
                "holdout_results": holdout_results,
                "stress_rows": stress_rows,
                "roster_rows": roster_rows,
            })
    finally:
        ev.close()

    # Task 13: Standalone Policy Export + 50-Battle Live Sandbox Verification
    sb_report = run_sandbox_verification(champ["team"], champ["policy"], champ["params"], budget)

    # Sort leaderboards and write all required CSV / JSON artifacts
    holdout_sorted = sorted(holdout_results, key=lambda x: x["fitness_F"], reverse=True)
    canon_lb = [
        {
            "arm_label": r["arm_label"],
            "policy": r["policy"],
            "fitness_F": r["fitness_F"],
            "battles": r["canonical"]["battles"],
            "wins": r["canonical"]["wins"],
            "losses": r["canonical"]["losses"],
            "macro_mean": r["canonical"]["macro_mean"],
            "q10_roster": r["canonical"]["q10_roster"],
            "worst_roster": r["canonical"]["worst_roster"],
            "stratified_se": r["canonical_uncertainty"]["stratified_macro_se"],
            "avg_turns_in_wins": r["canonical"]["avg_turns_in_wins"],
            "fallbacks": r["fallbacks"],
        }
        for r in holdout_sorted
    ]
    pub_lb = [
        {
            "arm_label": r["arm_label"],
            "policy": r["policy"],
            "battles": r["public"]["battles"],
            "wins": r["public"]["wins"],
            "losses": r["public"]["losses"],
            "win_rate": r["public"]["win_rate"],
            "wilson_lo": r["public_wilson_ci95"][0],
            "wilson_hi": r["public_wilson_ci95"][1],
            "avg_turns_in_wins": r["public"]["avg_turns_in_wins"],
            "fallbacks": r["public"]["fallbacks"],
        }
        for r in sorted(holdout_results, key=lambda x: x["public"]["win_rate"], reverse=True)
    ]

    _write_csv(PHASE8 / "canonical_leaderboard.csv", canon_lb)
    _write_csv(PHASE8 / "public_leaderboard.csv", pub_lb)
    _write_csv(PHASE8 / "policy_boss_stress_test.csv", stress_rows)
    _write_csv(PHASE8 / "roster_performance.csv", roster_rows)

    json_atomic(PHASE8 / "final_holdout_results.json", {
        "engine_hash": UPDATED_ENGINE_HASH,
        "holdout_schedule": "84 rosters x 6 configs x 4 seeds = 2,016 canonical + 200 public fair per arm",
        "arms": holdout_sorted,
        "stress_tests": stress_rows,
    })

    champ_holdout = next(r for r in holdout_results if r["arm_label"].startswith("phase8_champion + "))
    json_atomic(PHASE8 / "champion_metrics.json", {
        "engine_hash": UPDATED_ENGINE_HASH,
        "champion_team": champ,
        "champion_policy_file": str(PHASE8 / "champion_policy.py"),
        "champion_policy_sha256": sb_report["policy_sha256"],
        "holdout_performance": champ_holdout,
        "sandbox_verification": sb_report,
        "budget_final": json.loads((PHASE8 / "simulation_ledger.json").read_text(encoding="utf-8")),
    })

    plots = generate_plots(holdout_sorted, roster_rows)
    return {
        "canon_leaderboard": canon_lb,
        "public_leaderboard": pub_lb,
        "sandbox_parity": f"{sb_report['parity_matches']}/{sb_report['parity_decisions']}",
        "sandbox_fallbacks": sb_report["fallbacks"],
        "plots": plots,
        "budget_used": budget.used,
    }


if __name__ == "__main__":
    print(json.dumps(run_finalize(), indent=2))
