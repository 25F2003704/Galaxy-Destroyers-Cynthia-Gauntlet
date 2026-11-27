"""Phase 7 budgeted experimental pipeline: Stages 1-6.

Executes policy screening (P0-P6 + organizer references), component ablations,
parameter optimization, independent validation selection, untouched holdout
evaluation, multi-personality and official policy-redirect comparisons, and
surrogate team-archive data collection under strict 40,000-invocation and
60-minute wall-clock caps.
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.phase7_canonical import ensure_phase7_banks
from src.phase7_common import (
    PHASE7,
    ROOT,
    SEED_MANIFEST,
    Phase7Budget,
    json_atomic,
    load_player_archive,
    write_seed_manifest,
)
from src.phase7_policies import Phase7Params
from src.phase7_runner import Phase7Evaluator
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, UpdatedEngineAdapter, digest


def compute_metrics(rows: list[dict[str, Any]], configs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"battles": 0, "wins": 0, "win_rate": 0.0}
    wins = sum(1 for r in rows if r["result"] == "win")
    win_turns = [r["turns"] for r in rows if r["result"] == "win"]
    fallbacks = sum(r.get("fallback_count", 0) for r in rows)
    out: dict[str, Any] = {
        "battles": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate": round(wins / n, 5),
        "avg_turns_in_wins": round(sum(win_turns) / len(win_turns), 3) if win_turns else None,
        "mean_enemy_kos": round(sum(r["enemy_kos"] for r in rows) / n, 3),
        "fallbacks": fallbacks,
    }
    if configs is not None:
        by_roster = defaultdict(list)
        by_behavior = defaultdict(list)
        by_family = defaultdict(list)
        for r, c in zip(rows, configs):
            w = 1.0 if r["result"] == "win" else 0.0
            by_roster["|".join(sorted(c["roster"]))].append(w)
            by_behavior[c["behavior"]].append(w)
            by_family[c["moveset_family"]].append(w)
        r_rates = sorted(sum(v) / len(v) for v in by_roster.values())
        if r_rates:
            pos = 0.10 * (len(r_rates) - 1)
            lo = int(pos)
            hi = min(len(r_rates) - 1, lo + 1)
            q10 = r_rates[lo] + (r_rates[hi] - r_rates[lo]) * (pos - lo)
            macro = sum(r_rates) / len(r_rates)
            worst = r_rates[0]
        else:
            macro = q10 = worst = 0.0
        out["macro_mean"] = round(macro, 5)
        out["q10_roster"] = round(q10, 5)
        out["worst_roster"] = round(worst, 5)
        out["robust_J"] = round(0.70 * macro + 0.20 * q10 + 0.10 * worst, 5)
        out["by_behavior"] = {k: round(sum(v) / len(v), 5) for k, v in sorted(by_behavior.items())}
        out["by_family"] = {k: round(sum(v) / len(v), 5) for k, v in sorted(by_family.items())}
    return out


def eval_policy_on_teams(
    ev: Phase7Evaluator,
    budget: Phase7Budget,
    teams: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    canon_seed_base: int,
    public_seeds: list[int],
    policy_name: str,
    params_dict: dict[str, Any] | None,
    category: str,
) -> dict[str, Any]:
    """Evaluate one policy across a list of teams on canonical configs + public seeds."""
    canon_items = []
    pub_items = []
    for t in teams:
        for ci, cfg in enumerate(configs):
            canon_items.append(("canonical", t["team"], cfg, canon_seed_base + ci, policy_name, params_dict))
        for s in public_seeds:
            pub_items.append(("fair_public", t["team"], "public", s, policy_name, params_dict))

    c_res, c_wall, c_uncached = ev.evaluate_items(canon_items, budget, category)
    p_res, p_wall, p_uncached = ev.evaluate_items(pub_items, budget, category) if pub_items else ([], 0.0, 0)

    per_team = []
    c_stride = len(configs)
    p_stride = len(public_seeds)
    for ti, t in enumerate(teams):
        c_slice = c_res[ti * c_stride : (ti + 1) * c_stride]
        p_slice = p_res[ti * p_stride : (ti + 1) * p_stride] if p_stride else []
        cm = compute_metrics(c_slice, configs)
        pm = compute_metrics(p_slice) if p_slice else {"win_rate": None, "avg_turns_in_wins": None, "battles": 0, "wins": 0, "fallbacks": 0}
        per_team.append({
            "team": t["name"],
            "architecture": t["architecture"],
            "canonical": cm,
            "public": pm,
        })

    agg_canon = compute_metrics(c_res, configs * len(teams))
    agg_pub = compute_metrics(p_res) if p_res else {"win_rate": None, "avg_turns_in_wins": None, "battles": 0, "wins": 0, "fallbacks": 0}
    mean_j = round(sum(x["canonical"]["robust_J"] for x in per_team) / len(per_team), 5)
    mean_macro = round(sum(x["canonical"]["macro_mean"] for x in per_team) / len(per_team), 5)
    mean_q10 = round(sum(x["canonical"]["q10_roster"] for x in per_team) / len(per_team), 5)
    mean_worst = round(sum(x["canonical"]["worst_roster"] for x in per_team) / len(per_team), 5)

    return {
        "policy": policy_name,
        "params": params_dict or {},
        "teams_count": len(teams),
        "objective_J": mean_j,
        "canonical_macro": mean_macro,
        "canonical_q10": mean_q10,
        "canonical_worst": mean_worst,
        "canonical_agg": agg_canon,
        "public_agg": agg_pub,
        "per_team": per_team,
        "uncached_battles": c_uncached + p_uncached,
        "wall_seconds": round(c_wall + p_wall, 3),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def run_pipeline() -> dict[str, Any]:
    PHASE7.mkdir(parents=True, exist_ok=True)
    (PHASE7 / "checkpoints").mkdir(exist_ok=True)
    write_seed_manifest()

    adapter = UpdatedEngineAdapter(cache_path=PHASE7 / "phase7_eval_cache.sqlite")
    banks = ensure_phase7_banks(adapter)
    archive = load_player_archive(adapter)
    adapter.close()

    budget = Phase7Budget()
    ev = Phase7Evaluator(workers=10)

    blocks = SEED_MANIFEST["phase7_disjoint_blocks"]
    train_84 = banks["training"]["configurations"][:84]  # 1 config per all 84 rosters
    train_168 = banks["training"]["configurations"]  # all 168 configs (2 per roster)
    valid_252 = banks["validation"]["configurations"]  # all 252 configs (3 per roster)
    holdout_336 = banks["holdout"]["configurations"]  # all 336 configs (4 per roster)

    pub_train = list(range(blocks["public_train_seeds"]["start"], blocks["public_train_seeds"]["start"] + 40))
    pub_valid = list(range(blocks["public_valid_seeds"]["start"], blocks["public_valid_seeds"]["start"] + 60))
    pub_holdout = list(range(blocks["public_holdout_seeds"]["start"], blocks["public_holdout_seeds"]["start"] + 100))

    train_seed_base = blocks["canonical_train_battle_seeds"]["start"]
    valid_seed_base = blocks["canonical_valid_battle_seeds"]["start"]
    holdout_seed_base = blocks["canonical_holdout_battle_seeds"]["start"]

    # Four diverse core teams for ablations / tuning / validation / holdout
    core_names = {"phase2_champion", "phase3_champion", "run_1000_eval_team", "phase2_fast_offense_04"}
    core_teams = [t for t in archive if t["name"] in core_names]

    try:
        # ------------------------------------------------------------------
        # Stage 1: Policy Family Screen across all 8 archive teams
        # ------------------------------------------------------------------
        s1_ckpt = PHASE7 / "checkpoints" / "stage1_screen.json"
        if s1_ckpt.is_file():
            stage1 = json.loads(s1_ckpt.read_text(encoding="utf-8"))
        else:
            stage1_rows = []
            for pname in ("P0", "P1", "org_example", "org_best", "P2", "P3", "P4", "P5", "P6"):
                pdict = Phase7Params().to_dict() if pname in ("P2", "P3", "P4", "P5", "P6") else None
                r = eval_policy_on_teams(ev, budget, archive, train_84, train_seed_base, pub_train, pname, pdict, "stage1_screen")
                stage1_rows.append(r)
            stage1_rows.sort(key=lambda x: x["objective_J"], reverse=True)
            stage1 = {"stage": "stage1_screen", "rows": stage1_rows, "budget_used": budget.used}
            json_atomic(s1_ckpt, stage1)

        # ------------------------------------------------------------------
        # Stage 2: Component Ablation Study on 4 core teams
        # ------------------------------------------------------------------
        s2_ckpt = PHASE7 / "checkpoints" / "stage2_ablations.json"
        if s2_ckpt.is_file():
            stage2 = json.loads(s2_ckpt.read_text(encoding="utf-8"))
        else:
            ablation_specs = [
                ("P3_risk_adjusted_base", "P3", Phase7Params(threat_mode="risk_adjusted")),
                ("P3_threat_worst_case", "P3", Phase7Params(threat_mode="worst_case")),
                ("P3_threat_mean", "P3", Phase7Params(threat_mode="mean")),
                ("P3_threat_upper_q85", "P3", Phase7Params(threat_mode="upper_q85")),
                ("P3_no_priority", "P3", Phase7Params(priority_weight=0.0)),
                ("P3_no_counter_preserve", "P3", Phase7Params(counter_preserve_weight=0.0)),
                ("P3_no_pp_penalty", "P3", Phase7Params(pp_low_penalty=0.0)),
                ("P3_no_cycle_guard", "P3", Phase7Params(switch_hysteresis=0.0)),
                ("P6_2ply_base", "P6", Phase7Params(adaptive_use_two_ply=True)),
                ("P6_1ply_only", "P6", Phase7Params(adaptive_use_two_ply=False)),
                ("P6_risk_neutral", "P6", Phase7Params(risk_aversion=0.0, catastrophic_penalty=0.0)),
            ]
            ab_rows = []
            for label, pname, pobj in ablation_specs:
                res = eval_policy_on_teams(ev, budget, core_teams, train_84, train_seed_base, pub_train, pname, pobj.to_dict(), "stage2_ablation")
                res["ablation_label"] = label
                ab_rows.append(res)
            stage2 = {"stage": "stage2_ablations", "rows": ab_rows, "budget_used": budget.used}
            json_atomic(s2_ckpt, stage2)

        # ------------------------------------------------------------------
        # Stage 3: Derivative-Free Parameter Optimization (Successive Halving)
        # ------------------------------------------------------------------
        s3_ckpt = PHASE7 / "checkpoints" / "stage3_tuning.json"
        if s3_ckpt.is_file():
            stage3 = json.loads(s3_ckpt.read_text(encoding="utf-8"))
        else:
            # Pick top 2 Phase 7 trainable architectures from Stage 1 (among P2..P6)
            trainable = [r for r in stage1["rows"] if r["policy"] in ("P2", "P3", "P4", "P5", "P6")]
            arch_a = trainable[0]["policy"]
            arch_b = trainable[1]["policy"]

            rng = random.Random(700313)
            base = Phase7Params()
            candidates: list[tuple[str, str, Phase7Params]] = [
                (f"{arch_a}_default", arch_a, base),
                (f"{arch_b}_default", arch_b, base),
                # Targeted coordinate variations informed by domain structure
                (f"{arch_a}_low_switch", arch_a, Phase7Params(switch_cost=0.18, switch_gain_margin=0.28, risk_aversion=0.18)),
                (f"{arch_a}_mean_threat", arch_a, Phase7Params(threat_mode="mean", risk_aversion=0.15, ko_opp_reward=1.55)),
                (f"{arch_a}_q85_agg", arch_a, Phase7Params(threat_mode="upper_q85", ko_opp_reward=1.60, own_hp_weight=0.70, switch_gain_margin=0.24)),
                (f"{arch_b}_low_switch", arch_b, Phase7Params(switch_cost=0.18, switch_gain_margin=0.28, risk_aversion=0.18)),
                (f"{arch_b}_fast_margin", arch_b, Phase7Params(adaptive_margin=0.45, ko_opp_reward=1.55, risk_aversion=0.20)),
                (f"{arch_b}_risk_mean", arch_b, Phase7Params(threat_mode="mean", risk_aversion=0.15, switch_gain_margin=0.25)),
            ]
            while len(candidates) < 12:
                arch = arch_a if len(candidates) % 2 == 0 else arch_b
                tmode = rng.choice(["mean", "risk_adjusted", "upper_q85"])
                p = Phase7Params(
                    threat_mode=tmode,
                    agg_mix=round(rng.uniform(0.50, 0.85), 3),
                    risk_aversion=round(rng.uniform(0.08, 0.38), 3),
                    ko_opp_reward=round(rng.uniform(1.15, 1.85), 3),
                    ko_own_penalty=round(rng.uniform(0.95, 1.65), 3),
                    own_hp_weight=round(rng.uniform(0.60, 1.10), 3),
                    switch_cost=round(rng.uniform(0.08, 0.24), 3),
                    switch_gain_margin=round(rng.uniform(0.12, 0.34), 3),
                    counter_preserve_weight=round(rng.uniform(0.10, 0.36), 3),
                    priority_weight=round(rng.uniform(0.06, 0.22), 3),
                    catastrophic_penalty=round(rng.uniform(0.15, 0.50), 3),
                )
                candidates.append((f"{arch}_rand_{len(candidates):02d}", arch, p))

            # Halving Step A: screen all 12 on 4 core teams x 84 training configs (no public yet)
            halving_a = []
            for cname, arch, pobj in candidates:
                res = eval_policy_on_teams(ev, budget, core_teams, train_84, train_seed_base, [], arch, pobj.to_dict(), "stage3_tune_a")
                res["candidate_name"] = cname
                halving_a.append(res)
            halving_a.sort(key=lambda x: x["objective_J"], reverse=True)

            # Halving Step B: promote top 4 to full 168 canonical training configs + 40 public training seeds
            halving_b = []
            for item in halving_a[:4]:
                res = eval_policy_on_teams(ev, budget, core_teams, train_168, train_seed_base, pub_train, item["policy"], item["params"], "stage3_tune_b")
                res["candidate_name"] = item["candidate_name"]
                halving_b.append(res)
            halving_b.sort(key=lambda x: x["objective_J"], reverse=True)
            stage3 = {
                "stage": "stage3_tuning",
                "screen_a": halving_a,
                "promoted_b": halving_b,
                "budget_used": budget.used,
            }
            json_atomic(s3_ckpt, stage3)

        # ------------------------------------------------------------------
        # Stage 4: Independent Validation Selection (Validation Bank 252 + 60 Public)
        # ------------------------------------------------------------------
        s4_ckpt = PHASE7 / "checkpoints" / "stage4_validation.json"
        if s4_ckpt.is_file():
            stage4 = json.loads(s4_ckpt.read_text(encoding="utf-8"))
        else:
            # Deduplicate top candidates from Stage 3 + default P3/P6 for clean validation comparison
            val_candidates: list[tuple[str, str, dict[str, Any]]] = []
            seen_sig = set()
            for item in stage3["promoted_b"]:
                sig = (item["policy"], digest(item["params"]))
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    val_candidates.append((item["candidate_name"], item["policy"], item["params"]))
            for pname in ("P3", "P6", "P2"):
                pdict = Phase7Params().to_dict()
                sig = (pname, digest(pdict))
                if sig not in seen_sig and len(val_candidates) < 5:
                    seen_sig.add(sig)
                    val_candidates.append((f"{pname}_default", pname, pdict))

            val_rows = []
            for cname, pname, pdict in val_candidates[:4]:
                res = eval_policy_on_teams(ev, budget, core_teams, valid_252, valid_seed_base, pub_valid, pname, pdict, "stage4_validation")
                res["candidate_name"] = cname
                val_rows.append(res)
            val_rows.sort(key=lambda x: (x["objective_J"], -(x["canonical_agg"]["avg_turns_in_wins"] or 999)), reverse=True)

            # Freeze selected finalists before touching holdout
            best_cand = val_rows[0]
            robust_cand = max(val_rows, key=lambda x: (0.5 * x["canonical_q10"] + 0.5 * x["canonical_worst"], x["objective_J"]))
            # Fast candidate: prefer P2 or P3 among validated, or best P3/P6 if no P2
            fast_pool = [r for r in val_rows if r["policy"] in ("P2", "P3")] or val_rows
            fast_cand = max(fast_pool, key=lambda x: x["objective_J"])

            stage4 = {
                "stage": "stage4_validation",
                "rows": val_rows,
                "frozen_best": {"candidate_name": best_cand["candidate_name"], "policy": best_cand["policy"], "params": best_cand["params"]},
                "frozen_robust": {"candidate_name": robust_cand["candidate_name"], "policy": robust_cand["policy"], "params": robust_cand["params"]},
                "frozen_fast": {"candidate_name": fast_cand["candidate_name"], "policy": fast_cand["policy"], "params": fast_cand["params"]},
                "budget_used": budget.used,
            }
            json_atomic(s4_ckpt, stage4)

        # ------------------------------------------------------------------
        # Stage 5: Untouched Independent Final Holdout + Personalities + Redirect
        # ------------------------------------------------------------------
        s5_ckpt = PHASE7 / "checkpoints" / "stage5_holdout.json"
        if s5_ckpt.is_file():
            stage5 = json.loads(s5_ckpt.read_text(encoding="utf-8"))
        else:
            fb = stage4["frozen_best"]
            fr = stage4["frozen_robust"]
            ff = stage4["frozen_fast"]

            holdout_arms: list[tuple[str, str, dict[str, Any] | None]] = [
                ("P0_updated_baseline", "P0", None),
                ("P1_adapted_v2", "P1", None),
                ("org_best_ref", "org_best", None),
                (f"phase7_best ({fb['candidate_name']})", fb["policy"], fb["params"]),
            ]
            # Add distinct fast/robust finalist if different from best
            seen_h = {(fb["policy"], digest(fb["params"]))}
            for tag, spec in (("phase7_fast", ff), ("phase7_robust", fr)):
                sig = (spec["policy"], digest(spec["params"]))
                if sig not in seen_h:
                    seen_h.add(sig)
                    holdout_arms.append((f"{tag} ({spec['candidate_name']})", spec["policy"], spec["params"]))
            if len(holdout_arms) < 5:
                holdout_arms.append(("P2_calibrated_greedy", "P2", Phase7Params().to_dict()))

            holdout_rows = []
            for label, pname, pdict in holdout_arms:
                res = eval_policy_on_teams(ev, budget, core_teams, holdout_336, holdout_seed_base, pub_holdout, pname, pdict, "stage5_holdout")
                res["arm_label"] = label
                holdout_rows.append(res)

            # Public practice personality variants (offensive, defensive, speed, status) on 2 key teams x 50 seeds
            pers_teams = [t for t in core_teams if t["name"] in ("phase2_champion", "phase3_champion")]
            pers_seeds = pub_holdout[:50]
            pers_rows = []
            for label, pname, pdict in [
                ("P0_updated_baseline", "P0", None),
                ("P1_adapted_v2", "P1", None),
                ("org_best_ref", "org_best", None),
                (f"phase7_best ({fb['candidate_name']})", fb["policy"], fb["params"]),
            ]:
                for var in ("public", "offensive", "defensive", "speed", "status"):
                    items = [("fair_public", t["team"], var, s, pname, pdict) for t in pers_teams for s in pers_seeds]
                    rlist, _, _ = ev.evaluate_items(items, budget, "stage5_personalities")
                    m = compute_metrics(rlist)
                    m.update({"arm_label": label, "variant": var})
                    pers_rows.append(m)

            # Separate official runner->policy redirect comparison (public -> policy boss mode)
            redir_rows = []
            for label, pname, pdict in [
                ("P1_adapted_v2", "P1", None),
                ("org_best_ref", "org_best", None),
                (f"phase7_best ({fb['candidate_name']})", fb["policy"], fb["params"]),
            ]:
                items = [("runner_policy_redirect", t["team"], "public", s, pname, pdict) for t in pers_teams for s in pers_seeds]
                rlist, _, _ = ev.evaluate_items(items, budget, "stage5_policy_redirect")
                m = compute_metrics(rlist)
                m.update({"arm_label": label, "variant": "policy (redirect)"})
                redir_rows.append(m)

            stage5 = {
                "stage": "stage5_holdout",
                "holdout_rows": holdout_rows,
                "personality_rows": pers_rows,
                "policy_redirect_rows": redir_rows,
                "budget_used": budget.used,
            }
            json_atomic(s5_ckpt, stage5)

        # ------------------------------------------------------------------
        # Stage 6: Additional Diverse Teams for Task 9 Surrogate Validation
        # ------------------------------------------------------------------
        s6_ckpt = PHASE7 / "checkpoints" / "stage6_surrogate_teams.json"
        if s6_ckpt.is_file():
            stage6 = json.loads(s6_ckpt.read_text(encoding="utf-8"))
        else:
            # Collect up to 12 additional distinct teams from phase2/phase3 archives & examples
            existing_hashes = {t["team_hash"] for t in archive}
            extra_teams: list[dict[str, Any]] = []
            adapter2 = UpdatedEngineAdapter(cache_path=PHASE7 / "phase7_eval_cache.sqlite", verify=False)
            try:
                cand_sources: list[tuple[str, list[dict[str, Any]]]] = []
                for p in sorted((ROOT / "results" / "best_teams").glob("team_*.json")):
                    cand_sources.append((f"phase2_{p.stem}", json.loads(p.read_text(encoding="utf-8"))))
                top20 = json.loads((ROOT / "results" / "phase3" / "top_20_teams.json").read_text(encoding="utf-8"))
                for x in top20:
                    cand_sources.append((f"phase3_r{x['rank']:02d}", x["team"]))
                ex = json.loads((UPDATED_DIR / "examples/team_example.json").read_text(encoding="utf-8"))["pokemon"]
                cand_sources.append(("org_team_example", ex))
                for tname, raw_t in cand_sources:
                    parsed = adapter2._runner.parse_team(raw_t)
                    ok, _ = adapter2.validate_team(parsed)
                    th = digest(parsed)
                    if ok and th not in existing_hashes:
                        existing_hashes.add(th)
                        extra_teams.append({
                            "name": tname,
                            "architecture": "archive_extra",
                            "cost": adapter2.team_cost(parsed),
                            "team": parsed,
                            "team_hash": th,
                        })
                    if len(extra_teams) >= 12:
                        break
            finally:
                adapter2.close()

            fb = stage4["frozen_best"]
            extra_res = eval_policy_on_teams(
                ev, budget, extra_teams, train_84, train_seed_base, [], fb["policy"], fb["params"], "stage6_surrogate"
            )
            stage6 = {"stage": "stage6_surrogate_teams", "extra_teams": extra_teams, "eval": extra_res, "budget_used": budget.used}
            json_atomic(s6_ckpt, stage6)

        # Save consolidated CSVs and JSON
        summary = {
            "engine_hash": UPDATED_ENGINE_HASH,
            "budget_used": budget.used,
            "budget_limit": budget.limit,
            "elapsed_seconds": round(budget.elapsed_seconds, 2),
            "budget_by_category": budget.by_category,
            "stage1": stage1,
            "stage2": stage2,
            "stage3": stage3,
            "stage4": stage4,
            "stage5": stage5,
            "stage6_team_count": len(archive) + len(stage6["extra_teams"]),
        }
        json_atomic(PHASE7 / "phase7_summary.json", summary)

        # Write policy_leaderboard.csv from holdout + validation
        lb_rows = []
        for r in stage5["holdout_rows"]:
            lb_rows.append({
                "split": "holdout_untouched",
                "label": r["arm_label"],
                "policy": r["policy"],
                "objective_J": r["objective_J"],
                "canonical_macro": r["canonical_macro"],
                "canonical_q10": r["canonical_q10"],
                "canonical_worst": r["canonical_worst"],
                "canonical_avg_win_turns": r["canonical_agg"]["avg_turns_in_wins"],
                "public_win_rate": r["public_agg"]["win_rate"],
                "public_avg_win_turns": r["public_agg"]["avg_turns_in_wins"],
                "fallbacks": r["canonical_agg"]["fallbacks"] + r["public_agg"]["fallbacks"],
            })
        for r in stage4["rows"]:
            lb_rows.append({
                "split": "validation",
                "label": r["candidate_name"],
                "policy": r["policy"],
                "objective_J": r["objective_J"],
                "canonical_macro": r["canonical_macro"],
                "canonical_q10": r["canonical_q10"],
                "canonical_worst": r["canonical_worst"],
                "canonical_avg_win_turns": r["canonical_agg"]["avg_turns_in_wins"],
                "public_win_rate": r["public_agg"]["win_rate"],
                "public_avg_win_turns": r["public_agg"]["avg_turns_in_wins"],
                "fallbacks": r["canonical_agg"]["fallbacks"] + r["public_agg"]["fallbacks"],
            })
        for r in stage1["rows"]:
            lb_rows.append({
                "split": "train_screen_8teams",
                "label": r["policy"],
                "policy": r["policy"],
                "objective_J": r["objective_J"],
                "canonical_macro": r["canonical_macro"],
                "canonical_q10": r["canonical_q10"],
                "canonical_worst": r["canonical_worst"],
                "canonical_avg_win_turns": r["canonical_agg"]["avg_turns_in_wins"],
                "public_win_rate": r["public_agg"]["win_rate"],
                "public_avg_win_turns": r["public_agg"]["avg_turns_in_wins"],
                "fallbacks": r["canonical_agg"]["fallbacks"] + r["public_agg"]["fallbacks"],
            })
        write_csv(PHASE7 / "policy_leaderboard.csv", lb_rows)

        ab_csv = [
            {
                "ablation_label": r["ablation_label"],
                "policy": r["policy"],
                "objective_J": r["objective_J"],
                "canonical_macro": r["canonical_macro"],
                "canonical_q10": r["canonical_q10"],
                "canonical_worst": r["canonical_worst"],
                "public_win_rate": r["public_agg"]["win_rate"],
                "avg_win_turns": r["canonical_agg"]["avg_turns_in_wins"],
                "fallbacks": r["canonical_agg"]["fallbacks"] + r["public_agg"]["fallbacks"],
            }
            for r in stage2["rows"]
        ]
        write_csv(PHASE7 / "ablation_results.csv", ab_csv)

        json_atomic(PHASE7 / "policy_parameters.json", {
            "engine_hash": UPDATED_ENGINE_HASH,
            "objective_formula": "0.70*macro_mean + 0.20*q10_roster + 0.10*worst_roster",
            "frozen_best": stage4["frozen_best"],
            "frozen_robust": stage4["frozen_robust"],
            "frozen_fast": stage4["frozen_fast"],
        })
        return summary
    finally:
        ev.close()


if __name__ == "__main__":
    out = run_pipeline()
    print(json.dumps({
        "budget_used": out["budget_used"],
        "elapsed_seconds": out["elapsed_seconds"],
        "stage1_top3": [(r["policy"], r["objective_J"]) for r in out["stage1"]["rows"][:3]],
        "stage4_top3": [(r["candidate_name"], r["objective_J"]) for r in out["stage4"]["rows"][:3]],
        "stage5_holdout": [(r["arm_label"], r["objective_J"], r["canonical_macro"], r["public_agg"]["win_rate"]) for r in out["stage5"]["holdout_rows"]],
    }, indent=2))
