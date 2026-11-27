"""Task 2: Policy-specific Pokemon & moveset intelligence for P2_mean_threat.

Evaluates all team-eligible Gen 4 species against CANONICAL_POOL using
ExactDamageModel, CalibratedOpponentModel, and P2_mean_threat survival/KO/
priority/drain/recoil/forced-replacement utilities without touching private data.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.phase7_common import PHASE7, json_atomic
from src.phase7_damage_model import FIXED_DAMAGE_MOVES, OHKO_MOVES, ExactDamageModel, turn_order_probs
from src.phase7_opponent_model import CANONICAL_POOL, CalibratedOpponentModel
from src.phase7_policies import Phase7Params, Phase7PolicyEngine
from src.phase8_common import PHASE8
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, ensure_updated_imports


FOCUS_SPECIES = (
    "slaking",
    "garchomp",
    "mamoswine",
    "weavile",
    "gyarados",
    "gallade",
    "kadabra",
    "alakazam",
    "starmie",
    "rhydon",
    "rhyperior",
    "sceptile",
    "tangrowth",
)


def _load_p2_params() -> Phase7Params:
    p7_path = PHASE7 / "policy_parameters.json"
    if p7_path.is_file():
        doc = json.loads(p7_path.read_text(encoding="utf-8"))
        return Phase7Params(**doc["frozen_best"]["params"])
    return Phase7Params(threat_mode="mean", ko_opp_reward=1.55, risk_aversion=0.15)


def build_p2_intelligence() -> dict[str, Any]:
    ensure_updated_imports()
    from engine.data import is_move_supported, load_all

    data = load_all(UPDATED_DIR / "cynthia_data")
    dm = ExactDamageModel.from_updated_data(data)
    om = CalibratedOpponentModel(dm)
    pe = Phase7PolicyEngine(dm, om)
    params = _load_p2_params()

    # Precompute canonical opponent threat profiles per target species
    opp_info = {}
    for osp in CANONICAL_POOL:
        opk = dm.pokemon[osp]
        opp_info[osp] = {
            "hp": opk.stats["hp"],
            "spe": opk.stats["spe"],
            "types": opk.types,
        }

    eligible_rows: list[dict[str, Any]] = []
    candidates_map: dict[str, list[dict[str, Any]]] = {}
    legal_moves_map: dict[str, list[str]] = {}

    for sp in sorted(data.pokemon.keys()):
        raw_p = data.pokemon[sp]
        if not raw_p.is_default_form or raw_p.is_legendary or raw_p.is_mythical:
            continue
        # Supported legal Gen 4 moves for player
        legal = sorted(
            mid
            for mid in data.learnsets.get(sp, set())
            if mid in data.moves and data.moves[mid].learnable_in_gen4 and is_move_supported(data.moves[mid])
        )
        if len(legal) < 4:
            continue

        cp = dm.pokemon[sp]
        own_hp = max(1, cp.stats["hp"])
        own_spe = cp.stats["spe"]
        cost = cp.cost

        # Threat from each canonical species against `sp`
        opp_dists = {}
        for osp in CANONICAL_POOL:
            ents, tsum = om.action_distribution(
                opp_species=osp,
                opp_known_moves=[],
                opp_stages=None,
                opp_status=None,
                target_species=sp,
                target_cur_hp=own_hp,
                target_stages=None,
                agg_mix=params.agg_mix,
            )
            opp_dists[osp] = (ents, tsum)

        # Evaluate each legal move across the 9 canonical opponents under P2_mean_threat mechanics
        move_profiles: dict[str, dict[str, Any]] = {}
        for mid in legal:
            mv = dm.moves[mid]
            per_opp_score: list[float] = []
            per_opp_ko: list[float] = []
            per_opp_exec: list[float] = []
            per_opp_dmg: list[float] = []
            se_hits = 0

            for osp in CANONICAL_POOL:
                o_hp = opp_info[osp]["hp"]
                o_spe = opp_info[osp]["spe"]
                ents, tsum = opp_dists[osp]
                met = dm.move_metrics(sp, mid, osp, o_hp, own_hp)
                p_first = (
                    sum(e["p_choose"] * turn_order_probs(own_spe, mv.priority, o_spe, int(e["metrics"]["priority"]))[0] for e in ents)
                    if ents
                    else turn_order_probs(own_spe, mv.priority, o_spe, 0)[0]
                )
                p_exec = p_first + (1.0 - p_first) * (1.0 - tsum["expected_ko_prob"])
                dmg_frac = met["expected_capped_damage"] / max(1, o_hp)
                ko_p = met["ko_prob"]
                avoided = (p_first * ko_p) * tsum["mean_threat"] * params.own_hp_weight

                sc = (
                    params.opp_hp_weight * dmg_frac * p_exec
                    + params.ko_opp_reward * ko_p * p_exec
                    + avoided
                    + params.priority_weight * max(0, mv.priority) * (0.25 if own_spe > o_spe else 1.0)
                    + params.drain_weight * min(1.0, met["expected_heal"] / own_hp) * p_exec
                    - params.recoil_weight * min(1.0, met["expected_recoil"] / own_hp) * p_exec
                )
                if met["sure_ko"] >= 1.0 and p_first >= 0.999:
                    sc += 1.25
                elif met["sure_ko"] >= 1.0:
                    sc += 0.55

                per_opp_score.append(sc)
                per_opp_ko.append(ko_p)
                per_opp_exec.append(p_exec)
                per_opp_dmg.append(dmg_frac)
                if dm.type_effectiveness(mv.move_type, opp_info[osp]["types"]) >= 2.0 and dmg_frac > 0.25:
                    se_hits += 1

            mean_sc = sum(per_opp_score) / len(CANONICAL_POOL)
            acc = (mv.accuracy if mv.accuracy is not None else 100) / 100.0
            sustain_bonus = (0.14 if mv.drain > 0 else (-0.12 if mv.drain < 0 else 0.0)) + (0.04 if mv.pp >= 10 else -0.04)
            move_profiles[mid] = {
                "move_id": mid,
                "category": mv.category,
                "type": mv.move_type,
                "power": mv.power,
                "acc": acc,
                "priority": mv.priority,
                "drain": mv.drain,
                "is_fixed": mid in FIXED_DAMAGE_MOVES,
                "is_ohko": mid in OHKO_MOVES,
                "per_opp_score": per_opp_score,
                "per_opp_ko": per_opp_ko,
                "per_opp_exec": per_opp_exec,
                "per_opp_dmg": per_opp_dmg,
                "mean_p2_score": mean_sc,
                "mean_ko": sum(per_opp_ko) / len(CANONICAL_POOL),
                "mean_exec": sum(per_opp_exec) / len(CANONICAL_POOL),
                "ko_speed_score": sum(s * (0.7 + 0.5 * k + 0.25 * ex) for s, k, ex in zip(per_opp_score, per_opp_ko, per_opp_exec)) / len(CANONICAL_POOL),
                "acc_score": mean_sc * (1.12 if acc >= 0.95 else (0.92 if acc >= 0.85 else 0.65)),
                "sustain_score": mean_sc + sustain_bonus,
                "se_hits": se_hits,
            }

        # Build diverse 4-move sets tailored for P2_mean_threat
        def _greedy_complement(key_fn) -> list[str]:
            # Greedily add moves maximizing canonical vector coverage: sum_i max_{m in S} val(m, i)
            best_vec = [0.0] * len(CANONICAL_POOL)
            chosen: list[str] = []
            rem = list(legal)
            while rem and len(chosen) < 4:
                best_m = None
                best_gain = -1e9
                for mid in rem:
                    mp = move_profiles[mid]
                    vec = key_fn(mp)
                    gain = sum(max(best_vec[i], vec[i]) - best_vec[i] for i in range(len(CANONICAL_POOL)))
                    # Tiny tie-break toward higher mean score and non-redundant types
                    gain += 0.04 * mp["mean_p2_score"] + (0.02 if all(dm.moves[x].move_type != mp["type"] for x in chosen) else 0.0)
                    if gain > best_gain or (gain == best_gain and mid < (best_m or "~")):
                        best_gain = gain
                        best_m = mid
                if best_m is None:
                    break
                chosen.append(best_m)
                rem.remove(best_m)
                bvec = key_fn(move_profiles[best_m])
                best_vec = [max(best_vec[i], bvec[i]) for i in range(len(CANONICAL_POOL))]
            return chosen

        raw_sets: list[tuple[str, list[str]]] = [
            ("p2_greedy_best", _greedy_complement(lambda mp: mp["per_opp_score"])),
            ("p2_ko_speed", _greedy_complement(lambda mp: [s * (0.7 + 0.5 * k + 0.25 * ex) for s, k, ex in zip(mp["per_opp_score"], mp["per_opp_ko"], mp["per_opp_exec"])])),
            ("p2_high_accuracy", _greedy_complement(lambda mp: [s * (1.15 if mp["acc"] >= 0.95 else (0.90 if mp["acc"] >= 0.85 else 0.60)) for s in mp["per_opp_score"]])),
            ("p2_mixed_coverage", _greedy_complement(lambda mp: [s * (1.18 if d > 0.45 else 0.95) for s, d in zip(mp["per_opp_score"], mp["per_opp_dmg"])])),
            ("p2_sustain_endgame", _greedy_complement(lambda mp: [max(0.0, s + (0.14 if mp["drain"] > 0 else (-0.12 if mp["drain"] < 0 else 0.0))) for s in mp["per_opp_score"]])),
        ]

        dedup_cands: list[dict[str, Any]] = []
        seen_sets: set[tuple[str, ...]] = set()
        for label, mlist in raw_sets:
            if len(mlist) != 4:
                continue
            sig = tuple(sorted(mlist))
            if sig in seen_sets:
                continue
            seen_sets.add(sig)
            dedup_cands.append({"label": label, "moves": mlist})

        # Ensure at least top-4 individual score moveset if somehow empty
        if not dedup_cands:
            top4 = [m for m, _ in sorted(move_profiles.items(), key=lambda x: (-x[1]["mean_p2_score"], x[0]))[:4]]
            dedup_cands.append({"label": "p2_fallback", "moves": top4})

        # Evaluate species metrics under its primary p2_greedy_best moveset
        primary_moves = dedup_cands[0]["moves"]
        cand_best_off = []
        cand_best_dmg = []
        cand_best_ko = []
        cand_best_exec = []
        cand_threat = []
        cand_opp_ko = []
        forced_rep_vals = []

        mon_template = {
            "index": 0,
            "species": sp,
            "current_hp": own_hp,
            "max_hp": own_hp,
            "fainted": False,
            "stat_stages": {},
            "status": None,
            "moves": [{"identifier": mid, "pp": max(1, dm.moves[mid].pp)} for mid in primary_moves],
        }
        dummy_obs = {"turn": 1, "battle_history": []}

        for oi, osp in enumerate(CANONICAL_POOL):
            best_m = max(primary_moves, key=lambda m: move_profiles[m]["per_opp_score"][oi])
            mp = move_profiles[best_m]
            cand_best_off.append(mp["per_opp_score"][oi])
            cand_best_dmg.append(min(1.25, mp["per_opp_dmg"][oi]))
            cand_best_ko.append(mp["per_opp_ko"][oi])
            cand_best_exec.append(mp["per_opp_exec"][oi])

            _, tsum = opp_dists[osp]
            cand_threat.append(tsum["mean_threat"])
            cand_opp_ko.append(tsum["expected_ko_prob"])

            opp_dummy = {"species": osp, "hp_percent": 100.0, "stat_stages": {}, "status": None, "known_moves": []}
            fval, _, _ = pe._evaluate_switch_target(mon_template, opp_dummy, 6, params, is_forced=True, obs=dummy_obs)
            forced_rep_vals.append(fval)

        mean_off = sum(cand_best_off) / len(CANONICAL_POOL)
        mean_dmg = sum(cand_best_dmg) / len(CANONICAL_POOL)
        mean_ko = sum(cand_best_ko) / len(CANONICAL_POOL)
        mean_exec = sum(cand_best_exec) / len(CANONICAL_POOL)
        mean_threat = sum(cand_threat) / len(CANONICAL_POOL)
        mean_opp_ko = sum(cand_opp_ko) / len(CANONICAL_POOL)
        mean_forced_rep = sum(forced_rep_vals) / len(CANONICAL_POOL)
        speed_win_frac = sum(1.0 for osp in CANONICAL_POOL if own_spe > opp_info[osp]["spe"]) / len(CANONICAL_POOL)
        phys_best = max((mp["mean_p2_score"] for mp in move_profiles.values() if mp["category"] == "physical"), default=0.0)
        spec_best = max((mp["mean_p2_score"] for mp in move_profiles.values() if mp["category"] == "special"), default=0.0)
        prio_cnt = sum(1 for mid in primary_moves if dm.moves[mid].priority > 0)
        has_drain = any(dm.moves[mid].drain > 0 for mid in primary_moves)
        has_recoil = any(dm.moves[mid].drain < 0 for mid in primary_moves)
        has_fixed = any(mid in FIXED_DAMAGE_MOVES for mid in primary_moves)
        has_ohko = any(mid in OHKO_MOVES for mid in primary_moves)

        # Overall P2 matchup strength balances offense, survival, KO speed, and threat resistance
        overall_strength = (
            0.52 * mean_off
            + 0.28 * max(0.0, 1.0 - mean_threat)
            + 0.20 * max(0.0, mean_exec - 0.35 * mean_opp_ko)
        )
        point_eff = overall_strength / max(1, cost)

        eligible_rows.append({
            "species": sp,
            "types": "/".join(cp.types),
            "cost": cost,
            "hp": cp.stats["hp"],
            "atk": cp.stats["atk"],
            "def": cp.stats["def"],
            "spa": cp.stats["spa"],
            "spd": cp.stats["spd"],
            "spe": own_spe,
            "speed_win_frac": round(speed_win_frac, 4),
            "mean_p2_offense": round(mean_off, 4),
            "mean_exp_dmg_frac": round(mean_dmg, 4),
            "mean_ko_prob": round(mean_ko, 4),
            "mean_exec_prob": round(mean_exec, 4),
            "mean_opp_threat": round(mean_threat, 4),
            "mean_opp_ko_prob": round(mean_opp_ko, 4),
            "survivability": round(max(0.0, 1.0 - mean_threat), 4),
            "forced_replace_utility": round(mean_forced_rep, 4),
            "phys_best_move_score": round(phys_best, 4),
            "spec_best_move_score": round(spec_best, 4),
            "has_priority": prio_cnt > 0,
            "has_drain": has_drain,
            "has_recoil": has_recoil,
            "has_fixed": has_fixed,
            "has_ohko": has_ohko,
            "overall_p2_strength": round(overall_strength, 5),
            "point_efficiency": round(point_eff, 5),
            "primary_moves": "|".join(primary_moves),
            "legal_moves_count": len(legal),
        })
        candidates_map[sp] = dedup_cands
        # Ranked individual moves for single-move mutation pool (top 14 by P2 score)
        legal_moves_map[sp] = [
            m for m, _ in sorted(move_profiles.items(), key=lambda x: (-x[1]["mean_p2_score"], x[0]))[:14]
        ]

    eligible_rows.sort(key=lambda r: (-r["overall_p2_strength"], r["cost"], r["species"]))
    for rank_i, row in enumerate(eligible_rows, 1):
        row["rank_strength"] = rank_i
    by_eff = sorted(eligible_rows, key=lambda r: (-r["point_efficiency"], -r["overall_p2_strength"]))
    eff_rank_map = {r["species"]: i + 1 for i, r in enumerate(by_eff)}
    for row in eligible_rows:
        row["rank_efficiency"] = eff_rank_map[row["species"]]

    PHASE8.mkdir(parents=True, exist_ok=True)
    csv_path = PHASE8 / "pokemon_rankings_p2.csv"
    fields = list(eligible_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(eligible_rows)

    json_atomic(PHASE8 / "candidate_movesets_p2.json", {
        "engine_hash": UPDATED_ENGINE_HASH,
        "policy": "P2_mean_threat",
        "eligible_species_count": len(eligible_rows),
        "candidates": candidates_map,
        "top_legal_moves": legal_moves_map,
    })

    by_sp = {r["species"]: r for r in eligible_rows}
    focus_table = [by_sp[sp] for sp in FOCUS_SPECIES if sp in by_sp]
    comparison = {
        "eligible_species_count": len(eligible_rows),
        "focus_species": focus_table,
        "top_15_strength": eligible_rows[:15],
        "top_15_point_efficiency": by_eff[:15],
        "top_low_cost_1_to_3": [r for r in by_eff if r["cost"] <= 3][:12],
        "top_mid_cost_4_to_8": [r for r in eligible_rows if 4 <= r["cost"] <= 8][:12],
        "top_carries_9_plus": [r for r in eligible_rows if r["cost"] >= 9][:12],
    }
    json_atomic(PHASE8 / "checkpoints" / "species_comparison_p2.json", comparison)
    return comparison


if __name__ == "__main__":
    out = build_p2_intelligence()
    print(json.dumps({
        "eligible_species": out["eligible_species_count"],
        "focus": [(r["species"], r["cost"], r["rank_strength"], r["overall_p2_strength"], r["point_efficiency"], r["primary_moves"]) for r in out["focus_species"]],
        "top10_strength": [(r["species"], r["cost"], r["overall_p2_strength"], r["mean_p2_offense"], r["survivability"], r["primary_moves"]) for r in out["top_15_strength"][:10]],
        "top10_low_cost": [(r["species"], r["cost"], r["overall_p2_strength"], r["point_efficiency"], r["primary_moves"]) for r in out["top_low_cost_1_to_3"][:10]],
    }, indent=2))
