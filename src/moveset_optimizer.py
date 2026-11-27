"""Generate policy-aware legal movesets and species performance rankings."""

from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine import baseline_policy  # noqa: E402
from engine.damage import is_ohko_move  # noqa: E402
from engine.data import GameData, Move  # noqa: E402
from engine.stats import calc_stats  # noqa: E402
from src.data_loader import RESULTS_DIR, get_data, legal_roster  # noqa: E402
from src.matchup import (  # noqa: E402
    PUBLIC_TEAM, _cynthia_choice, _get_data, baseline_choice, baseline_score,
    damage_metrics, _write_csv,
)

OHKO_IDS = {"guillotine", "horn-drill", "fissure", "sheer-cold"}


def _generalist_sample(roster: list[dict[str, Any]], count: int = 18) -> list[dict[str, Any]]:
    """Select a stable role/type-diverse pool of ordinary Gen 1-4 species."""
    public_ids = {x["species"] for x in PUBLIC_TEAM}
    pool = [x for x in roster if x["species"] not in public_ids]
    selected: dict[str, dict[str, Any]] = {}
    roles = [
        lambda p: calc_stats(_get_data().pokemon[p["species"]], 50, 31, 0)["spe"],
        lambda p: calc_stats(_get_data().pokemon[p["species"]], 50, 31, 0)["atk"],
        lambda p: calc_stats(_get_data().pokemon[p["species"]], 50, 31, 0)["spa"],
        lambda p: calc_stats(_get_data().pokemon[p["species"]], 50, 31, 0)["hp"] * calc_stats(_get_data().pokemon[p["species"]], 50, 31, 0)["def"],
        lambda p: calc_stats(_get_data().pokemon[p["species"]], 50, 31, 0)["hp"] * calc_stats(_get_data().pokemon[p["species"]], 50, 31, 0)["spd"],
        lambda p: -p["cost"],
    ]
    for key in roles:
        for mon in sorted(pool, key=lambda x: (-key(x), x["species"]))[:2]:
            selected[mon["species"]] = mon
    # Spread additional slots across the 17 Gen 4 types.
    for t in sorted({x["type1"] for x in pool} | {x["type2"] for x in pool if x["type2"]}):
        candidates = [x for x in pool if t in x["types"]]
        if candidates:
            mon = max(candidates, key=lambda x: (x["bst"], -x["cost"], x["species"]))
            selected[mon["species"]] = mon
    rng = random.Random(20261125)
    remaining = [x for x in pool if x["species"] not in selected]
    rng.shuffle(remaining)
    for mon in remaining:
        if len(selected) >= count:
            break
        selected[mon["species"]] = mon
    return list(selected.values())[:count]


def _targets(roster: list[dict[str, Any]]) -> list[dict[str, Any]]:
    data = _get_data()
    targets = []
    for item in PUBLIC_TEAM:
        mon = data.pokemon[item["species"]]
        targets.append({"species": item["species"], "public": True, "moves": item["moves"], "mon": mon})
    public_ids = {x["species"] for x in PUBLIC_TEAM}
    for entry in _generalist_sample(roster):
        if entry["species"] in public_ids:
            continue
        targets.append({
            "species": entry["species"], "public": False,
            "moves": entry["legal_moves"], "mon": data.pokemon[entry["species"]],
        })
    return targets


def _target_incoming(target: dict[str, Any], player: Any, data: GameData) -> dict[str, Any]:
    foe = target["mon"]
    if target["public"]:
        move = _cynthia_choice(foe, player, data)
        if move is None:
            # Cynthia switches before acting, so she deals no move damage this turn.
            return {
                "move": "switch", "expected_damage": 0.0,
                "one_move_ko_probability": 0.0, "two_move_ko_probability": 0.0,
                "expected_recoil": 0.0, "potential_drain": 0.0,
            }
    else:
        foe_moves = [data.moves[m] for m in target["moves"]]
        idx, _ = baseline_choice(foe_moves, foe.types, player.types)
        move = foe_moves[idx]
    return damage_metrics(foe.identifier, move.identifier, player.identifier, data) | {"move": move.identifier}


def _move_row(mon: Any, move: Move, target: dict[str, Any], incoming: dict[str, Any], data: GameData) -> dict[str, Any]:
    metrics = damage_metrics(mon.identifier, move.identifier, target["species"], data)
    score = baseline_score(move, mon.types, target["mon"].types, data.type_chart)
    mon_hp = calc_stats(mon, 50, 31, 0)["hp"]
    foe_hp = calc_stats(target["mon"], 50, 31, 0)["hp"]
    # This is an analytical objective, not a win-rate model. It rewards the
    # damage the baseline actually chooses, values KOs and survivability, and
    # deliberately gives no credit to unimplemented secondary effects.
    utility = (
        metrics["expected_damage"] / foe_hp
        + 0.10 * metrics["one_move_ko_probability"]
        + 0.035 * metrics["two_move_ko_probability"]
        - 0.30 * incoming["expected_damage"] / mon_hp
        - metrics["expected_recoil"] / mon_hp
        + 0.12 * min(metrics["potential_drain"], mon_hp * 0.25) / mon_hp
        + 0.012 * min(move.pp, 20) / 20.0
        + (0.015 if move.priority > 0 and calc_stats(mon, 50, 31, 0)["spe"] < calc_stats(target["mon"], 50, 31, 0)["spe"] else 0.0)
    )
    return {"policy_score": score, **metrics, "utility": utility}


WEIGHTS = {
    "public": (0.72, 0.28),
    "balanced": (0.50, 0.50),
    "generalist": (0.25, 0.75),
}


def _weighted_average(values: list[tuple[float, bool]], mode: str) -> float:
    public_weight, general_weight = WEIGHTS[mode]
    pub = [v for v, is_public in values if is_public]
    gen = [v for v, is_public in values if not is_public]
    return (public_weight * (sum(pub) / len(pub) if pub else 0.0)
            + general_weight * (sum(gen) / len(gen) if gen else 0.0))


def _select(moves: list[Move], mon: Any, target: dict[str, Any], data: GameData) -> tuple[int, float]:
    # Use the official policy function for the actual winner/tie break.
    return baseline_choice(moves, mon.types, target["mon"].types)


def _evaluate_set(move_ids: tuple[str, ...], mon: Any, targets: list[dict[str, Any]],
                  metrics_by_move: dict[tuple[str, str], dict[str, Any]], data: GameData,
                  mode: str, *, verify_official_policy: bool = True) -> tuple[float, dict[str, Any]]:
    moves = [data.moves[m] for m in move_ids]
    all_utils: list[tuple[float, bool]] = []
    pub_damage, gen_damage, incoming_values = [], [], []
    conflict_count, ohko_selected, ohko_policy_picked, priority_selected = 0, 0, 0, 0
    per_target = []
    for target in targets:
        if verify_official_policy:
            idx, policy_score = _select(moves, mon, target, data)
        else:
            # The direct argmax is exactly choose_move's loop: strict greater
            # comparison preserves the first index on ties. Final candidates
            # are re-run through choose_move before they're exported.
            scores = [metrics_by_move[(target["species"], m.identifier)]["policy_score"] for m in moves]
            idx = max(range(len(scores)), key=lambda j: (scores[j], -j))
            policy_score = scores[idx]
        chosen = moves[idx]
        row = metrics_by_move[(target["species"], chosen.identifier)]
        best_expected = max(metrics_by_move[(target["species"], m.identifier)]["expected_damage"] for m in moves)
        if best_expected > row["expected_damage"] + 1e-9:
            conflict_count += 1
        value = row["utility"]
        all_utils.append((value, target["public"]))
        (pub_damage if target["public"] else gen_damage).append(row["expected_damage"] / calc_stats(target["mon"], 50, 31, 0)["hp"])
        incoming = target["incoming"]["expected_damage"]
        incoming_values.append((incoming / calc_stats(mon, 50, 31, 0)["hp"], target["public"]))
        ohko_policy_picked += int(is_ohko_move(chosen))
        ohko_selected += int(is_ohko_move(chosen) and row["one_move_ko_probability"] > 0)
        priority_selected += int(chosen.priority > 0)
        per_target.append({
            "opponent": target["species"], "policy_move": chosen.identifier,
            "policy_score": round(policy_score, 5),
            "utility": round(value, 6),
            "expected_damage": round(row["expected_damage"], 4),
            "damage_fraction": round(row["expected_damage"] / calc_stats(target["mon"], 50, 31, 0)["hp"], 5),
            "incoming_move": target["incoming"]["move"],
            "expected_incoming_damage": round(incoming, 4),
            "one_move_ko_probability": round(row["one_move_ko_probability"], 6),
            "two_move_ko_probability": round(row["two_move_ko_probability"], 6),
            "policy_conflict": best_expected > row["expected_damage"] + 1e-9,
            "priority": chosen.priority, "pp": chosen.pp,
            "recoil_percent": min(0, chosen.drain), "drain_percent": max(0, chosen.drain),
        })
    utility = _weighted_average(all_utils, mode)
    pub_strength = sum(pub_damage) / len(pub_damage) if pub_damage else 0.0
    gen_strength = sum(gen_damage) / len(gen_damage) if gen_damage else 0.0
    pub_in = _weighted_average(incoming_values, "public")
    gen_in = _weighted_average(incoming_values, "generalist")
    summary = {
        "objective": mode, "utility": round(utility, 6),
        "public_damage_fraction": round(pub_strength, 6),
        "generalist_damage_fraction": round(gen_strength, 6),
        "public_incoming_damage_fraction": round(pub_in, 6),
        "generalist_incoming_damage_fraction": round(gen_in, 6),
        "policy_conflict_count": conflict_count,
        "ohko_selected_matchups": ohko_selected,
        "ohko_policy_picked_matchups": ohko_policy_picked,
        "priority_selected_matchups": priority_selected,
        "per_target": per_target,
    }
    return utility, summary


def _order_moves(move_ids: list[str], targets: list[dict[str, Any]], mon: Any, data: GameData) -> tuple[str, ...]:
    # Order by mean baseline score so low-index tie breaking is intentional.
    return tuple(sorted(move_ids, key=lambda move_id: (
        -sum(baseline_score(data.moves[move_id], mon.types, t["mon"].types, data.type_chart) for t in targets) / max(1, len(targets)),
        move_id,
    )))


def _greedy_moveset(mon: Any, pool: list[str], targets: list[dict[str, Any]],
                    metrics_by_move: dict[tuple[str, str], dict[str, Any]], data: GameData,
                    mode: str, seed_move: str | None = None) -> tuple[str, ...]:
    selected = [seed_move] if seed_move else []
    while len(selected) < 4:
        best_move, best_value = None, float("-inf")
        for move_id in pool:
            if move_id in selected:
                continue
            trial = _order_moves(selected + [move_id], targets, mon, data)
            value = _evaluate_set(trial, mon, targets, metrics_by_move, data, mode, verify_official_policy=False)[0]
            if value > best_value + 1e-12 or (abs(value - best_value) <= 1e-12 and (best_move is None or move_id < best_move)):
                best_move, best_value = move_id, value
        if best_move is None:
            break
        selected.append(best_move)
    return _order_moves(selected, targets, mon, data)


def _build_candidate_sets(mon: Any, mon_row: dict[str, Any], targets: list[dict[str, Any]], data: GameData) -> list[dict[str, Any]]:
    move_ids = mon_row["legal_moves"]
    all_target_metrics: dict[tuple[str, str], dict[str, Any]] = {}
    incoming_by_target = {t["species"]: t["incoming"] for t in targets}

    # Cheap shortlisting uses the baseline's exact scalar policy score. Keep
    # type-diverse alternatives and useful utility options before expensive
    # full damage distributions are prepared.
    target_scores: dict[str, list[float]] = defaultdict(list)
    for move_id in move_ids:
        move = data.moves[move_id]
        for target in targets:
            target_scores[move_id].append(baseline_score(move, mon.types, target["mon"].types, data.type_chart))
    avg_score = {mid: sum(v) / len(v) for mid, v in target_scores.items()}
    preliminary = sorted(move_ids, key=lambda mid: (-avg_score[mid], mid))[:16]
    # Retain each attacking type's strongest policy option, plus high-drain and
    # high-priority moves for explicit policy/turn-order checks.
    for t in sorted({data.moves[mid].type for mid in move_ids}):
        if len(preliminary) >= 20:
            break
        typed = [mid for mid in move_ids if data.moves[mid].type == t]
        if typed:
            preliminary.append(max(typed, key=lambda mid: (avg_score[mid], mid)))
    special = [mid for mid in move_ids if data.moves[mid].drain != 0 or data.moves[mid].priority > 0]
    for mid in sorted(special, key=lambda mid: (-avg_score[mid], mid)):
        if len(preliminary) >= 24:
            break
        preliminary.append(mid)
    preliminary.extend(mid for mid in move_ids if mid in OHKO_IDS)
    preliminary = list(dict.fromkeys(preliminary))

    # Include OHKO moves in diagnostics but not as ordinary candidates unless
    # the official policy actually selects one in this four-move context.
    regular_pool = [mid for mid in preliminary if mid not in OHKO_IDS]
    for target in targets:
        incoming = incoming_by_target[target["species"]]
        for move_id in preliminary:
            all_target_metrics[(target["species"], move_id)] = _move_row(mon, data.moves[move_id], target, incoming, data)

    candidates: dict[tuple[str, ...], dict[str, Any]] = {}
    type_seed_moves = []
    for move_type in sorted({data.moves[mid].type for mid in regular_pool}):
        candidates_of_type = [mid for mid in regular_pool if data.moves[mid].type == move_type]
        type_seed_moves.append(max(candidates_of_type, key=lambda mid: (avg_score[mid], mid)))
    type_seed_moves = sorted(set(type_seed_moves), key=lambda mid: (-avg_score[mid], mid))[:3]
    for mode in WEIGHTS:
        starts = [None]
        starts.extend(type_seed_moves)
        for start in starts:
            if start is not None and len(regular_pool) < 4:
                continue
            moveset = _greedy_moveset(mon, regular_pool, targets, all_target_metrics, data, mode, start)
            if len(moveset) == 4:
                candidates[moveset] = {"moves": list(moveset), "seed_objective": mode}

    # Preserve materially different four-move choices when greedy objectives
    # converge on the same set, especially for species with narrow learnsets.
    ranked_pool = sorted(regular_pool, key=lambda mid: (-avg_score[mid], mid))
    for offset in range(min(3, max(0, len(ranked_pool) - 3))):
        window = ranked_pool[offset:offset + 4]
        if len(window) == 4:
            moveset = _order_moves(window, targets, mon, data)
            candidates.setdefault(moveset, {"moves": list(moveset), "seed_objective": "diverse_policy_window"})

    # OHKO test sets place each OHKO first, so ties exercise the real baseline
    # order. Keep only a set where the selected move is actually OHKO somewhere.
    ohko_ids = [mid for mid in move_ids if mid in OHKO_IDS]
    if ohko_ids:
        filler = sorted(regular_pool, key=lambda mid: (-avg_score[mid], mid))[:3]
        for ohko in ohko_ids:
            set_ids = [ohko] + [mid for mid in filler if mid != ohko][:3]
            if len(set_ids) < 4:
                set_ids += [mid for mid in regular_pool if mid not in set_ids][:4-len(set_ids)]
            if len(set_ids) != 4:
                continue
            # Do not reorder OHKO away from index 0; policy's zero-power score
            # will lose to any positive-score alternative, and win only on ties.
            moveset = tuple(set_ids)
            if any(is_ohko_move(data.moves[moveset[_select([data.moves[x] for x in moveset], mon, t, data)[0]]]) for t in targets):
                candidates[moveset] = {"moves": list(moveset), "seed_objective": "ohko_policy_test"}

    if len(candidates) < 3 and len(regular_pool) >= 4:
        base_order = sorted(regular_pool, key=lambda mid: (-avg_score[mid], mid))[:4]
        for shift in (1, 2):
            ordered = base_order[shift:] + base_order[:shift]
            candidates.setdefault(tuple(ordered), {"moves": ordered, "seed_objective": "move_order_tiebreak_test"})

    final = []
    seen = set()
    for moveset, spec in candidates.items():
        # Run official validator on every moveset by embedding it in a valid
        # filler team later would be costly; its per-species legality is already
        # derived from the same official learnset/support filters. A full-team
        # validator is run before every actual battle.
        for mode in WEIGHTS:
            score, summary = _evaluate_set(moveset, mon, targets, all_target_metrics, data, mode)
            final.append({"moves": list(moveset), "seed_objective": spec["seed_objective"], "metrics": summary, "selection_score": score})
        seen.add(moveset)

    # Choose up to eight distinct sets with public/general/balanced coverage.
    chosen = []
    for mode in WEIGHTS:
        best = max((x for x in final if x["metrics"]["objective"] == mode), key=lambda x: x["selection_score"], default=None)
        if best and best["moves"] not in [x["moves"] for x in chosen]:
            chosen.append(best)
    for candidate in sorted(final, key=lambda x: (-x["metrics"]["utility"], x["moves"])):
        if candidate["moves"] not in [x["moves"] for x in chosen]:
            chosen.append(candidate)
        if len(chosen) >= 8:
            break
    return chosen


def optimize_movesets(out_dir: Path | str = RESULTS_DIR) -> dict[str, Any]:
    data = _get_data()
    roster = [p for p in legal_roster(data) if p["team_eligible"]]
    targets = _targets(roster)
    # Incoming attack is species-dependent; cache once for every target/player.
    all_candidates: dict[str, list[dict[str, Any]]] = {}
    rankings: list[dict[str, Any]] = []
    conflict_rows: list[dict[str, Any]] = []
    ohko_rows: list[dict[str, Any]] = []

    for i, mon_row in enumerate(roster, 1):
        mon = data.pokemon[mon_row["species"]]
        local_targets = []
        for target in targets:
            local = dict(target)
            local["incoming"] = _target_incoming(local, mon, data)
            local_targets.append(local)
        candidates = _build_candidate_sets(mon, mon_row, local_targets, data)
        all_candidates[mon.identifier] = candidates
        def balanced_value(candidate: dict[str, Any]) -> float:
            values = candidate["metrics"]["per_target"]
            pub = [r["utility"] for r in values[:6]]
            gen = [r["utility"] for r in values[6:]]
            return (sum(pub) / max(1, len(pub)) + sum(gen) / max(1, len(gen))) / 2
        best_balanced = max(candidates, key=balanced_value)
        m = best_balanced["metrics"]
        stats = calc_stats(mon, 50, 31, 0)
        pub_rows = m["per_target"][:6]
        public_mean = sum(r["damage_fraction"] for r in pub_rows) / max(1, len(pub_rows))
        general_rows = m["per_target"][6:]
        general_mean = sum(r["damage_fraction"] for r in general_rows) / max(1, len(general_rows))
        overall = 0.5 * public_mean + 0.5 * general_mean
        best_set = best_balanced["moves"]
        selected_types = [data.moves[mid].category for mid in best_set]
        physical = [r["expected_damage"] for r in m["per_target"] if data.moves[r["policy_move"]].category == "physical"]
        special = [r["expected_damage"] for r in m["per_target"] if data.moves[r["policy_move"]].category == "special"]
        cynthia_speeds = [calc_stats(data.pokemon[t["species"]], 50, 31, 0)["spe"] for t in PUBLIC_TEAM]
        faster_count = sum(stats["spe"] > speed for speed in cynthia_speeds)
        counter_count = sum(r["damage_fraction"] >= 0.35 and r["expected_incoming_damage"] < stats["hp"] for r in pub_rows)
        rank = {
            "species": mon.identifier, "name": mon.name, "cost": mon.cost,
            "types": "/".join(mon.types), "generation": mon.generation,
            "bst": mon.bst, "level50_hp": stats["hp"], "atk": stats["atk"], "def": stats["def"],
            "spa": stats["spa"], "spd": stats["spd"], "spe": stats["spe"],
            "physical_bulk_hp_x_def": stats["hp"] * stats["def"],
            "special_bulk_hp_x_spd": stats["hp"] * stats["spd"],
            "overall_matchup_strength": round(overall, 6),
            "cost_efficiency": round(overall / max(1, mon.cost), 6),
            "public_cynthia_strength": round(public_mean, 6),
            "generalist_strength": round(general_mean, 6),
            "physical_offense_avg_damage": round(sum(physical) / len(physical), 4) if physical else 0.0,
            "special_offense_avg_damage": round(sum(special) / len(special), 4) if special else 0.0,
            "cynthia_speed_thresholds_beaten": faster_count,
            "cynthia_counters_35pct_damage": counter_count,
            "policy_aware_moveset_utility": m["utility"],
            "selected_priority_matchups": m["priority_selected_matchups"],
            "selected_ohko_matchups": m["ohko_selected_matchups"],
            "moveset_conflicts": m["policy_conflict_count"],
            "best_balanced_moves": "|".join(best_set),
            "candidate_set_count": len(candidates),
        }
        rankings.append(rank)
        for candidate in candidates:
            for item in candidate["metrics"]["per_target"]:
                if item["policy_conflict"]:
                    conflict_rows.append({
                        "species": mon.identifier, "candidate_moves": "|".join(candidate["moves"]),
                        "objective": candidate["metrics"]["objective"], "opponent": item["opponent"],
                        "policy_selected_move": item["policy_move"],
                        "selected_expected_damage": item["expected_damage"],
                        "expected_damage_fraction": item["damage_fraction"],
                        "highest_damage_move_in_set": max(candidate["moves"], key=lambda mid: damage_metrics(mon.identifier, mid, item["opponent"], data)["expected_damage"]),
                        "policy_score": item["policy_score"],
                    })
        for target in local_targets:
            ohko_candidates = [mid for mid in mon_row["legal_moves"] if mid in OHKO_IDS]
            for ohko in ohko_candidates:
                other = [mid for mid in mon_row["legal_moves"] if mid != ohko]
                test_set = [ohko] + sorted(other, key=lambda mid: -baseline_score(data.moves[mid], mon.types, target["mon"].types, data.type_chart))[:3]
                idx, score = baseline_choice([data.moves[mid] for mid in test_set], mon.types, target["mon"].types)
                chosen = test_set[idx]
                ohko_rows.append({
                    "species": mon.identifier, "opponent": target["species"], "ohko_tested": ohko,
                    "moveset": "|".join(test_set), "policy_selected_move": chosen,
                    "selected_is_ohko": is_ohko_move(data.moves[chosen]), "selected_policy_score": score,
                })
        if i % 50 == 0:
            print(f"Movesets/rankings: {i}/{len(roster)}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rankings.sort(key=lambda row: (-row["overall_matchup_strength"], -row["cost_efficiency"], row["species"]))
    for index, row in enumerate(rankings, 1):
        row["overall_rank"] = index
    cost_rank = sorted(rankings, key=lambda row: (-row["cost_efficiency"], -row["overall_matchup_strength"], row["species"]))
    for index, row in enumerate(cost_rank, 1):
        row["cost_efficiency_rank"] = index
    (out_dir / "candidate_movesets.json").write_text(json.dumps({
        "source": "official default policy; public variant plus deterministic generalist sample",
        "generalist_sample": [t["species"] for t in targets if not t["public"]],
        "candidates": all_candidates,
    }, indent=2), encoding="utf-8")
    _write_csv(out_dir / "pokemon_rankings.csv", rankings)
    _write_csv(out_dir / "moveset_policy_conflicts.csv", conflict_rows)
    _write_csv(out_dir / "ohko_policy_tests.csv", ohko_rows)

    top_by_cost = []
    for cost in sorted({r["cost"] for r in rankings}):
        group = sorted((r for r in rankings if r["cost"] == cost), key=lambda r: (-r["overall_matchup_strength"], -r["cost_efficiency"], r["species"]))
        for place, row in enumerate(group[:3], 1):
            top_by_cost.append({"cost": cost, "tier_rank": place, **row})
    _write_csv(out_dir / "top_by_cost.csv", top_by_cost)
    return {"roster": roster, "targets": targets, "candidates": all_candidates, "rankings": rankings}


if __name__ == "__main__":
    result = optimize_movesets()
    print(f"Ranked {len(result['rankings'])} Pokemon and generated candidate sets")
