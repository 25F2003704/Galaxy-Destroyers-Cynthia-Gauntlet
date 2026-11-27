"""Policy-aware damage and matchup analysis using official engine functions."""

from __future__ import annotations

import csv
import functools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine import baseline_policy, cynthia  # noqa: E402
from engine.config import get_mechanics  # noqa: E402
from engine.damage import calculate_damage, is_ohko_move  # noqa: E402
from engine.data import GameData, Move  # noqa: E402
from engine.stats import calc_stats  # noqa: E402
from src.data_loader import RESULTS_DIR, get_data, legal_roster  # noqa: E402

PUBLIC_TEAM = json.loads((ENGINE_DIR / "variants" / "public.json").read_text(encoding="utf-8"))["team"]
CRIT_PROBS = get_mechanics().crit_stage_probabilities


def _move_observation(moves: list[Move]) -> dict[str, Any]:
    return [
        {"identifier": m.identifier, "power": m.power, "accuracy": m.accuracy,
         "type": m.type, "category": m.category, "priority": m.priority,
         "pp": m.pp, "drain": m.drain}
        for m in moves
    ]


def baseline_choice(moves: list[Move], attacker_types: tuple[str, ...], defender_types: tuple[str, ...]) -> tuple[int, float]:
    """Ask the unmodified public baseline policy to select from this moveset."""
    chart = _get_data().type_chart
    baseline_policy._TYPE_CHART = chart
    action = baseline_policy.choose_move({
        "legal_actions": [{"action": "move", "index": i} for i in range(len(moves))],
        "active_pokemon": {"types": list(attacker_types), "moves": _move_observation(moves)},
        "opponent_active": {"types": list(defender_types)},
    })
    idx = int(action.get("index", 0))
    return idx, baseline_score(moves[idx], attacker_types, defender_types, chart)


def baseline_score(move: Move, attacker_types: tuple[str, ...], defender_types: tuple[str, ...], chart: Any) -> float:
    power = move.power or 0
    # Mirror the baseline's `m.get("accuracy") or 100` behavior exactly.
    accuracy = (move.accuracy or 100) / 100.0
    stab = 1.5 if move.type in attacker_types else 1.0
    return float(power * accuracy * stab * chart.type_effectiveness(move.type, defender_types))


def _hit_distribution(attacker: Any, defender: Any, move: Move, data: GameData) -> list[tuple[int, float]]:
    """One hit's damage distribution, matching official crit and roll logic."""
    crit_stage = min(len(CRIT_PROBS) - 1, max(0, move.crit_rate))
    crit_p = CRIT_PROBS[crit_stage]
    values: dict[int, float] = defaultdict(float)
    for crit, p_crit in ((False, 1.0 - crit_p), (True, crit_p)):
        for roll in range(get_mechanics().damage_roll_min, get_mechanics().damage_roll_max + 1):
            dmg = calculate_damage(
                attacker, defender, move, data.type_chart,
                is_crit=crit, roll=roll, level=50,
            )
            values[dmg] += p_crit / (get_mechanics().damage_roll_max - get_mechanics().damage_roll_min + 1)
    return list(values.items())


def _hit_count_distribution(move: Move) -> list[tuple[int, float]]:
    if move.max_hits is None or move.max_hits <= 1:
        return [(1, 1.0)]
    if move.min_hits is not None and move.min_hits == move.max_hits:
        return [(int(move.min_hits), 1.0)]
    # Match Battle._execute_move exactly: the current engine draws 2/3/4/5
    # hit counts from these probabilities whenever the endpoints differ.
    return [(2, .375), (3, .375), (4, .125), (5, .125)]


def _total_damage_distribution(attacker: Any, defender: Any, move: Move, data: GameData) -> dict[int, float]:
    hp = calc_stats(defender, level=50, iv=31, ev=0)["hp"]
    if is_ohko_move(move):
        # The battle engine checks type immunity before the OHKO special case;
        # e.g. Fissure cannot hit a Flying type even on a successful accuracy roll.
        if data.type_chart.type_effectiveness(move.type, defender.types) <= 0:
            return {0: 1.0}
        chance = get_mechanics().ohko_accuracy / 100.0
        return {0: 1.0 - chance, hp: chance}

    per_hit = _hit_distribution(attacker, defender, move, data)
    conditional: dict[int, float] = defaultdict(float)
    for count, p_count in _hit_count_distribution(move):
        states = {0: 1.0}
        for _ in range(count):
            next_states: dict[int, float] = defaultdict(float)
            for so_far, p_so_far in states.items():
                for damage, p_damage in per_hit:
                    total = min(hp, so_far + damage)
                    next_states[total] += p_so_far * p_damage
            states = next_states
        for total, p_total in states.items():
            conditional[total] += p_count * p_total

    raw_accuracy = 100 if move.accuracy is None else max(0, min(100, int(move.accuracy)))
    accuracy = raw_accuracy / 100.0
    result: dict[int, float] = defaultdict(float)
    result[0] += 1.0 - accuracy
    for damage, chance in conditional.items():
        result[damage] += accuracy * chance
    return dict(result)


@functools.lru_cache(maxsize=250_000)
def _distribution_cached(attacker_id: str, move_id: str, defender_id: str) -> tuple[tuple[int, float], ...]:
    data = _get_data()
    return tuple(_total_damage_distribution(data.pokemon[attacker_id], data.pokemon[defender_id], data.moves[move_id], data).items())


def damage_metrics(attacker_id: str, move_id: str, defender_id: str, data: GameData | None = None) -> dict[str, Any]:
    data = data or _get_data()
    attacker = data.pokemon[attacker_id]
    defender = data.pokemon[defender_id]
    move = data.moves[move_id]
    distribution = dict(_distribution_cached(attacker_id, move_id, defender_id))
    defender_hp = calc_stats(defender, 50, 31, 0)["hp"]
    expected = sum(dmg * probability for dmg, probability in distribution.items())
    one_hit_ko = sum(p for dmg, p in distribution.items() if dmg >= defender_hp)
    two_hit_ko = 0.0
    for d1, p1 in distribution.items():
        for d2, p2 in distribution.items():
            if d1 + d2 >= defender_hp:
                two_hit_ko += p1 * p2
    # Report damage conditional on landing a nonzero hit, while the expectation
    # and KO probabilities retain miss/immune outcomes at zero damage.
    hit_values = [dmg for dmg, p in distribution.items() if p > 0 and dmg > 0]
    # Recoil is based on HP actually removed. For threat estimation assume the
    # attacker begins at full HP, so drain is reported as potential recovery.
    expected_recoil = sum(
        max(1, int(dmg * abs(move.drain) / 100)) * probability
        for dmg, probability in distribution.items() if dmg and move.drain < 0
    )
    potential_drain = sum(
        max(1, int(dmg * move.drain / 100)) * probability
        for dmg, probability in distribution.items() if dmg and move.drain > 0
    )
    return {
        "damage_min": min(hit_values, default=0),
        "damage_max": max(hit_values, default=0),
        "expected_damage": expected,
        "accuracy": get_mechanics().ohko_accuracy / 100.0 if is_ohko_move(move) else (1.0 if move.accuracy is None else move.accuracy / 100.0),
        "one_move_ko_probability": one_hit_ko,
        "two_move_ko_probability": two_hit_ko,
        "expected_recoil": expected_recoil,
        "potential_drain": potential_drain,
        "priority": move.priority,
        "drain_percent": move.drain,
        "pp": move.pp,
        "ohko_move": is_ohko_move(move),
    }


def _cynthia_choice(opponent_mon: Any, target_mon: Any, data: GameData) -> Move | None:
    """Ask the real public policy with legal bench switches available."""
    bot = cynthia.CynthiaBot("public")
    active_index = next(i for i, entry in enumerate(bot.team) if entry["species"] == opponent_mon.identifier)
    active_spec = bot.team[active_index]
    moves = [data.moves[m_id] for m_id in active_spec["moves"]]
    own_stats = calc_stats(opponent_mon, 50, 31, 0)
    bench = []
    for idx, entry in enumerate(bot.team):
        if idx == active_index:
            continue
        p = data.pokemon[entry["species"]]
        stats = calc_stats(p, 50, 31, 0)
        bench.append({
            "index": idx, "species": p.identifier, "types": list(p.types),
            "stats": stats, "current_hp": stats["hp"], "max_hp": stats["hp"],
            "hp_percent": 100.0, "status": None, "fainted": False,
            "stat_stages": {}, "moves": _move_observation([data.moves[m] for m in entry["moves"]]),
        })
    legal_actions = [{"action": "move", "index": i} for i in range(len(moves))]
    legal_actions += [{"action": "switch", "index": item["index"]} for item in bench]
    action = bot.choose_move({
        "legal_actions": legal_actions,
        "active_pokemon": {
            "species": opponent_mon.identifier, "types": list(opponent_mon.types),
            "stats": own_stats, "current_hp": own_stats["hp"], "max_hp": own_stats["hp"],
            "hp_percent": 100.0, "status": None, "stat_stages": {},
            "moves": _move_observation(moves),
        },
        "opponent_active": {
            "species": target_mon.identifier, "types": list(target_mon.types),
            "hp_percent": 100.0, "status": None, "stat_stages": {}, "known_moves": [],
        },
        "bench": bench,
    })
    if action.get("action") != "move":
        return None
    return moves[int(action.get("index", 0))]


_DATA: GameData | None = None


def _get_data() -> GameData:
    global _DATA
    if _DATA is None:
        _DATA = get_data()
        baseline_policy._TYPE_CHART = _DATA.type_chart
        cynthia._DATA = _DATA
    return _DATA


def analyze_matchups(out_dir: Path | str = RESULTS_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = _get_data()
    # Species with fewer than four supported learnset moves cannot pass the
    # official team validator, so only team-eligible species have valid matchups.
    roster = [mon for mon in legal_roster(data) if mon["team_eligible"]]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    move_detail_rows: list[dict[str, Any]] = []
    for mon in roster:
        attacker = data.pokemon[mon["species"]]
        moves = [data.moves[m_id] for m_id in mon["legal_moves"]]
        stats = calc_stats(attacker, 50, 31, 0)
        for foe in PUBLIC_TEAM:
            defender = data.pokemon[foe["species"]]
            foe_moves = [data.moves[m_id] for m_id in foe["moves"]]
            foe_stats = calc_stats(defender, 50, 31, 0)
            chosen_idx, chosen_score = baseline_choice(moves, attacker.types, defender.types)
            chosen = moves[chosen_idx]
            chosen_metrics = damage_metrics(attacker.identifier, chosen.identifier, defender.identifier, data)
            all_metrics = [(m, damage_metrics(attacker.identifier, m.identifier, defender.identifier, data)) for m in moves]
            best_move, best_metrics = max(all_metrics, key=lambda pair: (pair[1]["expected_damage"], -moves.index(pair[0])))

            incoming = _cynthia_choice(defender, attacker, data)
            if incoming is None:
                incoming_id = "switch"
                incoming_metrics = {"expected_damage": 0.0, "one_move_ko_probability": 0.0}
                eff_in = 1.0
            else:
                incoming_id = incoming.identifier
                incoming_metrics = damage_metrics(defender.identifier, incoming.identifier, attacker.identifier, data)
                eff_in = data.type_chart.type_effectiveness(incoming.type, attacker.types)
            eff_out = data.type_chart.type_effectiveness(chosen.type, defender.types)
            for move, metrics in all_metrics:
                move_detail_rows.append({
                    "species": attacker.identifier, "pokemon_name": attacker.name,
                    "cost": attacker.cost, "opponent": defender.identifier,
                    "move": move.identifier, "move_name": move.name,
                    "move_type": move.type, "move_category": move.category,
                    "base_power": move.power, "accuracy_percent": metrics["accuracy"] * 100,
                    "policy_score": round(baseline_score(move, attacker.types, defender.types, data.type_chart), 5),
                    "policy_selected_when_all_legal_moves_available": move.identifier == chosen.identifier,
                    "type_effectiveness": data.type_chart.type_effectiveness(move.type, defender.types),
                    "damage_min_on_hit": metrics["damage_min"],
                    "damage_max_on_hit": metrics["damage_max"],
                    "expected_damage_including_miss_probability": round(metrics["expected_damage"], 5),
                    "one_move_ko_probability": round(metrics["one_move_ko_probability"], 7),
                    "two_move_ko_probability": round(metrics["two_move_ko_probability"], 7),
                    "priority": move.priority, "recoil_percent": min(0, move.drain),
                    "drain_percent": max(0, move.drain), "pp": move.pp,
                    "is_ohko_move": metrics["ohko_move"],
                    "incoming_cynthia_move": incoming_id,
                    "expected_incoming_damage": round(incoming_metrics["expected_damage"], 5),
                })
            speed_difference = stats["spe"] - foe_stats["spe"]
            row = {
                "species": attacker.identifier, "name": attacker.name, "cost": attacker.cost,
                "opponent": defender.identifier, "opponent_types": "/".join(defender.types),
                "player_level50_hp": stats["hp"], "player_atk": stats["atk"], "player_def": stats["def"],
                "player_spa": stats["spa"], "player_spd": stats["spd"], "player_spe": stats["spe"],
                "opponent_level50_hp": foe_stats["hp"], "opponent_atk": foe_stats["atk"],
                "opponent_def": foe_stats["def"], "opponent_spa": foe_stats["spa"],
                "opponent_spd": foe_stats["spd"], "opponent_spe": foe_stats["spe"],
                "speed_difference": speed_difference, "player_faster": speed_difference > 0,
                "speed_ratio": round(stats["spe"] / max(1, foe_stats["spe"]), 4),
                "selected_move": chosen.identifier, "selected_move_category": chosen.category,
                "selected_move_policy_score": round(chosen_score, 4),
                "selected_move_type_effectiveness": eff_out,
                "selected_move_damage_min": chosen_metrics["damage_min"],
                "selected_move_damage_max": chosen_metrics["damage_max"],
                "selected_move_expected_damage": round(chosen_metrics["expected_damage"], 4),
                "selected_move_ohko_probability": round(chosen_metrics["one_move_ko_probability"], 6),
                "selected_move_2hko_probability": round(chosen_metrics["two_move_ko_probability"], 6),
                "selected_move_priority": chosen.priority, "selected_move_recoil_percent": min(0, chosen.drain),
                "selected_move_drain_percent": max(0, chosen.drain), "selected_move_pp": chosen.pp,
                "highest_actual_expected_damage_move": best_move.identifier,
                "highest_actual_expected_damage": round(best_metrics["expected_damage"], 4),
                "policy_conflict": best_move.identifier != chosen.identifier,
                "incoming_cynthia_move": incoming_id,
                "incoming_cynthia_type_effectiveness": eff_in,
                "expected_incoming_damage": round(incoming_metrics["expected_damage"], 4),
                "incoming_ohko_probability": round(incoming_metrics["one_move_ko_probability"], 6),
                "physical_bulk_hp_x_def": stats["hp"] * stats["def"],
                "special_bulk_hp_x_spd": stats["hp"] * stats["spd"],
            }
            rows.append(row)
            if row["policy_conflict"]:
                conflicts.append({
                    "species": attacker.identifier, "opponent": defender.identifier,
                    "policy_selected_move": chosen.identifier,
                    "policy_score": row["selected_move_policy_score"],
                    "expected_damage_of_policy_move": row["selected_move_expected_damage"],
                    "actual_best_expected_move": best_move.identifier,
                    "actual_best_expected_damage": row["highest_actual_expected_damage"],
                    "expected_damage_gap": round(best_metrics["expected_damage"] - chosen_metrics["expected_damage"], 4),
                    "policy_selected_is_ohko": is_ohko_move(chosen),
                })

    _write_csv(out_dir / "matchup_matrix.csv", rows)
    _write_csv(out_dir / "move_matchup_details.csv", move_detail_rows)
    _write_csv(out_dir / "policy_move_conflicts.csv", conflicts)
    return rows, conflicts


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows, conflicts = analyze_matchups()
    print(f"Wrote {len(rows)} matchups and {len(conflicts)} policy conflicts")
