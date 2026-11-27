"""Bounded, reproducible construction and screening of legal full teams."""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.runner import run_battle  # noqa: E402
from engine.validator import calculate_team_cost, validate_team  # noqa: E402
from src.data_loader import RESULTS_DIR, get_data  # noqa: E402
from src.evaluate_teams import evaluate_team  # noqa: E402
from src.moveset_optimizer import PUBLIC_TEAM  # noqa: E402


def _percentile_rank(rows: list[dict[str, Any]], field: str, reverse: bool = False) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: (row[field], row["species"]), reverse=not reverse)
    denom = max(1, len(ordered) - 1)
    return {row["species"]: 1.0 - i / denom for i, row in enumerate(ordered)}


def _moveset_utility(candidate: dict[str, Any], mode: str) -> float:
    rows = candidate["metrics"]["per_target"]
    public = [r["utility"] for r in rows[:6]]
    general = [r["utility"] for r in rows[6:]]
    pub_mean = sum(public) / max(1, len(public))
    gen_mean = sum(general) / max(1, len(general))
    weights = {"public": (.72, .28), "balanced": (.5, .5), "generalist": (.25, .75)}
    wp, wg = weights.get(mode, weights["balanced"])
    return wp * pub_mean + wg * gen_mean


def _best_candidate(candidates: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    if mode == "ohko":
        ohko = [c for c in candidates if c["metrics"]["ohko_selected_matchups"] > 0]
        if ohko:
            return max(ohko, key=lambda c: (_moveset_utility(c, "public"), tuple(c["moves"])))
    return max(candidates, key=lambda c: (_moveset_utility(c, mode), tuple(c["moves"])))


def construct_teams(
    rankings: list[dict[str, Any]], candidate_map: dict[str, list[dict[str, Any]]],
    count_per_style: int = 5, seed: int = 20261126,
) -> list[dict[str, Any]]:
    """Create five unique teams for each requested archetype."""
    rng = random.Random(seed)
    roles = {
        "balanced": "overall_matchup_strength",
        "fast_offense": "spe",
        "bulky_offense": "overall_matchup_strength",
        "cheap_core_carry": "cost_efficiency",
        "public_cynthia": "public_cynthia_strength",
        "generalist": "generalist_strength",
        "coverage": "cynthia_counters_35pct_damage",
    }
    if any(c["metrics"]["ohko_selected_matchups"] > 0 for sets in candidate_map.values() for c in sets):
        roles["ohko_exploration"] = "overall_matchup_strength"

    ranks = {role: _percentile_rank(rankings, metric) for role, metric in roles.items()}
    teams: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    eligible = [r for r in rankings if r["species"] in candidate_map and candidate_map[r["species"]]]
    styles = list(roles)
    for style in styles:
        mode = "public" if style == "public_cynthia" else "generalist" if style == "generalist" else "balanced"
        style_eligible = eligible
        if style == "ohko_exploration":
            style_eligible = [r for r in eligible if any(c["metrics"]["ohko_selected_matchups"] > 0 for c in candidate_map[r["species"]])]
        for variant in range(count_per_style):
            accepted = None
            for retry in range(50):
                candidates = list(style_eligible)
                selected: list[dict[str, Any]] = []
                total_cost = 0
                if style == "cheap_core_carry":
                    carries = [r for r in candidates if r["cost"] >= 9]
                    if not carries:
                        break
                    carry = max(carries, key=lambda r: (ranks[style][r["species"]] + rng.uniform(-.15, .15), r["overall_matchup_strength"]))
                    selected.append(carry)
                    total_cost = carry["cost"]
                    candidates = [r for r in candidates if r["species"] != carry["species"]]
                while len(selected) < 6:
                    slots_left = 6 - len(selected) - 1
                    available = [r for r in candidates if r["cost"] + total_cost <= 40]
                    available.sort(key=lambda r: (
                        r["cost"] if style == "cheap_core_carry" else -(ranks[style][r["species"]] + rng.uniform(-.14, .14)),
                        -ranks[style][r["species"]], r["species"],
                    ))
                    chosen = None
                    for option in available:
                        rest = [r for r in available if r["species"] != option["species"]]
                        cheapest = sorted(r["cost"] for r in rest)[:slots_left]
                        if len(cheapest) == slots_left and total_cost + option["cost"] + sum(cheapest) <= 40:
                            chosen = option
                            break
                    if chosen is None:
                        break
                    selected.append(chosen)
                    total_cost += chosen["cost"]
                    candidates = [r for r in candidates if r["species"] != chosen["species"]]
                if len(selected) != 6 or total_cost > 40:
                    continue

                def lead_value(row: dict[str, Any]) -> float:
                    candidate = _best_candidate(candidate_map[row["species"]], mode)
                    public_rows = candidate["metrics"]["per_target"][:6]
                    return sum(x["utility"] for x in public_rows) / max(1, len(public_rows))

                selected.sort(key=lambda r: (-lead_value(r), -r["overall_matchup_strength"], r["species"]))
                if (variant + retry) % 2 and len(selected) > 1:
                    selected = selected[1:2] + selected[:1] + selected[2:]
                key = tuple(sorted(r["species"] for r in selected))
                if key in seen:
                    continue
                team = []
                for row in selected:
                    candidate = _best_candidate(candidate_map[row["species"]], "ohko" if style == "ohko_exploration" else mode)
                    team.append({"species": row["species"], "moves": candidate["moves"]})
                legal, _ = validate_team(team)
                actual_cost = calculate_team_cost(team)
                if legal and actual_cost <= 40:
                    accepted = {"name": f"{style}_{variant + 1:02d}", "style": style, "cost": actual_cost, "team": team}
                    seen.add(key)
                    break
            if accepted is not None:
                teams.append(accepted)
    return teams


def _evaluate_detailed(team: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    """Collect knockout counts from official per-battle logs for finalists."""
    legal, errors = validate_team(team)
    if not legal:
        raise ValueError("Illegal finalist: " + "; ".join(errors))
    knockouts = Counter()
    survivor_counts = Counter()
    survivor_hp = defaultdict(list)
    records = []
    turns = []
    wins = 0
    for seed in seeds:
        result = run_battle(team, seed=seed, variant="public", policy=None, debug=False)
        wins += result["result"] == "win"
        turns.append(result["turns"])
        for event in result["log"]:
            if event.get("type") == "faint" and event.get("side") == "b":
                knockouts[event.get("pokemon", "unknown")] += 1
        alive = result.get("survivors_hp", {}).get("a", {})
        for mon in team:
            hp = alive.get(mon["species"], 0)
            if hp > 0:
                survivor_counts[mon["species"]] += 1
                survivor_hp[mon["species"]].append(hp)
        records.append({
            "seed": seed, "result": result["result"], "turns": result["turns"],
            "first_faint_a": result.get("first_faint_a"), "first_faint_b": result.get("first_faint_b"),
            "survivors_hp": alive,
        })
    n = len(seeds)
    return {
        "win_rate": round(100 * wins / n, 3) if n else 0.0,
        "wins": wins, "losses": n - wins,
        "avg_turns": round(sum(turns) / n, 3) if n else 0.0,
        "avg_turns_in_wins": round(sum(r["turns"] for r in records if r["result"] == "win") / wins, 3) if wins else 0.0,
        "enemy_knockout_counts": dict(knockouts),
        "survivor_battle_counts": dict(survivor_counts),
        "average_survivor_hp": {k: round(sum(v) / len(v), 2) for k, v in survivor_hp.items()},
        "per_seed": records,
    }


def run_initial_experiments(
    out_dir: Path | str = RESULTS_DIR,
    screen_seeds: range = range(50000, 50100),
    final_seeds: range = range(60000, 61000),
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best_teams"
    best_dir.mkdir(parents=True, exist_ok=True)
    rank_rows = list(csv.DictReader((out_dir / "pokemon_rankings.csv").open(encoding="utf-8", newline="")))
    for row in rank_rows:
        for key in ("cost", "spe", "overall_matchup_strength", "cost_efficiency", "public_cynthia_strength", "generalist_strength", "cynthia_counters_35pct_damage"):
            row[key] = float(row[key])
    candidate_json = json.loads((out_dir / "candidate_movesets.json").read_text(encoding="utf-8"))
    candidate_map = candidate_json["candidates"]
    teams = construct_teams(rank_rows, candidate_map)
    if not 30 <= len(teams) <= 50:
        raise RuntimeError(f"Expected 30-50 initial teams, constructed {len(teams)}")

    screen_records = []
    for i, item in enumerate(teams, 1):
        legal, errors = validate_team(item["team"])
        if not legal:
            raise ValueError(f"{item['name']} invalid: {errors}")
        started = time.perf_counter()
        result = evaluate_team(item["team"], screen_seeds, workers=1)
        elapsed = time.perf_counter() - started
        screen_records.append({
            "name": item["name"], "style": item["style"], "cost": item["cost"],
            "win_rate": result["win_rate"], "wins": result["wins"],
            "losses": result["total_battles"] - result["wins"],
            "avg_turns_in_wins": result["avg_turns_in_wins"],
            "screen_seconds": round(elapsed, 3),
            "team": item["team"],
        })
        print(f"Screened {i}/{len(teams)}: {item['name']} {result['win_rate']:.3f}%")
    screen_records.sort(key=lambda row: (-row["win_rate"], row["avg_turns_in_wins"], row["name"]))
    screen_path = out_dir / "screening_results.csv"
    screen_fields = ["name", "style", "cost", "win_rate", "wins", "losses", "avg_turns_in_wins", "screen_seconds", "team"]
    with screen_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=screen_fields)
        writer.writeheader()
        for row in screen_records:
            writer.writerow({**row, "team": json.dumps(row["team"], separators=(",", ":"))})

    finalists = []
    for idx, row in enumerate(screen_records[:5], 1):
        item = next(t for t in teams if t["name"] == row["name"])
        legal, errors = validate_team(item["team"])
        if not legal:
            raise ValueError(f"Finalist {item['name']} invalid: {errors}")
        path = best_dir / f"team_{idx:02d}.json"
        path.write_text(json.dumps(item["team"], indent=2), encoding="utf-8")
        detailed = _evaluate_detailed(item["team"], list(final_seeds))
        finalists.append({
            "rank": idx, "name": item["name"], "style": item["style"], "cost": item["cost"],
            "team": item["team"], "team_file": str(path.relative_to(ROOT)),
            "screen": {k: row[k] for k in ("win_rate", "wins", "losses", "avg_turns_in_wins")},
            "final_seeds": [final_seeds.start, final_seeds.stop - 1],
            "evaluation": detailed,
        })
        print(f"Finalist {idx}/5: {item['name']} {detailed['win_rate']:.3f}% on {len(final_seeds)} new seeds")

    result = {
        "policy": "official default; policy=None",
        "variant": "public",
        "screen_seeds": [screen_seeds.start, screen_seeds.stop - 1],
        "final_seeds": [final_seeds.start, final_seeds.stop - 1],
        "screening_teams": len(teams),
        "teams": teams,
        "screening": screen_records,
        "finalists": finalists,
    }
    (out_dir / "team_experiments.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    final_csv_rows = []
    for f in finalists:
        ev = f["evaluation"]
        final_csv_rows.append({
            "rank": f["rank"], "name": f["name"], "style": f["style"], "cost": f["cost"],
            "screen_win_rate": f["screen"]["win_rate"], "final_win_rate": ev["win_rate"],
            "wins": ev["wins"], "losses": ev["losses"], "avg_turns": ev["avg_turns"],
            "avg_turns_in_wins": ev["avg_turns_in_wins"],
            "team": json.dumps(f["team"], separators=(",", ":")),
            "enemy_knockout_counts": json.dumps(ev["enemy_knockout_counts"], separators=(",", ":")),
            "survivor_battle_counts": json.dumps(ev["survivor_battle_counts"], separators=(",", ":")),
        })
    fields = list(final_csv_rows[0])
    with (out_dir / "team_experiment_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(final_csv_rows)
    return result


if __name__ == "__main__":
    output = run_initial_experiments()
    print(f"Screened {output['screening_teams']} teams and fully evaluated {len(output['finalists'])} finalists")
