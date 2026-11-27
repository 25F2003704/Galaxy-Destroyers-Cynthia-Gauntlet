"""Canonical 9-species synthetic research harness adapted to updated_simulator.

Preserves Phase 4/5 outputs untouched; uses the independent-factor balanced
design (generate_design_bank logic) and verifies exact equivalence with
updated_simulator/engine/runner.py on the public variant.
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any, Callable

from src.updated_engine import (
    PHASE6,
    UPDATED_DIR,
    UPDATED_ENGINE_HASH,
    Phase6Budget,
    UpdatedEngineAdapter,
    digest,
    ensure_updated_imports,
)

CANONICAL = (
    "garchomp",
    "spiritomb",
    "lucario",
    "milotic",
    "roserade",
    "gastrodon",
    "togekiss",
    "glaceon",
    "porygon-z",
)
FAMILIES = ("uniform", "strength", "optimized", "coverage", "high_accuracy", "aggressive")
BEHAVIORS = ("public", "aggressive", "accuracy", "ko", "conservative_switch", "mixed", "aggressive_switch")
ORDERS = ("seeded_random", "strongest_first", "speed_lead", "bulky_lead", "coverage_lead", "public")


def enumerate_rosters():
    return list(itertools.combinations(CANONICAL, 6))


def _axis_rng(seed: int, roster: tuple[str, ...], axis: str) -> random.Random:
    return random.Random(f"phase6-canonical-v2|{seed}|{axis}|{'/'.join(roster)}")


def _legal_moves(data, species: str) -> list[str]:
    from engine.data import is_move_supported

    return sorted(
        m
        for m in data.learnsets.get(species, set())
        if m in data.moves and data.moves[m].learnable_in_gen4 and is_move_supported(data.moves[m])
    )


def _move_score(data, species: str, mid: str) -> float:
    m = data.moves[mid]
    p = data.pokemon[species]
    return (m.power or 0) * (m.accuracy or 100) / 100 * (1.5 if m.type in p.types else 1) * (1 + 0.3 * (m.priority or 0)) + max(0, m.drain) * 0.15


def _choose_moves(data, species: str, family: str, rng: random.Random, intelligence: dict | None = None) -> list[str]:
    legal = _legal_moves(data, species)
    if family == "uniform":
        return rng.sample(legal, 4)
    if family == "strength":
        pool = sorted(legal, key=lambda m: _move_score(data, species, m), reverse=True)[: max(8, min(18, len(legal)))]
        out = []
        while len(out) < 4 and pool:
            m = rng.choices(pool, weights=[max(0.01, _move_score(data, species, x)) for x in pool], k=1)[0]
            pool.remove(m)
            out.append(m)
        return out
    if family == "high_accuracy":
        pool = sorted(legal, key=lambda m: (_move_score(data, species, m), (data.moves[m].accuracy or 100)), reverse=True)[: max(8, min(18, len(legal)))]
        out = []
        while len(out) < 4 and pool:
            m = rng.choices(pool, weights=[max(0.01, _move_score(data, species, x)) for x in pool], k=1)[0]
            pool.remove(m)
            out.append(m)
        return out
    if family == "aggressive":
        pool = sorted(legal, key=lambda m: ((data.moves[m].power or 0), _move_score(data, species, m)), reverse=True)[: max(8, min(18, len(legal)))]
        return rng.sample(pool, 4)
    if family in ("optimized", "coverage") and intelligence:
        fs = intelligence["species"][species]["families"]
        options = [x for x in (("coverage", "mixed", "reliable") if family == "coverage" else ("mixed", "physical", "special", "reliable", "high_power")) if x in fs]
        key = rng.choice(options) if options else ("coverage" if family == "coverage" else "mixed")
        if key in fs:
            return list(fs[key])
    ranked = sorted(legal, key=lambda m: _move_score(data, species, m), reverse=True)
    result = []
    types = set()
    while ranked and len(result) < 4:
        m = max(ranked, key=lambda x: _move_score(data, species, x) + (8 if data.moves[x].type not in types else 0))
        ranked.remove(m)
        result.append(m)
        types.add(data.moves[m].type)
    return result


def _order_team(data, public_team: list[dict], team: list[dict], order: str, rng: random.Random) -> list[dict]:
    from engine.stats import calc_stats

    if order == "seeded_random":
        rng.shuffle(team)
    elif order == "strongest_first":
        team.sort(key=lambda x: sum(_move_score(data, x["species"], m) for m in x["moves"]), reverse=True)
    elif order == "speed_lead":
        team.sort(key=lambda x: calc_stats(data.pokemon[x["species"]])["spe"], reverse=True)
    elif order == "bulky_lead":
        team.sort(key=lambda x: calc_stats(data.pokemon[x["species"]])["hp"] + calc_stats(data.pokemon[x["species"]])["def"] + calc_stats(data.pokemon[x["species"]])["spd"], reverse=True)
    elif order == "coverage_lead":
        team.sort(key=lambda x: sum(_move_score(data, x["species"], m) for m in x["moves"]), reverse=True)
    elif order == "public":
        rank = {x["species"]: i for i, x in enumerate(public_team)}
        team.sort(key=lambda x: rank.get(x["species"], 99))
    return team


def generate_balanced_bank(adapter: UpdatedEngineAdapter, name: str, gen_seed: int, configs_per_roster: int = 1, intelligence: dict | None = None) -> dict[str, Any]:
    """Generate an independent-factor balanced bank tagged with UPDATED_ENGINE_HASH."""
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM

    configs = []
    for ri, roster in enumerate(enumerate_rosters()):
        picks = []
        for axis, values in (("moveset_family", FAMILIES), ("behavior", BEHAVIORS), ("team_order", ORDERS)):
            vals = list(values)
            rng = _axis_rng(gen_seed + ri * 1009, roster, axis)
            rng.shuffle(vals)
            picks.append([vals[i % len(vals)] for i in range(configs_per_roster)])
        for ci, (family, behavior, order) in enumerate(zip(*picks)):
            move_rng = _axis_rng(gen_seed + ri * 1009 + ci, roster, "moveset_values")
            team = [{"species": s, "moves": _choose_moves(adapter.data, s, family, move_rng, intelligence)} for s in roster]
            order_rng = _axis_rng(gen_seed + ri * 1009 + ci, roster, "team_permutation")
            team = _order_team(adapter.data, CYNTHIA_PUBLIC_TEAM, team, order, order_rng)
            param_rng = _axis_rng(gen_seed + ri * 1009 + ci, roster, "behavior_params")
            params = {
                "accuracy_weight": round(param_rng.uniform(0.65, 1.55), 4),
                "ko_bonus": round(param_rng.uniform(35, 110), 3),
                "switch_interval": param_rng.randint(3, 7),
                "mixed_accuracy_weight": round(param_rng.uniform(0.5, 1.2), 4),
            }
            cid = digest({"seed": gen_seed, "roster": roster, "cell": (family, behavior, order), "index": ci})[:10]
            configs.append({
                "config_id": f"p6-r{ri:02d}-c{ci:04d}-{cid}",
                "roster": list(roster),
                "team": team,
                "moveset_family": family,
                "behavior": behavior,
                "behavior_params": params,
                "order_family": order,
                "generator_seed": gen_seed,
                "synthetic": True,
                "design_version": "independent-factors-v2",
                "engine_hash": UPDATED_ENGINE_HASH,
            })
    return {
        "bank": name,
        "generator_seed": gen_seed,
        "design_version": "independent-factors-v2",
        "roster_count": 84,
        "configurations_per_roster": configs_per_roster,
        "configuration_count": len(configs),
        "engine_hash": UPDATED_ENGINE_HASH,
        "configurations": configs,
    }


def _behavior_action(data, obs: dict[str, Any], opp_config: dict[str, Any], cynthia_bot) -> dict[str, Any]:
    from engine.damage import calculate_damage
    from engine.stats import calc_stats

    behavior = opp_config["behavior"]
    if behavior == "public":
        return cynthia_bot.choose_move(obs)
    params = opp_config.get("behavior_params", {})
    actions = obs.get("legal_actions", [])
    ms = [a for a in actions if a.get("action") == "move"]
    ss = [a for a in actions if a.get("action") == "switch"]
    if not ms:
        return max(ss, key=lambda a: -a.get("index", 0)) if ss else {"action": "struggle"}
    own = obs["active_pokemon"]
    opp = obs["opponent_active"]
    scores = []
    for act in ms:
        mv = own["moves"][act["index"]]
        m = data.moves[mv["identifier"]]
        d = data.pokemon[own["species"]]
        t = data.pokemon[opp["species"]]
        damage = sum(calculate_damage(d, t, m, data.type_chart, roll=x) for x in range(85, 101)) / 16
        acc = (m.accuracy or 100) / 100
        score = damage * (acc ** params.get("accuracy_weight", 1) if behavior == "accuracy" else (acc ** params.get("mixed_accuracy_weight", 0.75) if behavior == "mixed" else 1))
        hp = calc_stats(t)["hp"] * opp.get("hp_percent", 100) / 100
        if behavior in ("ko", "mixed"):
            score += params.get("ko_bonus", 70) if damage >= hp else 0
        scores.append((score, -act["index"], act))
    best = max(scores)[2]
    if ss and behavior in ("aggressive_switch", "conservative_switch"):
        interval = max(2, int(params.get("switch_interval", 4)))
        if behavior == "aggressive_switch" and obs["turn"] % interval == 0:
            return ss[0]
        if behavior == "conservative_switch" and obs["turn"] % (interval + 2) == 0:
            return ss[0]
    return best


def run_canonical_battle(
    adapter: UpdatedEngineAdapter,
    player_team: list[dict[str, Any]],
    opp_config: dict[str, Any],
    seed: int,
    policy: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    budget: Phase6Budget | None = None,
    category: str = "canonical",
) -> dict[str, Any]:
    """Run a battle against a generated synthetic opponent configuration."""
    ensure_updated_imports()
    from engine.battle import Battle
    from engine.cynthia import CynthiaBot

    active_policy = policy if policy is not None else adapter._baseline
    cynthia = CynthiaBot("public") if opp_config["behavior"] == "public" else None
    if cynthia is not None:
        cynthia.team = [dict(p) for p in opp_config["team"]]
    if budget is not None:
        budget.reserve(1, category=category)
    opp_team = (
        cynthia.team_for_seed(seed)
        if cynthia is not None and opp_config.get("public_shuffle", True)
        else opp_config["team"]
    )
    battle = Battle(
        team_a=player_team,
        team_b=opp_team,
        seed=seed,
        data=adapter.data,
        debug=False,
        variant="public" if cynthia is not None else "phase6_synthetic",
    )
    while not battle.is_over:
        if battle.needs_replacement("a"):
            obs_a = battle.observation("a")
            act_a = active_policy(obs_a)
            valid_a = [x["index"] for x in obs_a["legal_actions"] if x["action"] == "switch"]
            idx_a = act_a.get("index") if act_a.get("action") == "switch" else None
            battle.replace("a", idx_a if idx_a in valid_a else valid_a[0])
        if battle.needs_replacement("b"):
            obs_b = battle.observation("b")
            act_b = _behavior_action(adapter.data, obs_b, opp_config, cynthia)
            valid_b = [x["index"] for x in obs_b["legal_actions"] if x["action"] == "switch"]
            idx_b = act_b.get("index") if act_b.get("action") == "switch" else None
            battle.replace("b", idx_b if idx_b in valid_b else valid_b[0])
        if battle.is_over:
            break
        if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
            battle.step(
                active_policy(battle.observation("a")),
                _behavior_action(adapter.data, battle.observation("b"), opp_config, cynthia),
            )
    return {
        "result": "win" if battle.winner == "a" else "loss",
        "winner": battle.winner,
        "turns": battle.turn,
        "end_reason": battle.end_reason,
        "first_faint_a": battle.first_faint.get("a"),
        "first_faint_b": battle.first_faint.get("b"),
    }


def verify_public_equivalence(
    adapter: UpdatedEngineAdapter,
    team: list[dict[str, Any]],
    seeds: tuple[int, ...] = (3, 17, 286346),
    budget: Phase6Budget | None = None,
) -> list[dict[str, Any]]:
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM

    public_cfg = {"team": CYNTHIA_PUBLIC_TEAM, "behavior": "public", "public_shuffle": True}
    rows = []
    for seed in seeds:
        official = adapter.run_battle(team, seed, variant="public", policy=None, budget=budget, category="equivalence", use_cache=False)
        harness = run_canonical_battle(adapter, team, public_cfg, seed, policy=None, budget=budget, category="equivalence")
        fields = ("result", "winner", "turns", "end_reason", "first_faint_a", "first_faint_b")
        rows.append({
            "seed": seed,
            "official": {k: official[k] for k in fields},
            "harness": {k: harness[k] for k in fields},
            "equal": all(official[k] == harness[k] for k in fields),
        })
    return rows
