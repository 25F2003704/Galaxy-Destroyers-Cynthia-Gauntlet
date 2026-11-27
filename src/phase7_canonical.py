"""Phase 7 canonical 9-species synthetic training, validation, and holdout banks.

Uses independent balanced factor assignments across all 84 six-of-nine rosters,
strong legal moveset families, and updated Level-6 AI + synthetic behavior profiles.
Never accesses variants_private/ or hidden seeds.
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

from src.phase7_common import PHASE7, ROOT, SEED_MANIFEST, json_atomic
from src.updated_engine import UPDATED_ENGINE_HASH, UpdatedEngineAdapter, digest, ensure_updated_imports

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
STRONG_FAMILIES = ("strength", "optimized", "coverage", "high_accuracy", "aggressive")
BEHAVIORS = ("public_l6", "offensive_l6", "defensive_l6", "speed_l6", "accuracy", "ko", "mixed")
ORDERS = ("seeded_random", "strongest_first", "speed_lead", "bulky_lead", "coverage_lead", "public")


def enumerate_rosters() -> list[tuple[str, ...]]:
    return list(itertools.combinations(CANONICAL, 6))


def _axis_rng(seed: int, roster: tuple[str, ...], axis: str) -> random.Random:
    return random.Random(f"phase7-canonical-v3|{seed}|{axis}|{'/'.join(roster)}")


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
    atk_stat = p.attack if m.category == "physical" else p.sp_atk
    max_off = max(p.attack, p.sp_atk, 1)
    stat_fit = (atk_stat / max_off) ** 1.3
    return (m.power or 0) * ((m.accuracy or 100) / 100.0) * (1.5 if m.type in p.types else 1.0) * stat_fit * (1.0 + 0.25 * (m.priority or 0)) + max(0, m.drain) * 0.15


def _choose_moves(data, species: str, family: str, rng: random.Random, intelligence: dict | None = None) -> list[str]:
    legal = _legal_moves(data, species)
    if family == "strength":
        pool = sorted(legal, key=lambda m: _move_score(data, species, m), reverse=True)[: max(6, min(14, len(legal)))]
        out = []
        while len(out) < 4 and pool:
            m = rng.choices(pool, weights=[max(0.01, _move_score(data, species, x)) for x in pool], k=1)[0]
            pool.remove(m)
            out.append(m)
        return out
    if family == "high_accuracy":
        pool = sorted(
            legal,
            key=lambda m: (_move_score(data, species, m) * (1.2 if (data.moves[m].accuracy or 100) >= 95 else 0.7), (data.moves[m].accuracy or 100)),
            reverse=True,
        )[: max(6, min(12, len(legal)))]
        out = []
        while len(out) < 4 and pool:
            m = rng.choices(pool, weights=[max(0.01, _move_score(data, species, x)) for x in pool], k=1)[0]
            pool.remove(m)
            out.append(m)
        return out
    if family == "aggressive":
        pool = sorted(legal, key=lambda m: (_move_score(data, species, m), data.moves[m].power or 0), reverse=True)[: max(6, min(10, len(legal)))]
        return rng.sample(pool, 4)
    if family in ("optimized", "coverage") and intelligence and species in intelligence.get("species", {}):
        fs = intelligence["species"][species]["families"]
        options = [
            x
            for x in (("coverage", "mixed", "reliable") if family == "coverage" else ("mixed", "physical", "special", "reliable", "high_power"))
            if x in fs and len(fs[x]) == 4
        ]
        if options:
            return list(fs[rng.choice(options)])

    ranked = sorted(legal, key=lambda m: _move_score(data, species, m), reverse=True)
    result = []
    types = set()
    while ranked and len(result) < 4:
        m = max(ranked, key=lambda x: _move_score(data, species, x) + (8.0 if data.moves[x].type not in types else 0.0))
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


def generate_bank(adapter: UpdatedEngineAdapter, name: str, gen_seed: int, configs_per_roster: int, save: bool = True) -> dict[str, Any]:
    ensure_updated_imports()
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM

    intel_path = ROOT / "results" / "phase4" / "canonical_movesets.json"
    intelligence = json.loads(intel_path.read_text(encoding="utf-8")) if intel_path.is_file() else None

    configs = []
    for ri, roster in enumerate(enumerate_rosters()):
        picks = []
        for axis, values in (("moveset_family", STRONG_FAMILIES), ("behavior", BEHAVIORS), ("team_order", ORDERS)):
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
                "accuracy_weight": round(param_rng.uniform(0.75, 1.45), 4),
                "ko_bonus": round(param_rng.uniform(45, 110), 3),
                "mixed_accuracy_weight": round(param_rng.uniform(0.6, 1.15), 4),
            }
            cid = digest({"seed": gen_seed, "roster": roster, "cell": (family, behavior, order), "index": ci})[:10]
            configs.append({
                "config_id": f"p7-{name[:1]}-r{ri:02d}-c{ci:02d}-{cid}",
                "roster": list(roster),
                "team": team,
                "moveset_family": family,
                "behavior": behavior,
                "behavior_params": params,
                "order_family": order,
                "generator_seed": gen_seed,
                "synthetic": True,
                "public_shuffle": behavior in ("public_l6", "offensive_l6", "defensive_l6", "speed_l6"),
                "engine_hash": UPDATED_ENGINE_HASH,
            })

    manifest = {
        "bank": name,
        "generator_seed": gen_seed,
        "design_version": "phase7-independent-factors-v3",
        "factor_levels": {"moveset_family": list(STRONG_FAMILIES), "behavior": list(BEHAVIORS), "order_family": list(ORDERS)},
        "roster_count": 84,
        "configurations_per_roster": configs_per_roster,
        "configuration_count": len(configs),
        "engine_hash": UPDATED_ENGINE_HASH,
        "configurations": configs,
    }
    manifest["hash"] = digest({k: v for k, v in manifest.items() if k != "hash"})
    if save:
        json_atomic(PHASE7 / "canonical_banks" / f"{name}_manifest.json", manifest)
    return manifest


def ensure_phase7_banks(adapter: UpdatedEngineAdapter) -> dict[str, dict[str, Any]]:
    specs = (
        ("training", SEED_MANIFEST["phase7_disjoint_blocks"]["canonical_train_bank_gen_seed"], 2),
        ("validation", SEED_MANIFEST["phase7_disjoint_blocks"]["canonical_valid_bank_gen_seed"], 3),
        ("holdout", SEED_MANIFEST["phase7_disjoint_blocks"]["canonical_holdout_bank_gen_seed"], 4),
    )
    out = {}
    for name, gseed, cpr in specs:
        path = PHASE7 / "canonical_banks" / f"{name}_manifest.json"
        if path.is_file():
            out[name] = json.loads(path.read_text(encoding="utf-8"))
        else:
            out[name] = generate_bank(adapter, name, gseed, cpr, save=True)
    return out
