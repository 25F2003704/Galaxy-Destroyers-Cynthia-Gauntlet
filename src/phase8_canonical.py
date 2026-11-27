"""Task 3: Independent Phase 8 canonical opponent banks (training, validation, holdout).

Uses completely disjoint Phase 8 generator and battle seeds across all 84 six-of-nine
rosters, balanced across strong moveset families, L6 AI behaviors (public, offensive,
defensive, speed, status) + synthetic profiles (accuracy, ko, mixed), and team orderings.
Holdout manifest supports multi-seed evaluation (84 x 6 x 4 = 2,016 canonical battles).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.phase7_canonical import (
    CANONICAL,
    ORDERS,
    STRONG_FAMILIES,
    _axis_rng,
    _choose_moves,
    _order_team,
    enumerate_rosters,
)
from src.phase7_common import json_atomic
from src.phase8_common import PHASE8, PHASE8_SEED_MANIFEST, ROOT
from src.updated_engine import UPDATED_ENGINE_HASH, UpdatedEngineAdapter, digest, ensure_updated_imports

P8_BEHAVIORS = (
    "public_l6",
    "offensive_l6",
    "defensive_l6",
    "speed_l6",
    "status_l6",
    "accuracy",
    "ko",
    "mixed",
)


def generate_phase8_bank(
    adapter: UpdatedEngineAdapter,
    name: str,
    gen_seed: int,
    configs_per_roster: int,
    save: bool = True,
) -> dict[str, Any]:
    ensure_updated_imports()
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM

    intel_path = ROOT / "results" / "phase4" / "canonical_movesets.json"
    intelligence = json.loads(intel_path.read_text(encoding="utf-8")) if intel_path.is_file() else None

    configs = []
    for ri, roster in enumerate(enumerate_rosters()):
        picks = []
        for axis, values in (
            ("moveset_family", STRONG_FAMILIES),
            ("behavior", P8_BEHAVIORS),
            ("team_order", ORDERS),
        ):
            vals = list(values)
            rng = _axis_rng(gen_seed + ri * 2029, roster, f"p8-{axis}")
            rng.shuffle(vals)
            picks.append([vals[i % len(vals)] for i in range(configs_per_roster)])

        for ci, (family, behavior, order) in enumerate(zip(*picks)):
            move_rng = _axis_rng(gen_seed + ri * 2029 + ci * 17, roster, "p8-moves")
            team = [{"species": s, "moves": _choose_moves(adapter.data, s, family, move_rng, intelligence)} for s in roster]
            order_rng = _axis_rng(gen_seed + ri * 2029 + ci * 17, roster, "p8-order")
            team = _order_team(adapter.data, CYNTHIA_PUBLIC_TEAM, team, order, order_rng)
            param_rng = _axis_rng(gen_seed + ri * 2029 + ci * 17, roster, "p8-params")
            params = {
                "accuracy_weight": round(param_rng.uniform(0.75, 1.45), 4),
                "ko_bonus": round(param_rng.uniform(45, 110), 3),
                "mixed_accuracy_weight": round(param_rng.uniform(0.6, 1.15), 4),
            }
            cid = digest({"phase": 8, "seed": gen_seed, "roster": roster, "cell": (family, behavior, order), "index": ci})[:10]
            configs.append({
                "config_id": f"p8-{name[:1]}-r{ri:02d}-c{ci:02d}-{cid}",
                "roster_index": ri,
                "config_index": ci,
                "roster": list(roster),
                "team": team,
                "moveset_family": family,
                "behavior": behavior,
                "behavior_params": params,
                "order_family": order,
                "generator_seed": gen_seed,
                "synthetic": True,
                "public_shuffle": behavior.endswith("_l6"),
                "engine_hash": UPDATED_ENGINE_HASH,
            })

    manifest = {
        "bank": name,
        "generator_seed": gen_seed,
        "design_version": "phase8-independent-factors-v4",
        "factor_levels": {
            "moveset_family": list(STRONG_FAMILIES),
            "behavior": list(P8_BEHAVIORS),
            "order_family": list(ORDERS),
        },
        "roster_count": 84,
        "configurations_per_roster": configs_per_roster,
        "configuration_count": len(configs),
        "engine_hash": UPDATED_ENGINE_HASH,
        "configurations": configs,
    }
    manifest["hash"] = digest({k: v for k, v in manifest.items() if k != "hash"})
    if save:
        json_atomic(PHASE8 / "canonical_banks" / f"{name}_manifest.json", manifest)
    return manifest


def ensure_phase8_banks(adapter: UpdatedEngineAdapter) -> dict[str, dict[str, Any]]:
    blocks = PHASE8_SEED_MANIFEST["phase8_disjoint_blocks"]
    specs = (
        ("training", blocks["canonical_train_bank_gen_seed"], 4),   # 336 configs
        ("validation", blocks["canonical_valid_bank_gen_seed"], 4), # 336 configs
        ("holdout", blocks["canonical_holdout_bank_gen_seed"], 6),  # 504 configs (x4 reps = 2,016)
    )
    out = {}
    for name, gseed, cpr in specs:
        path = PHASE8 / "canonical_banks" / f"{name}_manifest.json"
        if path.is_file():
            out[name] = json.loads(path.read_text(encoding="utf-8"))
        else:
            out[name] = generate_phase8_bank(adapter, name, gseed, cpr, save=True)
    return out


def rotating_train_panel(bank: dict[str, Any], panel_idx: int, num_panels: int = 4, config_slot: int = 0) -> tuple[list[dict[str, Any]], list[int]]:
    """Return a stratified 21-roster training slice + matching disjoint battle seeds."""
    cpr = int(bank["configurations_per_roster"])
    base_seed = PHASE8_SEED_MANIFEST["phase8_disjoint_blocks"]["canonical_train_battle_seeds"]["start"]
    cfgs = []
    seeds = []
    p = panel_idx % num_panels
    slot = (config_slot + (panel_idx // num_panels)) % cpr
    for ri in range(p, 84, num_panels):
        idx = ri * cpr + slot
        cfgs.append(bank["configurations"][idx])
        seeds.append(base_seed + idx)
    return cfgs, seeds


def full_84_schedule(bank: dict[str, Any], battle_seed_start: int, reps_per_config: int = 1, max_configs_per_roster: int | None = None) -> tuple[list[dict[str, Any]], list[int]]:
    """Expand bank into paired (configs, battle_seeds) across all 84 rosters."""
    cpr = int(bank["configurations_per_roster"])
    use_cpr = min(cpr, max_configs_per_roster) if max_configs_per_roster else cpr
    cfgs = []
    seeds = []
    n_cfg = len(bank["configurations"])
    for c in bank["configurations"]:
        if c["config_index"] >= use_cpr:
            continue
        flat_idx = c["roster_index"] * cpr + c["config_index"]
        for rep in range(reps_per_config):
            cfgs.append(c)
            seeds.append(battle_seed_start + rep * (n_cfg + 100) + flat_idx)
    return cfgs, seeds


if __name__ == "__main__":
    adapter = UpdatedEngineAdapter(cache_path=PHASE8 / "_init_unused.sqlite", verify=False)
    try:
        banks = ensure_phase8_banks(adapter)
        print(json.dumps({
            k: {
                "rosters": v["roster_count"],
                "cpr": v["configurations_per_roster"],
                "total_configs": v["configuration_count"],
                "hash": v["hash"][:16],
            }
            for k, v in banks.items()
        }, indent=2))
    finally:
        adapter.close()
