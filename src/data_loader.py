"""Load and export the legal Gen 1-4 roster using official engine rules."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine.data import GameData, load_all, is_move_supported  # noqa: E402
from engine.stats import calc_stats  # noqa: E402

RESULTS_DIR = ROOT / "results"


def get_data() -> GameData:
    """Load source-of-truth data shipped with the recovered official engine."""
    return load_all(ENGINE_DIR / "cynthia_data")


def legal_roster(data: GameData | None = None) -> list[dict[str, Any]]:
    data = data or get_data()
    roster = []
    for p in sorted(data.pokemon.values(), key=lambda mon: mon.identifier):
        if not (1 <= p.generation <= 4 and p.is_default_form):
            continue
        if p.is_legendary or p.is_mythical:
            continue
        stats = calc_stats(p, level=50, iv=31, ev=0)
        moves = sorted(
            move_id
            for move_id in data.learnsets.get(p.identifier, set())
            if move_id in data.moves
            and data.moves[move_id].learnable_in_gen4
            and is_move_supported(data.moves[move_id])
        )
        roster.append({
            "species": p.identifier,
            "name": p.name,
            "pokemon_id": p.pokemon_id,
            "species_id": p.species_id,
            "generation": p.generation,
            "cost": p.cost,
            "type1": p.type1,
            "type2": p.type2 or "",
            "types": list(p.types),
            "hp_base": p.hp,
            "attack_base": p.attack,
            "defense_base": p.defense,
            "sp_atk_base": p.sp_atk,
            "sp_def_base": p.sp_def,
            "speed_base": p.speed,
            "bst": p.bst,
            "hp": stats["hp"],
            "atk": stats["atk"],
            "def": stats["def"],
            "spa": stats["spa"],
            "spd": stats["spd"],
            "spe": stats["spe"],
            "fully_evolved": p.fully_evolved,
            "is_baby": p.is_baby,
            "legal_move_count": len(moves),
            "team_eligible": len(moves) >= 4,
            "legal_moves": moves,
        })
    return roster


def export_legal_database(out_dir: Path | str = RESULTS_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = get_data()
    roster = legal_roster(data)
    pokemon_path = out_dir / "legal_pokemon.csv"
    move_path = out_dir / "legal_moves.csv"

    pokemon_fields = [k for k in roster[0] if k not in {"types", "legal_moves"}]
    with pokemon_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pokemon_fields)
        writer.writeheader()
        for row in roster:
            writer.writerow({k: row[k] for k in pokemon_fields})

    move_rows = []
    for mon in roster:
        for move_id in mon["legal_moves"]:
            m = data.moves[move_id]
            move_rows.append({
                "species": mon["species"], "pokemon_name": mon["name"], "cost": mon["cost"],
                "move": move_id, "move_name": m.name, "type": m.type,
                "category": m.category, "power": m.power, "accuracy": m.accuracy,
                "pp": m.pp, "priority": m.priority, "drain": m.drain,
                "healing": m.healing, "crit_rate": m.crit_rate,
                "min_hits": m.min_hits, "max_hits": m.max_hits,
                "effect_category": m.effect_category,
                "learnset_methods": "|".join(data.learnset_details.get((mon["species"], move_id), ())),
            })
    move_fields = list(move_rows[0]) if move_rows else []
    with move_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=move_fields)
        writer.writeheader()
        writer.writerows(move_rows)
    return roster, move_rows


if __name__ == "__main__":
    mons, moves = export_legal_database()
    print(f"Exported {len(mons)} legal Pokemon and {len(moves)} species-move rows to {RESULTS_DIR}")
