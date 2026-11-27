"""Clean experimental critical-hit mechanics harness (NEVER modifies official_simulator/ or updated_simulator/).

Implements exact C0..C5 symmetric critical-hit scenarios plus secondary 1.5x crit-damage
sensitivity by passing dataclasses.replace(get_mechanics(), ...) to updated_simulator.engine.battle.Battle.
Also verifies exact C0 parity against untouched official runner and empirical crit frequencies vs theory.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

from src.phase7_common import json_atomic
from src.phase9_5_common import PHASE9_5, PHASE9_5_SEED_MANIFEST
from src.updated_engine import UPDATED_DIR, ensure_updated_imports

BASE_CRIT_PROBS: tuple[float, ...] = (0.0625, 0.125, 0.25, 1.0 / 3.0, 0.5)

CRIT_SCENARIOS: dict[str, dict[str, Any]] = {
    "C0": {
        "id": "C0",
        "label": "baseline_nominal",
        "formula": "p_new = p_orig",
        "crit_multiplier": 2.0,
        "probs": [round(p, 8) for p in BASE_CRIT_PROBS],
        "is_stress_only": False,
        "description": "Exact nominal updated_simulator stage probabilities (1/16, 1/8, 1/4, 1/3, 1/2), 2.0x crit.",
    },
    "C1": {
        "id": "C1",
        "label": "multiplicative_1_2x",
        "formula": "p_new = min(1.0, 1.2 * p_orig)",
        "crit_multiplier": 2.0,
        "probs": [round(min(1.0, 1.2 * p), 8) for p in BASE_CRIT_PROBS],
        "is_stress_only": False,
        "description": "Multiplicative 1.2x scaling of baseline stage probabilities (e.g. 0.075 at stage 0, 0.15 at stage 1).",
    },
    "C2": {
        "id": "C2",
        "label": "floor_0_20",
        "formula": "p_new = max(p_orig, 0.20)",
        "crit_multiplier": 2.0,
        "probs": [round(max(p, 0.20), 8) for p in BASE_CRIT_PROBS],
        "is_stress_only": False,
        "description": "Floor crit rate at 0.20 (stage 0/1 become 0.20; higher stages retain 0.25, 1/3, 0.50).",
    },
    "C3": {
        "id": "C3",
        "label": "additive_plus_0_20",
        "formula": "p_new = min(1.0, p_orig + 0.20)",
        "crit_multiplier": 2.0,
        "probs": [round(min(1.0, p + 0.20), 8) for p in BASE_CRIT_PROBS],
        "is_stress_only": False,
        "description": "Additive +0.20 crit shift (stage 0 -> 0.2625, stage 1 -> 0.325, stage 2 -> 0.45).",
    },
    "C4": {
        "id": "C4",
        "label": "flat_0_20",
        "formula": "p_new = 0.20",
        "crit_multiplier": 2.0,
        "probs": [0.20, 0.20, 0.20, 0.20, 0.20],
        "is_stress_only": False,
        "description": "Uniform flat 0.20 critical-hit probability across all moves ignoring high-crit stages.",
    },
    "C5": {
        "id": "C5",
        "label": "extreme_plus_0_2875",
        "formula": "p_new = min(1.0, p_orig + 0.2875)",
        "crit_multiplier": 2.0,
        "probs": [round(min(1.0, p + 0.2875), 8) for p in BASE_CRIT_PROBS],
        "is_stress_only": True,
        "description": "Extreme additive stress scenario (stage 0 -> 0.35, stage 1 -> 0.4125). Stress margin only.",
    },
    "C3_15X": {
        "id": "C3_15X",
        "label": "secondary_crit_mult_1_5x",
        "formula": "p_new = min(1.0, p_orig + 0.20), mult = 1.5",
        "crit_multiplier": 1.5,
        "probs": [round(min(1.0, p + 0.20), 8) for p in BASE_CRIT_PROBS],
        "is_stress_only": True,
        "description": "Non-confirmed secondary sensitivity check combining C3 probabilities with 1.5x Gen 6+ crit damage.",
    },
}


def make_mechanics_config(scenario_id: str):
    """Build an isolated MechanicsConfig without mutating updated_simulator defaults."""
    ensure_updated_imports()
    from engine.config import get_mechanics

    if scenario_id not in CRIT_SCENARIOS:
        raise ValueError(f"Unknown crit scenario: {scenario_id}")
    spec = CRIT_SCENARIOS[scenario_id]
    base_cfg = get_mechanics()
    return replace(
        base_cfg,
        crit_stage_probabilities=list(spec["probs"]),
        crit_multiplier=float(spec["crit_multiplier"]),
    )


def save_crit_scenario_definitions() -> dict[str, Any]:
    out = {
        "base_stage_probabilities": list(BASE_CRIT_PROBS),
        "primary_scenarios": ["C0", "C1", "C2", "C3", "C4", "C5"],
        "secondary_sensitivity_scenarios": ["C3_15X"],
        "scenarios": CRIT_SCENARIOS,
    }
    json_atomic(PHASE9_5 / "crit_scenario_definitions.json", out)
    return out


def verify_crit_mechanics() -> dict[str, Any]:
    """Task 4 verification:
    1) Verify C0 experimental harness reproduces untouched official Battle 100% deterministically (winner, turns, full logs).
    2) Verify empirical critical-hit hit frequencies across C0..C5 match theoretical stage-0 & stage-1 formulas.
    """
    ensure_updated_imports()
    from engine.baseline_policy import choose_move as baseline_choose_move
    from engine.battle import Battle
    from engine.cynthia import CynthiaBot
    from engine.data import load_all
    from engine.runner import run_battle as official_run_battle

    save_crit_scenario_definitions()
    data = load_all(UPDATED_DIR / "cynthia_data")
    base_seed = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]["crit_verification"]["start"]

    ex_team = json.loads((UPDATED_DIR / "examples" / "team_example.json").read_text(encoding="utf-8"))
    if isinstance(ex_team, dict):
        ex_team = ex_team.get("pokemon", ex_team)
    p9_team = json.loads((PHASE9_5 / "frozen" / "final_team.json").read_text(encoding="utf-8"))["team"]

    # 1. Exact C0 parity vs untouched official_run_battle across 20 seeds (example team + P9 team under baseline)
    c0_cfg = make_mechanics_config("C0")
    parity_checks = []
    parity_failures = 0
    for idx, team in enumerate([ex_team] * 10 + [p9_team] * 10):
        seed = base_seed + idx
        off = official_run_battle(team, seed=seed, variant="public", policy=None, debug=True)

        cynthia = CynthiaBot(variant="public")
        battle = Battle(
            team_a=team,
            team_b=cynthia.team_for_seed(seed),
            seed=seed,
            data=data,
            config=c0_cfg,
            debug=True,
            variant="public",
        )
        while not battle.is_over:
            if battle.needs_replacement("a"):
                oa = battle.observation("a")
                aa = baseline_choose_move(oa)
                ls = [x["index"] for x in oa["legal_actions"] if x["action"] == "switch"]
                battle.replace("a", aa["index"] if aa.get("action") == "switch" and aa.get("index") in ls else ls[0])
            if battle.needs_replacement("b"):
                ob = battle.observation("b")
                ab = cynthia.choose_move(ob)
                ls = [x["index"] for x in ob["legal_actions"] if x["action"] == "switch"]
                battle.replace("b", ab["index"] if ab.get("action") == "switch" and ab.get("index") in ls else ls[0])
            if battle.is_over:
                break
            battle.step(baseline_choose_move(battle.observation("a")), cynthia.choose_move(battle.observation("b")))

        same_winner = off["winner"] == battle.winner
        same_turns = off["turns"] == battle.turn
        same_logs = off["log"] == battle.log
        if not (same_winner and same_turns and same_logs):
            parity_failures += 1
        parity_checks.append({
            "seed": seed,
            "same_winner": same_winner,
            "same_turns": same_turns,
            "same_full_log": same_logs,
            "log_events": len(battle.log),
        })

    # 2. Empirical stage-0 and stage-1 crit frequency verification across C0..C5
    probe_s0 = [
        {"species": "snorlax", "moves": ["brick-break", "body-slam", "crunch", "ice-punch"]},
        {"species": "blissey", "moves": ["brick-break", "water-pulse", "shadow-ball", "ice-beam"]},
        {"species": "steelix", "moves": ["iron-head", "earthquake", "crunch", "rock-slide"]},
        {"species": "milotic", "moves": ["surf", "ice-beam", "aqua-tail", "water-pulse"]},
        {"species": "registeel", "moves": ["brick-break", "earthquake", "iron-head", "rock-slide"]},
        {"species": "hippowdon", "moves": ["earthquake", "crunch", "ice-fang", "fire-fang"]},
    ]
    probe_s1 = [
        {"species": "weavile", "moves": ["night-slash", "slash", "shadow-claw", "night-slash"]},
        {"species": "gallade", "moves": ["night-slash", "psycho-cut", "leaf-blade", "stone-edge"]},
        {"species": "heracross", "moves": ["stone-edge", "night-slash", "shadow-claw", "stone-edge"]},
        {"species": "drapion", "moves": ["night-slash", "cross-poison", "slash", "night-slash"]},
        {"species": "honchkrow", "moves": ["night-slash", "sky-attack", "night-slash", "slash"]},
        {"species": "machamp", "moves": ["cross-chop", "stone-edge", "karate-chop", "cross-chop"]},
    ]
    freq_results: dict[str, Any] = {}
    all_freq_within_bounds = True

    def _first_legal_move(obs: dict[str, Any]) -> dict[str, Any]:
        lg = obs.get("legal_actions", [])
        ms = [a for a in lg if a.get("action") == "move"]
        if ms:
            return ms[0]
        sws = [a for a in lg if a.get("action") == "switch"]
        return sws[0] if sws else {"action": "struggle"}

    for sc_id in ("C0", "C1", "C2", "C3", "C4", "C5"):
        cfg = make_mechanics_config(sc_id)
        sc_stats: dict[str, Any] = {}
        for stage_label, team_probe, target_stage, expected_p in (
            ("stage_0", probe_s0, 0, CRIT_SCENARIOS[sc_id]["probs"][0]),
            ("stage_1", probe_s1, 1, CRIT_SCENARIOS[sc_id]["probs"][1]),
        ):
            crits = 0
            hits = 0
            b_i = 0
            while hits < 1000 and b_i < 250:
                bseed = base_seed + 1000 + 300 * int(sc_id[1]) + 150 * target_stage + b_i
                b_i += 1
                b = Battle(team_a=team_probe, team_b=team_probe, seed=bseed, data=data, config=cfg, debug=True, variant="public")
                while not b.is_over:
                    if b.needs_replacement("a"):
                        sws = [x["index"] for x in b.observation("a")["legal_actions"] if x["action"] == "switch"]
                        b.replace("a", sws[0])
                    if b.needs_replacement("b"):
                        sws = [x["index"] for x in b.observation("b")["legal_actions"] if x["action"] == "switch"]
                        b.replace("b", sws[0])
                    if b.is_over:
                        break
                    b.step(_first_legal_move(b.observation("a")), _first_legal_move(b.observation("b")))
                for i_e, ev in enumerate(b.log):
                    if ev.get("type") == "move_used":
                        mv_obj = data.moves.get(ev.get("move", ""))
                        if not mv_obj or (mv_obj.crit_rate or 0) != target_stage:
                            continue
                        att_side = ev.get("side")
                        def_side = "b" if att_side == "a" else "a"
                        for j_e in range(i_e + 1, min(len(b.log), i_e + 8)):
                            nxt = b.log[j_e]
                            if nxt.get("turn") != ev.get("turn") or nxt.get("type") in ("move_used", "switch", "faint", "battle_end", "miss"):
                                break
                            if nxt.get("type") == "damage" and nxt.get("side") == def_side and nxt.get("note") != "Struggle recoil" and nxt.get("effectiveness", 1.0) > 0:
                                hits += 1
                                if nxt.get("crit"):
                                    crits += 1
            emp = crits / hits if hits > 0 else 0.0
            se = math.sqrt(expected_p * (1.0 - expected_p) / max(1, hits))
            z = abs(emp - expected_p) / max(1e-9, se)
            ok = hits >= 500 and z <= 3.5
            if not ok:
                all_freq_within_bounds = False
            sc_stats[stage_label] = {
                "expected_p": round(expected_p, 6),
                "empirical_p": round(emp, 6),
                "crits": crits,
                "hits": hits,
                "std_err": round(se, 6),
                "z_score": round(z, 3),
                "within_3_5_sigma": ok,
            }
        freq_results[sc_id] = sc_stats

    report = {
        "c0_vs_official_parity": {
            "battles_tested": len(parity_checks),
            "parity_failures": parity_failures,
            "all_exact_match": parity_failures == 0,
            "sample_check": parity_checks[0],
        },
        "empirical_crit_frequencies": freq_results,
        "all_frequencies_within_bounds": all_freq_within_bounds,
    }
    json_atomic(PHASE9_5 / "crit_mechanics_verification.json", report)
    return report


if __name__ == "__main__":
    res = verify_crit_mechanics()
    print(json.dumps(res, indent=2))
