"""Portable dataset update compatibility smoke test against a supplied filtered learnsets.csv.

Runs two isolated subprocesses:
  1. Supplied updated_simulator/ (baseline learnsets.csv)
  2. Ephemeral TemporaryDirectory copy of updated_simulator/ with learnsets.csv
     replaced by the supplied filtered learnsets.csv (--new-learnsets)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEAM_PATH = ROOT / "team.json"
POLICY_PATH = ROOT / "policy.py"
OUT_DIR = ROOT / "results" / "dataset_compatibility_smoke"

EXPECTED_TEAM_SHA = "d3ee7023ca0a28a41d2d45f69913ef3c1f638c331fef16f96c7d27de734845b6"
EXPECTED_POLICY_SHA = "ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea"
SEEDS = list(range(100))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_sim_dir(sim_arg: str | None) -> Path:
    for cand in ([Path(sim_arg)] if sim_arg else []) + ([Path(os.environ["CYNTHIA_SIMULATOR_DIR"])] if os.environ.get("CYNTHIA_SIMULATOR_DIR") else []) + [ROOT / "updated_simulator"]:
        if (cand / "engine" / "runner.py").is_file() and (cand / "cynthia_data").is_dir():
            return cand.resolve()
    raise SystemExit("Supply --sim-dir PATH or set CYNTHIA_SIMULATOR_DIR to updated_simulator/")


def _run_worker(sim_root: Path, p8_tmp: Path, out_json: Path, label: str) -> None:
    sim_root = sim_root.resolve()
    sys.path.insert(0, str(sim_root))
    import src.updated_engine as ue

    ue.UPDATED_DIR = sim_root
    import engine  # type: ignore
    from engine.battle import Battle  # type: ignore
    from engine.cynthia import CynthiaBot  # type: ignore
    from engine.data import is_move_supported, load_all  # type: ignore
    from engine.policy import check_policy_file, load_policy_from_source  # type: ignore
    from engine.runner import parse_team  # type: ignore
    from engine.validator import validate_team  # type: ignore
    import src.phase8_intelligence as p8i

    p8i.UPDATED_DIR = sim_root
    p8i.PHASE8 = p8_tmp
    assert Path(engine.__file__).resolve().is_relative_to(sim_root)

    data = load_all()
    team = parse_team(TEAM_PATH)
    team_valid, team_errors = validate_team(team, data=data)
    policy_check = check_policy_file(POLICY_PATH, sandbox=True)

    supported_moves_by_species = {
        sp: sorted(mid for mid in data.learnsets.get(sp, set()) if mid in data.moves and data.moves[mid].learnable_in_gen4 and is_move_supported(data.moves[mid]))
        for sp in sorted(data.pokemon.keys())
    }
    eligible_species_ordered = [
        sp for sp in sorted(data.pokemon.keys())
        if data.pokemon[sp].is_default_form and not data.pokemon[sp].is_legendary and not data.pokemon[sp].is_mythical and len(supported_moves_by_species[sp]) >= 4
    ]

    p8i.build_p2_intelligence()
    with (p8_tmp / "pokemon_rankings_p2.csv").open("r", encoding="utf-8", newline="") as f:
        p2_rows = list(csv.DictReader(f))
    p2_cands_doc = json.loads((p8_tmp / "candidate_movesets_p2.json").read_text(encoding="utf-8"))
    p2_strength_order = [[int(r["rank_strength"]), r["species"], float(r["overall_p2_strength"]), float(r["point_efficiency"]), r["primary_moves"]] for r in p2_rows]
    p2_efficiency_order = [[int(r["rank_efficiency"]), r["species"], float(r["point_efficiency"]), float(r["overall_p2_strength"])] for r in sorted(p2_rows, key=lambda x: (int(x["rank_efficiency"]), x["species"]))]
    p2_top14 = {sp: list(moves) for sp, moves in sorted(p2_cands_doc["top_legal_moves"].items())}
    p2_cands = {sp: [[c["label"], list(c["moves"])] for c in cands] for sp, cands in sorted(p2_cands_doc["candidates"].items())}

    policy_fn = load_policy_from_source(POLICY_PATH.read_text(encoding="utf-8"), sandbox=False)
    battles = []
    t0 = time.perf_counter()
    for seed in SEEDS:
        bot = CynthiaBot(variant="public")
        battle = Battle(team_a=team, team_b=bot.team_for_seed(seed), seed=seed, data=data, debug=True, variant="public")
        actions_a, actions_b, fallbacks = [], [], []
        while not battle.is_over:
            if battle.needs_replacement("a"):
                obs_a = battle.observation("a")
                if hasattr(policy_fn, "last_fallback_reason"):
                    policy_fn.last_fallback_reason = None  # type: ignore[attr-defined]
                act_a = policy_fn(obs_a)
                if getattr(policy_fn, "last_fallback_reason", None):
                    fallbacks.append({"turn": battle.turn, "reason": policy_fn.last_fallback_reason})
                ls = [a["index"] for a in obs_a.get("legal_actions", []) if a.get("action") == "switch"]
                idx_a = act_a.get("index") if act_a.get("action") == "switch" and act_a.get("index") in ls else (ls[0] if ls else 0)
                actions_a.append({"turn": battle.turn, "phase": "replace", "action": {"action": "switch", "index": idx_a}})
                battle.replace("a", idx_a)
            if battle.needs_replacement("b"):
                obs_b = battle.observation("b")
                act_b = bot.choose_move(obs_b)
                ls = [a["index"] for a in obs_b.get("legal_actions", []) if a.get("action") == "switch"]
                idx_b = act_b.get("index") if act_b.get("action") == "switch" and act_b.get("index") in ls else (ls[0] if ls else 0)
                actions_b.append({"turn": battle.turn, "phase": "replace", "action": {"action": "switch", "index": idx_b}})
                battle.replace("b", idx_b)
            if battle.is_over:
                break
            if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
                act_a = policy_fn(battle.observation("a"))
                act_b = bot.choose_move(battle.observation("b"))
                actions_a.append({"turn": battle.turn, "phase": "turn", "action": act_a})
                actions_b.append({"turn": battle.turn, "phase": "turn", "action": act_b})
                battle.step(act_a, act_b)
        dmg_events = [e for e in battle.log if e.get("type") == "damage"]
        battles.append({
            "seed": seed,
            "result": "win" if battle.winner == "a" else "loss",
            "winner": battle.winner,
            "turns": battle.turn,
            "end_reason": battle.end_reason,
            "policy_fallbacks": fallbacks,
            "actions_a": actions_a,
            "actions_b": actions_b,
            "damage_events": dmg_events,
            "crit_events": [e for e in dmg_events if e.get("crit")],
            "full_log_sha256": _digest_obj(battle.log),
        })

    out_json.write_text(json.dumps({
        "label": label,
        "learnsets_sha256": _sha256(sim_root / "cynthia_data" / "learnsets.csv"),
        "team_valid": team_valid,
        "team_errors": team_errors,
        "policy_check": policy_check,
        "candidate_lists": {
            "species_count": len(supported_moves_by_species),
            "eligible_species_count": len(eligible_species_ordered),
            "eligible_species_ordered": eligible_species_ordered,
            "supported_moves_by_species_sha256": _digest_obj(supported_moves_by_species),
            "p2_strength_order_sha256": _digest_obj(p2_strength_order),
            "p2_efficiency_order_sha256": _digest_obj(p2_efficiency_order),
            "p2_top14_moves_ordered_sha256": _digest_obj(p2_top14),
            "p2_candidates_ordered_sha256": _digest_obj(p2_cands),
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "battles": battles,
    }), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", type=str, default=None, help="Path to updated_simulator/")
    parser.add_argument("--new-learnsets", type=str, default=None, help="Path to newly released learnsets.csv")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--sim-root", type=str)
    parser.add_argument("--p8-tmp", type=str)
    parser.add_argument("--out", type=str)
    parser.add_argument("--label", type=str, default="worker")
    args = parser.parse_args()

    if args.worker:
        _run_worker(Path(args.sim_root), Path(args.p8_tmp), Path(args.out), args.label)
        return

    if not args.new_learnsets:
        raise SystemExit("Supply --new-learnsets PATH/TO/learnsets.csv")
    sim_dir = _resolve_sim_dir(args.sim_dir)
    new_ls = Path(args.new_learnsets).resolve()
    assert _sha256(TEAM_PATH) == EXPECTED_TEAM_SHA
    assert _sha256(POLICY_PATH) == EXPECTED_POLICY_SHA

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cynthia_iso_") as tmp_s:
        tmp_path = Path(tmp_s)
        iso = tmp_path / "updated_simulator_iso"
        shutil.copytree(sim_dir / "engine", iso / "engine")
        shutil.copytree(sim_dir / "config", iso / "config")
        shutil.copytree(sim_dir / "cynthia_data", iso / "cynthia_data")
        (iso / "variants").mkdir(parents=True, exist_ok=True)
        shutil.copy2(sim_dir / "variants" / "public.json", iso / "variants" / "public.json")
        shutil.copy2(new_ls, iso / "cynthia_data" / "learnsets.csv")

        out_a, out_b = tmp_path / "a.json", tmp_path / "b.json"
        for lbl, sroot, p8t, oj in (("orig", sim_dir, tmp_path / "p8a", out_a), ("new", iso, tmp_path / "p8b", out_b)):
            subprocess.run(
                [sys.executable, "-m", "src.dataset_compatibility_smoke", "--worker", "--sim-root", str(sroot), "--p8-tmp", str(p8t), "--out", str(oj), "--label", lbl],
                cwd=str(ROOT), check=True,
            )
        ra, rb = json.loads(out_a.read_text(encoding="utf-8")), json.loads(out_b.read_text(encoding="utf-8"))

    matches = sum(1 for a, b in zip(ra["battles"], rb["battles"]) if a["full_log_sha256"] == b["full_log_sha256"])
    report = {
        "status": "PASS" if matches == len(SEEDS) else "FAIL",
        "full_battle_log_sha256_matches": matches,
        "seeds_tested": len(SEEDS),
        "wins_orig": sum(1 for a in ra["battles"] if a["result"] == "win"),
        "wins_new": sum(1 for b in rb["battles"] if b["result"] == "win"),
        "candidate_hashes_equal": ra["candidate_lists"] == rb["candidate_lists"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
