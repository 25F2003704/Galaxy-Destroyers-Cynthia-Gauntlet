"""Portable 4-arm x 1,000-seed local benchmark evaluating team.json & policy.py.

Requires updated_simulator/ via CYNTHIA_SIMULATOR_DIR env var or local directory.
Stores outputs strictly under results/final_benchmark/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.phase7_canonical import ORDERS, STRONG_FAMILIES, _axis_rng, _choose_moves, _order_team, enumerate_rosters
from src.phase7_common import json_atomic
from src.phase7_damage_model import ExactDamageModel
from src.phase7_opponent_model import CalibratedOpponentModel
from src.phase8_canonical import P8_BEHAVIORS
from src.phase8_common import compute_canonical_metrics
from src.phase8_runner import _L6_MAP_8
from src.phase9_5_crit_engine import make_mechanics_config
from src.phase9_5_runner import _synth_opp_legacy
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, UpdatedEngineAdapter, ensure_updated_imports, summarize_outcome, verify_updated_integrity

ROOT = Path(__file__).resolve().parents[1]
TEAM_PATH = ROOT / "team.json"
POLICY_PATH = ROOT / "policy.py"
OUT_DIR = ROOT / "results" / "final_benchmark"

EXPECTED_TEAM_SHA = "d3ee7023ca0a28a41d2d45f69913ef3c1f638c331fef16f96c7d27de734845b6"
EXPECTED_POLICY_SHA = "ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea"

SEED_START = 7000000
N_SEEDS = 1000
BANK_GEN_SEED = 7100001

_W_ADAPTER: UpdatedEngineAdapter | None = None
_W_POL: Any = None
_W_BOTS: dict[str, Any] = {}
_W_CFGS: dict[str, Any] = {}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_bench_worker(policy_file: str) -> None:
    global _W_ADAPTER, _W_POL, _W_BOTS, _W_CFGS
    ensure_updated_imports()
    _W_ADAPTER = UpdatedEngineAdapter(cache_path=OUT_DIR / "_worker_unused.sqlite", verify=False)
    _W_POL = _W_ADAPTER._load_policy_callable(Path(policy_file), sandbox=False)
    _W_BOTS = {}
    _W_CFGS = {
        "C0": make_mechanics_config("C0"),
        "C3": make_mechanics_config("C3"),
    }


def _get_bot(variant: str):
    from engine.cynthia import CynthiaBot

    if variant not in _W_BOTS:
        _W_BOTS[variant] = CynthiaBot(variant=variant)
    b = _W_BOTS[variant]
    b.reset()
    return b


def _run_bench_task(task: dict[str, Any]) -> dict[str, Any]:
    arm = task["arm"]
    team = task["team"]
    seed = int(task["seed"])
    use_custom = bool(task["use_custom"])
    mode = task["mode"]
    crit_id = task["crit_id"]
    opp_cfg = task.get("opp_config")

    pfn = _W_POL if use_custom else _W_ADAPTER._baseline
    if mode == "fair_public":
        raw = _W_ADAPTER.run_battle(
            team,
            seed,
            variant="public",
            policy=None if not use_custom else pfn,
            policy_id="sub_policy" if use_custom else "P0_default",
            redirect_policy_variant=False,
            use_cache=False,
        )
        summ = summarize_outcome(raw)
        summ["seed"] = seed
        summ["arm"] = arm
        return summ

    data = _W_ADAPTER.data
    Battle = _W_ADAPTER._Battle
    cfg = _W_CFGS[crit_id]
    behavior = opp_cfg["behavior"]
    if behavior in _L6_MAP_8:
        bot = _get_bot(_L6_MAP_8[behavior])
        bot.team = [dict(p) for p in opp_cfg["team"]]
        b_team = bot.team_for_seed(seed) if opp_cfg.get("public_shuffle", True) else opp_cfg["team"]
        opp_fn = lambda o: bot.choose_move(o)
        v_lbl = _L6_MAP_8[behavior]
    else:
        b_team = opp_cfg["team"]
        opp_fn = lambda o: _synth_opp_legacy(o, opp_cfg, data)
        v_lbl = opp_cfg["config_id"]

    battle = Battle(team_a=team, team_b=b_team, seed=seed, data=data, config=cfg, debug=False, variant=v_lbl if behavior in _L6_MAP_8 else "final_bench_canonical")
    fallbacks: list[dict[str, Any]] = []

    def _call_a(obs: dict[str, Any], forced: bool = False) -> dict[str, Any]:
        if hasattr(pfn, "last_fallback_reason"):
            pfn.last_fallback_reason = None
        act = pfn(obs)
        reason = getattr(pfn, "last_fallback_reason", None)
        if reason:
            fallbacks.append({"turn": battle.turn, "reason": reason})
            return act
        if forced:
            ls = [a["index"] for a in obs.get("legal_actions", []) if a.get("action") == "switch"]
            if not isinstance(act, dict) or act.get("action") != "switch" or act.get("index") not in ls:
                fallbacks.append({"turn": battle.turn, "reason": f"illegal_switch:{act}"})
                return _W_ADAPTER._baseline(obs)
        elif not battle._is_legal("a", act):
            fallbacks.append({"turn": battle.turn, "reason": f"illegal_action:{act}"})
            return _W_ADAPTER._baseline(obs)
        return act

    while not battle.is_over:
        if battle.needs_replacement("a"):
            obs_a = battle.observation("a")
            act_a = _call_a(obs_a, forced=True)
            ls = [a["index"] for a in obs_a.get("legal_actions", []) if a.get("action") == "switch"]
            idx = act_a.get("index") if act_a.get("action") == "switch" and act_a.get("index") in ls else (ls[0] if ls else 0)
            battle.replace("a", idx)
        if battle.needs_replacement("b"):
            obs_b = battle.observation("b")
            act_b = opp_fn(obs_b)
            ls = [a["index"] for a in obs_b.get("legal_actions", []) if a.get("action") == "switch"]
            idx = act_b.get("index") if act_b.get("action") == "switch" and act_b.get("index") in ls else (ls[0] if ls else 0)
            battle.replace("b", idx)
        if battle.is_over:
            break
        if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
            battle.step(_call_a(battle.observation("a"), forced=False), opp_fn(battle.observation("b")))

    raw = {
        "result": "win" if battle.winner == "a" else "loss",
        "winner": battle.winner,
        "turns": battle.turn,
        "end_reason": battle.end_reason,
        "variant": v_lbl,
        "policy_fallbacks": fallbacks,
        "first_faint_a": battle.first_faint.get("a"),
        "first_faint_b": battle.first_faint.get("b"),
        "survivors_hp": {
            "a": {p.species: p.current_hp for p in battle.teams["a"] if not p.fainted},
            "b": {p.species: p.current_hp for p in battle.teams["b"] if not p.fainted},
        },
        "log": battle.log,
    }
    summ = summarize_outcome(raw)
    summ["seed"] = seed
    summ["arm"] = arm
    summ["config_id"] = opp_cfg["config_id"]
    return summ


def _build_balanced_1000_canonical_bank(adapter: UpdatedEngineAdapter) -> list[dict[str, Any]]:
    rng = _axis_rng(BANK_GEN_SEED, "balanced_1000")
    rosters = enumerate_rosters()
    dm = ExactDamageModel.from_updated_data(adapter.data)
    om = CalibratedOpponentModel(dm)
    base_teams: dict[tuple[tuple[str, ...], str], list[dict[str, Any]]] = {}
    for fam in STRONG_FAMILIES:
        for r in rosters:
            ordered = _order_team(list(r), ORDERS[rng.randrange(len(ORDERS))], rng, dm)
            base_teams[(r, fam)] = [{"species": sp, "moves": _choose_moves(sp, fam, dm, om, rng)} for sp in ordered]

    by_round: list[list[dict[str, Any]]] = []
    for k in range(12):
        round_cfgs = []
        shuffled = list(rosters)
        rng.shuffle(shuffled)
        for ri, r in enumerate(shuffled):
            fam = STRONG_FAMILIES[(ri + k) % len(STRONG_FAMILIES)]
            beh = P8_BEHAVIORS[(ri + 3 * k) % len(P8_BEHAVIORS)]
            round_cfgs.append({
                "config_id": f"bench1000_k{k:02d}_r{ri:02d}",
                "roster": list(r),
                "moveset_family": fam,
                "behavior": beh,
                "public_shuffle": True,
                "team": base_teams[(r, fam)],
            })
        by_round.append(round_cfgs)
    return [c for rnd in by_round for c in rnd][:N_SEEDS]


def _wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)


def _mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return float(min(1.0, 2.0 * tail))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()

    eng_info = verify_updated_integrity() if (ROOT / "engine_versions").is_dir() else {"engine_hash": UPDATED_ENGINE_HASH, "note": "manifest_external"}
    team_sha_before = _sha256(TEAM_PATH)
    pol_sha_before = _sha256(POLICY_PATH)
    assert team_sha_before == EXPECTED_TEAM_SHA, f"Team SHA mismatch: {team_sha_before}"
    assert pol_sha_before == EXPECTED_POLICY_SHA, f"Policy SHA mismatch: {pol_sha_before}"

    team_raw = json.loads(TEAM_PATH.read_text(encoding="utf-8"))
    team = [{"species": x["species"], "moves": list(x["moves"])} for x in (team_raw.get("team", team_raw) if isinstance(team_raw, dict) else team_raw)]

    adapter = UpdatedEngineAdapter(cache_path=OUT_DIR / "_main_unused.sqlite", verify=False)
    try:
        ok_team, errs = adapter.validate_team(team)
        assert ok_team, f"Illegal team: {errs}"
        can_cfgs_1000 = _build_balanced_1000_canonical_bank(adapter)
    finally:
        adapter.close()
    (OUT_DIR / "_main_unused.sqlite").unlink(missing_ok=True)

    seeds = [SEED_START + i for i in range(N_SEEDS)]
    arms_spec = [
        ("1_public_custom_policy", True, "fair_public", "C0", [None] * N_SEEDS),
        ("2_public_default_policy", False, "fair_public", "C0", [None] * N_SEEDS),
        ("3_canonical_C0_custom_policy", True, "canonical", "C0", can_cfgs_1000),
        ("4_canonical_C3_plus020_custom_policy", True, "canonical", "C3", can_cfgs_1000),
    ]

    ctx = mp.get_context("spawn")
    arm_results: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=ctx, initializer=_init_bench_worker, initargs=(str(POLICY_PATH),)) as pool:
        for arm_name, use_c, mode, crit_id, cfgs in arms_spec:
            tasks = [
                {"arm": arm_name, "team": team, "seed": s, "use_custom": use_c, "mode": mode, "crit_id": crit_id, "opp_config": c}
                for s, c in zip(seeds, cfgs)
            ]
            res = list(pool.map(_run_bench_task, tasks, chunksize=12))
            arm_results[arm_name] = res

    (OUT_DIR / "_worker_unused.sqlite").unlink(missing_ok=True)
    total_wall_s = round(time.perf_counter() - t_wall0, 2)
    team_sha_after = _sha256(TEAM_PATH)
    pol_sha_after = _sha256(POLICY_PATH)
    assert team_sha_before == team_sha_after and pol_sha_before == pol_sha_after

    summary_rows = []
    for arm_name, use_c, mode, crit_id, cfgs in arms_spec:
        res = arm_results[arm_name]
        wins = sum(1 for r in res if r["result"] == "win")
        win_turns = [r["turns"] for r in res if r["result"] == "win"]
        fb = sum(int(r.get("fallback_count", 0)) for r in res)
        ci_lo, ci_hi = _wilson_ci(wins, N_SEEDS)
        row: dict[str, Any] = {
            "arm": arm_name,
            "battles": N_SEEDS,
            "wins": wins,
            "losses": N_SEEDS - wins,
            "win_pct": round(wins / N_SEEDS * 100.0, 2),
            "ci95_lo_pct": round(ci_lo * 100.0, 2),
            "ci95_hi_pct": round(ci_hi * 100.0, 2),
            "avg_winning_turns": round(sum(win_turns) / len(win_turns), 3) if win_turns else None,
            "fallbacks": fb,
        }
        if mode == "canonical":
            cm = compute_canonical_metrics(res, cfgs)
            row["canonical_macro_pct"] = round(cm["macro_mean"] * 100.0, 2)
            row["canonical_q10_pct"] = round(cm["q10_roster"] * 100.0, 2)
            row["canonical_worst_pct"] = round(cm["worst_roster"] * 100.0, 2)
        summary_rows.append(row)

    rng = random.Random(7000999)

    def _paired(name_a: str, name_b: str, rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
        ya = [1 if r["result"] == "win" else 0 for r in rows_a]
        yb = [1 if r["result"] == "win" else 0 for r in rows_b]
        diff = (sum(ya) - sum(yb)) / N_SEEDS
        d_vec = [a - b for a, b in zip(ya, yb)]
        boots = sorted(sum(rng.choices(d_vec, k=N_SEEDS)) / N_SEEDS for _ in range(10000))
        a_only = sum(1 for a, b in zip(ya, yb) if a == 1 and b == 0)
        b_only = sum(1 for a, b in zip(ya, yb) if a == 0 and b == 1)
        return {
            "comparison": f"{name_a} minus {name_b}",
            "n_common_seeds": N_SEEDS,
            "wins_first": sum(ya),
            "wins_second": sum(yb),
            "delta_pp": round(diff * 100.0, 2),
            "paired_ci95_lo_pp": round(boots[250] * 100.0, 2),
            "paired_ci95_hi_pp": round(boots[9750] * 100.0, 2),
            "both_win": sum(1 for a, b in zip(ya, yb) if a == 1 and b == 1),
            "both_loss": sum(1 for a, b in zip(ya, yb) if a == 0 and b == 0),
            "first_only_win": a_only,
            "second_only_win": b_only,
            "mcnemar_exact_p": _mcnemar_exact_p(a_only, b_only),
        }

    with open(OUT_DIR / "final_benchmark_summary.csv", "w", encoding="utf-8", newline="") as f:
        keys = ["arm", "battles", "wins", "losses", "win_pct", "ci95_lo_pct", "ci95_hi_pct", "avg_winning_turns", "fallbacks", "canonical_macro_pct", "canonical_q10_pct", "canonical_worst_pct"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary_rows)

    full_report = {
        "evaluated_team_file": "team.json",
        "evaluated_policy_file": "policy.py",
        "engine_hash": UPDATED_ENGINE_HASH,
        "engine_integrity": eng_info,
        "hashes": {"team": team_sha_after, "policy": pol_sha_after},
        "common_seeds": {"start": SEED_START, "end": SEED_START + N_SEEDS - 1, "count": N_SEEDS, "canonical_bank_gen_seed": BANK_GEN_SEED},
        "total_runtime_seconds": total_wall_s,
        "arms": summary_rows,
        "paired_comparisons": {
            "custom_over_default_public": _paired("Arm1_public_custom", "Arm2_public_default", arm_results["1_public_custom_policy"], arm_results["2_public_default_policy"]),
            "additive_c3_over_nominal_c0": _paired("Arm4_canonical_C3", "Arm3_canonical_C0", arm_results["4_canonical_C3_plus020_custom_policy"], arm_results["3_canonical_C0_custom_policy"]),
        },
    }
    json_atomic(OUT_DIR / "final_benchmark_results.json", full_report)
    print(json.dumps(full_report, indent=2))


if __name__ == "__main__":
    main()
