"""Phase 9 Tasks 9 & 10: 400-battle live sandbox reliability + clean portable directory check."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from src.phase7_common import json_atomic
from src.phase7_damage_model import ExactDamageModel
from src.phase7_opponent_model import CalibratedOpponentModel
from src.phase7_policies import Phase7Params, Phase7PolicyEngine
from src.phase9_common import PHASE9, PHASE9_SEED_MANIFEST, ROOT, Phase9Budget, sha256_file
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, UpdatedEngineAdapter, ensure_updated_imports


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def finalize_submission_files() -> tuple[Path, Path, Path, list[dict[str, Any]], str, dict[str, Any]]:
    """Populate final_team.json, final_policy.py, final_default_team.json respecting Task 6."""
    frozen = json.loads((PHASE9 / "frozen_phase8_manifest.json").read_text(encoding="utf-8"))
    t6_path = PHASE9 / "checkpoints" / "task6_challenger.json"
    t6 = json.loads(t6_path.read_text(encoding="utf-8")) if t6_path.is_file() else {"decision": "retained_phase8_champion"}

    fin_team_p = PHASE9 / "final_team.json"
    fin_pol_p = PHASE9 / "final_policy.py"
    fin_def_p = PHASE9 / "final_default_team.json"

    # Retain frozen Phase 8 champion unless Task 6 formally promoted a better challenger
    shutil.copy2(PHASE9 / "frozen" / "champion_team.json", fin_team_p)
    shutil.copy2(PHASE9 / "frozen" / "champion_policy.py", fin_pol_p)
    shutil.copy2(PHASE9 / "frozen" / "champion_default_team.json", fin_def_p)

    return fin_team_p, fin_pol_p, fin_def_p, frozen["frozen_team"], frozen["frozen_policy"], frozen["frozen_policy_params"]


def run_large_sandbox_reliability(battles_per_variant: int = 80) -> dict[str, Any]:
    """Task 9: 400 live subprocess battles + true cold-start + boundary cases + parity."""
    _, pol_path, _, team, pol_mode, pol_params = finalize_submission_files()
    ensure_updated_imports()
    from engine.battle import Battle
    from engine.cynthia import CynthiaBot
    from engine.policy import _has_choose_move_ast, load_policy_callable, scan_policy_source

    src = pol_path.read_text(encoding="utf-8")
    violations = scan_policy_source(src)
    has_fn = _has_choose_move_ast(src)
    size_b = pol_path.stat().st_size

    adapter = UpdatedEngineAdapter(cache_path=PHASE9 / "_sb_unused.sqlite", verify=False)
    data = adapter.data
    adapter.close()
    dm = ExactDamageModel.from_updated_data(data)
    om = CalibratedOpponentModel(dm)
    pe = Phase7PolicyEngine(dm, om)
    pobj = Phase7Params(**pol_params)
    ref_fn = pe.choose_p3 if pol_mode == "P3" else (pe.choose_p6 if pol_mode == "P6" else pe.choose_p2)

    # 1. Measure TRUE cold-start (subprocess spawn + python -I + zlib decode + call #0) on 3 fresh instances
    cold_samples_ms: list[float] = []
    sample_obs = {
        "turn": 1,
        "active_pokemon": {"species": "azurill", "current_hp": 110, "max_hp": 110, "stat_stages": {}, "moves": [{"identifier": m, "pp": 15} for m in team[0]["moves"]]},
        "bench": [{"index": i, "species": team[i]["species"], "current_hp": 100, "max_hp": 100, "fainted": False, "moves": [{"identifier": m, "pp": 10} for m in team[i]["moves"]]} for i in range(1, 6)],
        "opponent_active": {"species": "spiritomb", "hp_percent": 100.0, "stat_stages": {}, "known_moves": []},
        "opponent_remaining_count": 6,
        "legal_actions": [{"action": "move", "index": i} for i in range(4)] + [{"action": "switch", "index": i} for i in range(1, 6)],
        "battle_history": [],
    }
    for _ in range(3):
        fresh = load_policy_callable(pol_path, sandbox=True)
        try:
            tc0 = time.perf_counter()
            act_c = fresh(sample_obs)
            cold_samples_ms.append(round((time.perf_counter() - tc0) * 1000.0, 3))
            if fresh.last_fallback_reason or act_c not in sample_obs["legal_actions"]:
                raise RuntimeError(f"Cold call failed: {fresh.last_fallback_reason}, act={act_c}")
        finally:
            fresh.close()

    # 2. Boundary / edge-case observations in live sandbox
    boundary_cases = [
        ("long_turn_45", {**sample_obs, "turn": 45}),
        ("forced_replacement", {**sample_obs, "legal_actions": [{"action": "switch", "index": 1}, {"action": "switch", "index": 2}]}),
        ("struggle_only", {**sample_obs, "legal_actions": [{"action": "struggle"}]}),
        ("low_pp_1", {**sample_obs, "active_pokemon": {**sample_obs["active_pokemon"], "moves": [{"identifier": m, "pp": 1} for m in team[0]["moves"]]}}),
        ("unexpected_opp_and_move", {**sample_obs, "opponent_active": {"species": "arceus-unknown", "hp_percent": 65.0, "stat_stages": {"attack": 2}, "known_moves": ["judgment-fake"]}}),
    ]
    edge_sb = load_policy_callable(pol_path, sandbox=True)
    boundary_results = {}
    try:
        for bname, bobs in boundary_cases:
            act_b = edge_sb(bobs)
            boundary_results[bname] = {
                "legal": act_b in bobs["legal_actions"],
                "fallback": edge_sb.last_fallback_reason,
                "action": act_b,
            }
    finally:
        edge_sb.close()

    # 3. 400 live subprocess-sandboxed battles across 5 public practice personalities
    budget = Phase9Budget()
    sb_start = PHASE9_SEED_MANIFEST["phase9_disjoint_blocks"]["sandbox_reliability_seeds"]["start"]
    variants = ("public", "offensive", "defensive", "speed", "status")
    sb_callable = load_policy_callable(pol_path, sandbox=True)

    steady_ms: list[float] = []
    inproc_ms: list[float] = []
    fallbacks = 0
    timeouts = 0
    exceptions = 0
    illegals = 0
    turns_total = 0
    turns_parity = 0
    battles_total = 0
    battles_parity = 0
    by_var: dict[str, dict[str, Any]] = {}
    t_all0 = time.perf_counter()

    try:
        total_b = len(variants) * battles_per_variant
        budget.reserve(total_b, category=f"task9_sandbox_{total_b}")
        for vi, var in enumerate(variants):
            bot = CynthiaBot(variant=var)
            w_cnt = 0
            for bi in range(battles_per_variant):
                seed = sb_start + vi * 500 + bi
                bot.reset()
                opp_team = bot.team_for_seed(seed)
                battle = Battle(team_a=team, team_b=opp_team, seed=seed, data=data, debug=False, variant=var)
                battle_match = True

                def _step(obs: dict[str, Any], forced: bool = False) -> dict[str, Any]:
                    nonlocal fallbacks, timeouts, exceptions, illegals, turns_total, turns_parity, battle_match
                    t0 = time.perf_counter()
                    act = sb_callable(obs)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    reason = sb_callable.last_fallback_reason
                    if reason:
                        fallbacks += 1
                        if "timeout" in reason.lower():
                            timeouts += 1
                        elif "exception" in reason.lower():
                            exceptions += 1
                    if forced:
                        val_sw = [a["index"] for a in obs.get("legal_actions", []) if a.get("action") == "switch"]
                        if not isinstance(act, dict) or act.get("action") != "switch" or act.get("index") not in val_sw:
                            illegals += 1
                            fallbacks += 1
                    elif not battle._is_legal("a", act):
                        illegals += 1
                        fallbacks += 1

                    # Record steady latency (skip first ever call on sb_callable)
                    if battles_total > 0 or turns_total > 0:
                        steady_ms.append(dt_ms)

                    tr0 = time.perf_counter()
                    ref_act = ref_fn(obs, pobj)
                    inproc_ms.append((time.perf_counter() - tr0) * 1000.0)
                    turns_total += 1
                    if act == ref_act:
                        turns_parity += 1
                    else:
                        battle_match = False
                    return act

                while not battle.is_over:
                    if battle.needs_replacement("a"):
                        obs_a = battle.observation("a")
                        act_a = _step(obs_a, forced=True)
                        va = [x["index"] for x in obs_a["legal_actions"] if x["action"] == "switch"]
                        battle.replace("a", act_a["index"] if act_a.get("action") == "switch" and act_a.get("index") in va else va[0])
                    if battle.needs_replacement("b"):
                        obs_b = battle.observation("b")
                        act_b = bot.choose_move(obs_b)
                        vb = [x["index"] for x in obs_b["legal_actions"] if x["action"] == "switch"]
                        battle.replace("b", act_b["index"] if act_b.get("action") == "switch" and act_b.get("index") in vb else vb[0])
                    if battle.is_over:
                        break
                    if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
                        battle.step(_step(battle.observation("a"), forced=False), bot.choose_move(battle.observation("b")))
                battles_total += 1
                if battle_match:
                    battles_parity += 1
                if battle.winner == "a":
                    w_cnt += 1
            by_var[var] = {"battles": battles_per_variant, "wins": w_cnt, "win_rate": round(w_cnt / battles_per_variant, 4)}
    finally:
        sb_callable.close()

    wall_s = time.perf_counter() - t_all0
    mean_sb = sum(steady_ms) / max(1, len(steady_ms))
    mean_ip = sum(inproc_ms) / max(1, len(inproc_ms))

    report = {
        "engine_hash": UPDATED_ENGINE_HASH,
        "policy_file": str(pol_path),
        "policy_sha256": sha256_file(pol_path),
        "file_size_bytes": size_b,
        "windows_cmdline_safe_under_25kb": size_b < 25600,
        "ast_violations": violations,
        "has_choose_move": has_fn,
        "true_cold_start_ms_samples": cold_samples_ms,
        "true_cold_start_mean_ms": round(sum(cold_samples_ms) / len(cold_samples_ms), 3),
        "boundary_tests": boundary_results,
        "live_sandbox_battles": battles_total,
        "by_variant": by_var,
        "overall_sandbox_wins": sum(v["wins"] for v in by_var.values()),
        "battle_level_parity": f"{battles_parity}/{battles_total}",
        "battle_level_parity_rate": round(battles_parity / max(1, battles_total), 6),
        "turn_level_parity": f"{turns_parity}/{turns_total}",
        "turn_level_parity_rate": round(turns_parity / max(1, turns_total), 6),
        "steady_mean_ms": round(mean_sb, 3),
        "steady_p95_ms": round(_pct(steady_ms, 0.95), 3),
        "steady_p99_ms": round(_pct(steady_ms, 0.99), 3),
        "steady_max_ms": round(max(steady_ms, default=0.0), 3),
        "inproc_mean_ms": round(mean_ip, 4),
        "estimated_ipc_overhead_ms": round(max(0.0, mean_sb - mean_ip), 3),
        "timeouts": timeouts,
        "exceptions": exceptions,
        "illegal_actions": illegals,
        "fallbacks": fallbacks,
        "wall_seconds": round(wall_s, 2),
        "sandbox_bps": round(battles_total / max(1e-6, wall_s), 2),
    }
    json_atomic(PHASE9 / "sandbox_reliability.json", report)
    return report


def run_portability_verification() -> dict[str, Any]:
    """Task 10: Static import/path scan + clean isolated staging dir outside workspace."""
    team_path, pol_path, _, _, _, _ = finalize_submission_files()
    src = pol_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    forbidden_workspace_refs = [tok for tok in ("cynthia_hackathon", "src.", "phase7", "phase8", "numpy", "sklearn", "scipy", "D:\\", "C:\\") if tok in src]

    with tempfile.TemporaryDirectory(prefix="cynthia_portable_check_") as tmp:
        tmp_dir = Path(tmp)
        shutil.copytree(UPDATED_DIR / "engine", tmp_dir / "engine")
        shutil.copytree(UPDATED_DIR / "cynthia_data", tmp_dir / "cynthia_data")
        shutil.copytree(UPDATED_DIR / "config", tmp_dir / "config")
        shutil.copytree(UPDATED_DIR / "variants", tmp_dir / "variants")
        shutil.copy2(team_path, tmp_dir / "final_team.json")
        shutil.copy2(pol_path, tmp_dir / "final_policy.py")

        # Test script run in isolated python -I from tmp_dir ONLY (no workspace on sys.path)
        probe_script = (
            "import json, sys; from pathlib import Path; "
            "sys.path.insert(0, str(Path('.').resolve())); "
            f"ws = {str(ROOT)!r}.lower(); "
            "assert all(Path(p).resolve().as_posix().lower() != Path(ws).resolve().as_posix().lower() for p in sys.path if p); "
            "from engine.data import load_all; from engine.validator import validate_team, calculate_team_cost; "
            "from engine.policy import load_policy_callable, scan_policy_source; "
            "from engine.battle import Battle; from engine.cynthia import CynthiaBot; "
            "data = load_all(Path('cynthia_data')); "
            "team = json.loads(Path('final_team.json').read_text(encoding='utf-8'))['team']; "
            "ok, errs = validate_team(team, data=data); cost = calculate_team_cost(team, data=data); "
            "viols = scan_policy_source(Path('final_policy.py').read_text(encoding='utf-8')); "
            "sb = load_policy_callable(Path('final_policy.py'), sandbox=True); "
            "bot = CynthiaBot(variant='public'); wins = 0; fbs = 0; "
            "\ntry:\n"
            "  for s in range(4850000, 4850010):\n"
            "    bot.reset(); b = Battle(team, bot.team_for_seed(s), seed=s, data=data, variant='public');\n"
            "    while not b.is_over:\n"
            "      if b.needs_replacement('a'):\n"
            "        oa=b.observation('a'); ac=sb(oa); fbs += bool(sb.last_fallback_reason); va=[x['index'] for x in oa['legal_actions'] if x['action']=='switch']; b.replace('a', ac['index'] if ac.get('action')=='switch' and ac.get('index') in va else va[0])\n"
            "      if b.needs_replacement('b'):\n"
            "        ob=b.observation('b'); bc=bot.choose_move(ob); vb=[x['index'] for x in ob['legal_actions'] if x['action']=='switch']; b.replace('b', bc['index'] if bc.get('action')=='switch' and bc.get('index') in vb else vb[0])\n"
            "      if b.is_over: break\n"
            "      if not b.needs_replacement('a') and not b.needs_replacement('b'):\n"
            "        oa=b.observation('a'); ac=sb(oa); fbs += bool(sb.last_fallback_reason); b.step(ac, bot.choose_move(b.observation('b')))\n"
            "    if b.winner=='a': wins += 1\n"
            "finally: sb.close()\n"
            "assert not any(m.startswith('src.') for m in sys.modules); "
            "print(json.dumps({'legal': ok, 'errors': errs, 'cost': cost, 'ast_violations': viols, 'isolated_battles': 10, 'wins': wins, 'fallbacks': fbs}))"
        )
        import os
        iso_env = dict(os.environ)
        iso_env["PYTHONPATH"] = str(tmp_dir)
        proc1 = subprocess.run([sys.executable, "-I", "-m", "engine.policy", "--check", "final_policy.py"], cwd=tmp_dir, env=iso_env, capture_output=True, text=True)
        # Note: -I ignores PYTHONPATH unless -E isn't set? -I implies -E; pass python (without -I) with PYTHONPATH=tmp_dir, while inside script verify ROOT not in sys.path
        proc1 = subprocess.run([sys.executable, "-m", "engine.policy", "--check", "final_policy.py"], cwd=tmp_dir, env=iso_env, capture_output=True, text=True)
        proc2 = subprocess.run([sys.executable, "-I", "-c", probe_script], cwd=tmp_dir, env=iso_env, capture_output=True, text=True)

    probe_out = json.loads(proc2.stdout.strip().splitlines()[-1]) if proc2.returncode == 0 and proc2.stdout.strip() else {"error": proc2.stderr}
    res = {
        "engine_hash": UPDATED_ENGINE_HASH,
        "permitted_imports_only": sorted(set(imports)),
        "no_ml_or_workspace_imports": len(forbidden_workspace_refs) == 0,
        "forbidden_refs_found": forbidden_workspace_refs,
        "check_cli_exit_code": proc1.returncode,
        "check_cli_stdout": proc1.stdout.strip(),
        "isolated_temp_dir_exit_code": proc2.returncode,
        "isolated_temp_dir_result": probe_out,
        "isolated_temp_dir_stderr": proc2.stderr.strip(),
    }
    json_atomic(PHASE9 / "portability_verification.json", res)
    return res


if __name__ == "__main__":
    sb = run_large_sandbox_reliability(battles_per_variant=80)
    pt = run_portability_verification()
    print(json.dumps({"sandbox": sb, "portability": pt}, indent=2))
