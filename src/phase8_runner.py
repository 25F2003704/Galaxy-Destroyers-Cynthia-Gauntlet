"""Task 11: Persistent Windows-safe Phase 8 evaluator, versioned SQLite cache, and benchmark."""
from __future__ import annotations

import json
import multiprocessing as mp
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.phase7_common import PHASE7
from src.phase7_runner import _resolve_policy_fn, _run_canonical_in_worker, _synth_opp_action
from src.phase8_common import PHASE8, PHASE8_SEED_MANIFEST, ROOT, Phase8Budget, sha256_file
from src.updated_engine import (
    UPDATED_DIR,
    UPDATED_ENGINE_HASH,
    UpdatedEngineAdapter,
    digest,
    ensure_updated_imports,
    summarize_outcome,
)

# Worker singletons
_W8_ADAPTER: UpdatedEngineAdapter | None = None
_W8_DM = None
_W8_OM = None
_W8_POL_ENG = None
_W8_EXT: dict[str, Any] = {}
_W8_BOTS: dict[str, Any] = {}

_L6_MAP_8 = {
    "public_l6": "public",
    "offensive_l6": "offensive",
    "defensive_l6": "defensive",
    "speed_l6": "speed",
    "status_l6": "status",
}

_POLICY_FILE_HASHES: dict[str, str] = {}


def _get_policy_src_hash(policy_name: str) -> str:
    if policy_name not in _POLICY_FILE_HASHES:
        if policy_name == "P2_frozen_p7":
            _POLICY_FILE_HASHES[policy_name] = sha256_file(PHASE7 / "best_policy.py")
        elif policy_name in ("P2", "P3", "P4", "P5", "P6"):
            _POLICY_FILE_HASHES[policy_name] = sha256_file(ROOT / "src" / "phase7_policies.py")
        elif policy_name == "org_best":
            _POLICY_FILE_HASHES[policy_name] = sha256_file(UPDATED_DIR / "examples" / "best_policy.py")
        elif policy_name == "org_example":
            _POLICY_FILE_HASHES[policy_name] = sha256_file(UPDATED_DIR / "examples" / "example_policy.py")
        elif policy_name == "P1":
            _POLICY_FILE_HASHES[policy_name] = sha256_file(ROOT / "results/phase6/v2_sandbox_policy.py")
        elif policy_name == "P0":
            _POLICY_FILE_HASHES[policy_name] = sha256_file(UPDATED_DIR / "engine" / "baseline_policy.py")
        else:
            _POLICY_FILE_HASHES[policy_name] = policy_name
    return _POLICY_FILE_HASHES[policy_name]


def _init_worker_8() -> None:
    global _W8_ADAPTER, _W8_DM, _W8_OM, _W8_POL_ENG, _W8_EXT, _W8_BOTS
    ensure_updated_imports()
    from src.phase7_damage_model import ExactDamageModel
    from src.phase7_opponent_model import CalibratedOpponentModel
    from src.phase7_policies import Phase7PolicyEngine

    _W8_ADAPTER = UpdatedEngineAdapter(cache_path=PHASE8 / "_worker_unused.sqlite", verify=False)
    _W8_DM = ExactDamageModel.from_updated_data(_W8_ADAPTER.data)
    _W8_OM = CalibratedOpponentModel(_W8_DM)
    _W8_POL_ENG = Phase7PolicyEngine(_W8_DM, _W8_OM)
    _W8_EXT = {
        "P1": _W8_ADAPTER._load_policy_callable(ROOT / "results/phase6/v2_sandbox_policy.py", sandbox=False),
        "org_best": _W8_ADAPTER._load_policy_callable(UPDATED_DIR / "examples/best_policy.py", sandbox=False),
        "org_example": _W8_ADAPTER._load_policy_callable(UPDATED_DIR / "examples/example_policy.py", sandbox=False),
        "P2_frozen_p7": _W8_ADAPTER._load_policy_callable(PHASE7 / "best_policy.py", sandbox=False),
    }
    _W8_BOTS = {}


def _get_bot_8(variant: str):
    from engine.cynthia import CynthiaBot

    if variant not in _W8_BOTS:
        _W8_BOTS[variant] = CynthiaBot(variant=variant)
    bot = _W8_BOTS[variant]
    bot.reset()
    return bot


def _resolve_policy_8(policy_name: str, params_dict: dict[str, Any] | None):
    from src.phase7_policies import Phase7Params

    if policy_name == "P0":
        return _W8_ADAPTER._baseline
    if policy_name in _W8_EXT:
        return _W8_EXT[policy_name]
    p = Phase7Params(**(params_dict or {}))
    if policy_name == "P2":
        return lambda obs: _W8_POL_ENG.choose_p2(obs, p)
    if policy_name == "P3":
        return lambda obs: _W8_POL_ENG.choose_p3(obs, p)
    if policy_name == "P4":
        return lambda obs: _W8_POL_ENG.choose_p4(obs, p)
    if policy_name == "P5":
        return lambda obs: _W8_POL_ENG.choose_p5(obs, p)
    if policy_name == "P6":
        return lambda obs: _W8_POL_ENG.choose_p6(obs, p)
    raise ValueError(f"Unknown Phase 8 policy_name={policy_name}")


def _synth_opp_8(obs: dict[str, Any], opp_config: dict[str, Any], bot) -> dict[str, Any]:
    behavior = opp_config["behavior"]
    if behavior in _L6_MAP_8:
        return bot.choose_move(obs)
    params = opp_config.get("behavior_params", {})
    actions = obs.get("legal_actions", [])
    ms = [a for a in actions if a.get("action") == "move"]
    ss = [a for a in actions if a.get("action") == "switch"]
    if not ms:
        return max(ss, key=lambda a: -a.get("index", 0)) if ss else {"action": "struggle"}
    own = obs["active_pokemon"]
    opp = obs["opponent_active"]
    data = _W8_ADAPTER.data
    from engine.damage import calculate_damage
    from engine.stats import calc_stats

    scores = []
    for act in ms:
        mv = own["moves"][act["index"]]
        m = data.moves[mv["identifier"]]
        d = data.pokemon[own["species"]]
        t = data.pokemon[opp["species"]]
        damage = sum(calculate_damage(d, t, m, data.type_chart, roll=x) for x in range(85, 101)) / 16.0
        acc = (m.accuracy or 100) / 100.0
        w_acc = params.get("accuracy_weight", 1.0) if behavior == "accuracy" else (params.get("mixed_accuracy_weight", 0.75) if behavior == "mixed" else 1.0)
        score = damage * (acc ** w_acc)
        hp = calc_stats(t)["hp"] * opp.get("hp_percent", 100.0) / 100.0
        if behavior in ("ko", "mixed") and damage >= hp:
            score += params.get("ko_bonus", 70.0)
        scores.append((score, -act["index"], act))
    return max(scores)[2]


def _run_canonical_8(team: list[dict[str, Any]], opp_config: dict[str, Any], seed: int, policy_fn) -> dict[str, Any]:
    data = _W8_ADAPTER.data
    Battle = _W8_ADAPTER._Battle
    baseline = _W8_ADAPTER._baseline
    behavior = opp_config["behavior"]
    l6_var = _L6_MAP_8.get(behavior)
    bot = _get_bot_8(l6_var) if l6_var else None
    if bot is not None:
        bot.team = [dict(p) for p in opp_config["team"]]
        opp_team = bot.team_for_seed(seed) if opp_config.get("public_shuffle", True) else opp_config["team"]
    else:
        opp_team = opp_config["team"]

    battle = Battle(
        team_a=team,
        team_b=opp_team,
        seed=seed,
        data=data,
        debug=False,
        variant="public" if l6_var else "phase8_synthetic",
    )
    policy_fallbacks: list[dict[str, Any]] = []

    def _call(obs: dict[str, Any], forced: bool = False) -> dict[str, Any]:
        if hasattr(policy_fn, "last_fallback_reason"):
            policy_fn.last_fallback_reason = None
        try:
            act = policy_fn(obs)
        except Exception as exc:
            if len(policy_fallbacks) < 50:
                policy_fallbacks.append({"turn": battle.turn, "reason": f"exception: {exc}"})
            return baseline(obs)
        reason = getattr(policy_fn, "last_fallback_reason", None)
        if reason:
            if len(policy_fallbacks) < 50:
                policy_fallbacks.append({"turn": battle.turn, "reason": reason})
            return act
        if forced:
            legal_sw = [a["index"] for a in obs.get("legal_actions", []) if a.get("action") == "switch"]
            if not isinstance(act, dict) or act.get("action") != "switch" or act.get("index") not in legal_sw:
                if len(policy_fallbacks) < 50:
                    policy_fallbacks.append({"turn": battle.turn, "reason": f"illegal_switch: {act}"})
                return baseline(obs)
        elif not battle._is_legal("a", act):
            if len(policy_fallbacks) < 50:
                policy_fallbacks.append({"turn": battle.turn, "reason": f"illegal_action: {act}"})
            return baseline(obs)
        return act

    while not battle.is_over:
        if battle.needs_replacement("a"):
            obs_a = battle.observation("a")
            act_a = _call(obs_a, forced=True)
            valid_a = [x["index"] for x in obs_a["legal_actions"] if x["action"] == "switch"]
            idx_a = act_a.get("index") if act_a.get("action") == "switch" else None
            battle.replace("a", idx_a if idx_a in valid_a else valid_a[0])
        if battle.needs_replacement("b"):
            obs_b = battle.observation("b")
            act_b = _synth_opp_8(obs_b, opp_config, bot)
            valid_b = [x["index"] for x in obs_b["legal_actions"] if x["action"] == "switch"]
            idx_b = act_b.get("index") if act_b.get("action") == "switch" else None
            battle.replace("b", idx_b if idx_b in valid_b else valid_b[0])
        if battle.is_over:
            break
        if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
            obs_a = battle.observation("a")
            obs_b = battle.observation("b")
            battle.step(_call(obs_a, forced=False), _synth_opp_8(obs_b, opp_config, bot))

    summary = summarize_outcome({
        "result": "win" if battle.winner == "a" else "loss",
        "winner": battle.winner,
        "turns": battle.turn,
        "end_reason": battle.end_reason,
        "variant": opp_config["config_id"],
        "policy_fallbacks": policy_fallbacks,
        "first_faint_a": battle.first_faint.get("a"),
        "first_faint_b": battle.first_faint.get("b"),
        "survivors_hp": {
            "a": {p.species: p.current_hp for p in battle.teams["a"] if not p.fainted},
            "b": {p.species: p.current_hp for p in battle.teams["b"] if not p.fainted},
        },
        "log": [],
    })
    summary["opp_active_end"] = battle.active_mon("b").species if battle.teams["b"] else None
    summary["enemy_fainted"] = [p.species for p in battle.teams["b"] if p.fainted]
    summary["own_fainted"] = [p.species for p in battle.teams["a"] if p.fainted]
    return summary


def _worker_batch_8(items: list[tuple]) -> list[dict[str, Any]]:
    out = []
    for mode, team, opp_or_var, seed, pol_name, pdict in items:
        pfn = _resolve_policy_8(pol_name, pdict)
        if mode == "canonical":
            out.append(_run_canonical_8(team, opp_or_var, int(seed), pfn))
        elif mode == "fair_public":
            out.append(_W8_ADAPTER.run_battle(
                team,
                int(seed),
                variant=str(opp_or_var),
                policy=None if pol_name == "P0" else pfn,
                policy_id=pol_name,
                redirect_policy_variant=False,
                use_cache=False,
            ))
        elif mode == "runner_policy_redirect":
            out.append(_W8_ADAPTER.run_battle(
                team,
                int(seed),
                variant=str(opp_or_var),
                policy=None if pol_name == "P0" else pfn,
                policy_id=pol_name,
                redirect_policy_variant=True,
                use_cache=False,
            ))
        else:
            raise ValueError(f"Unknown mode={mode}")
    return out


class Phase8Evaluator:
    """Parent-owned versioned SQLite cache + strict ledger + persistent spawn worker pool."""

    def __init__(self, workers: int = 10, cache_path: Path | None = None):
        self.workers = int(workers)
        self.cache_path = cache_path or (PHASE8 / "phase8_eval_cache.sqlite")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS evals (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.db.commit()
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker_8,
        )

    def close(self) -> None:
        self.db.commit()
        self.db.close()
        self.pool.shutdown(wait=True)

    @staticmethod
    def cache_key(
        mode: str,
        team: list[dict[str, Any]],
        opp_or_var: Any,
        seed: int,
        policy_name: str,
        params_dict: dict[str, Any] | None,
    ) -> str:
        return digest({
            "engine_hash": UPDATED_ENGINE_HASH,
            "mode": mode,
            "team_ordered": team,
            "opponent": opp_or_var,
            "seed": int(seed),
            "policy_name": policy_name,
            "policy_src_hash": _get_policy_src_hash(policy_name),
            "params": params_dict or {},
        })

    def evaluate_items(
        self,
        items: list[tuple[str, list[dict[str, Any]], Any, int, str, dict[str, Any] | None]],
        budget: Phase8Budget,
        category: str,
    ) -> tuple[list[dict[str, Any]], float, int, int]:
        """Evaluate items using cache first. Returns (results, wall_s, uncached_count, cache_hits)."""
        results: list[dict[str, Any] | None] = [None] * len(items)
        missing_jobs = []
        missing_keys = []
        dedup: dict[str, list[int]] = {}
        hits = 0

        for i, item in enumerate(items):
            mode, team, opp_or_var, seed, pol_name, pdict = item
            k = self.cache_key(mode, team, opp_or_var, seed, pol_name, pdict)
            row = self.db.execute("SELECT result FROM evals WHERE key=?", (k,)).fetchone()
            if row:
                results[i] = json.loads(row[0])
                hits += 1
                continue
            if k in dedup:
                dedup[k].append(i)
                hits += 1
                continue
            dedup[k] = [i]
            missing_jobs.append(item)
            missing_keys.append(k)

        if hits:
            budget.record_cache_hits(hits)

        wall_s = 0.0
        if missing_jobs:
            budget.reserve(len(missing_jobs), category=category)
            n_chunks = max(1, min(self.workers * 2, len(missing_jobs)))
            width = (len(missing_jobs) + n_chunks - 1) // n_chunks
            chunks = [missing_jobs[j : j + width] for j in range(0, len(missing_jobs), width)]
            t0 = time.perf_counter()
            chunk_outs = list(self.pool.map(_worker_batch_8, chunks))
            wall_s = time.perf_counter() - t0
            flat = [r for sub in chunk_outs for r in sub]
            for k, res in zip(missing_keys, flat):
                self.db.execute("INSERT OR REPLACE INTO evals VALUES (?, ?)", (k, json.dumps(res, separators=(",", ":"))))
                for idx in dedup[k]:
                    results[idx] = res
            self.db.commit()

        return [r for r in results if r is not None], wall_s, len(missing_jobs), hits


def benchmark_workers(worker_counts: tuple[int, ...] = (4, 8, 10), battles_each: int = 120) -> dict[str, Any]:
    """Benchmark sustained throughput across worker counts using disjoint uncached smoke seeds."""
    from src.phase7_common import load_player_archive
    from src.phase7_policies import Phase7Params

    adapter = UpdatedEngineAdapter(cache_path=PHASE8 / "_bench_unused.sqlite", verify=False)
    teams = load_player_archive(adapter)
    team = teams[0]["team"]
    adapter.close()

    budget = Phase8Budget()
    pdict = Phase7Params(threat_mode="mean", ko_opp_reward=1.55, risk_aversion=0.15).to_dict()
    base_seed = PHASE8_SEED_MANIFEST["phase8_disjoint_blocks"]["diagnostic_smoke"]["start"]
    rows = []

    for wi, w in enumerate(worker_counts):
        ev = Phase8Evaluator(workers=w)
        try:
            # Warm worker pools with 1 cached/tiny call? No, measure sustained 120 uncached battles cleanly
            items = [
                ("fair_public", team, "public", base_seed + wi * 500 + bi, "P2", pdict)
                for bi in range(battles_each)
            ]
            t0 = time.perf_counter()
            res, eval_wall, uncached, _ = ev.evaluate_items(items, budget, "worker_benchmark")
            total_wall = time.perf_counter() - t0
            wins = sum(1 for r in res if r["result"] == "win")
            rows.append({
                "workers": w,
                "battles": uncached,
                "wins": wins,
                "eval_wall_s": round(eval_wall, 3),
                "total_wall_s": round(total_wall, 3),
                "sustained_bps": round(uncached / max(1e-6, total_wall), 2),
                "pool_bps": round(uncached / max(1e-6, eval_wall), 2),
            })
        finally:
            ev.close()

    best = max(rows, key=lambda r: r["sustained_bps"])
    out = {"rows": rows, "recommended_workers": best["workers"], "budget_used": budget.used}
    from src.phase7_common import json_atomic

    json_atomic(PHASE8 / "checkpoints" / "worker_benchmark.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(benchmark_workers(), indent=2))
