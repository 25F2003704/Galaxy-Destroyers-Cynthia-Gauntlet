"""Accelerated persistent-worker evaluator and versioned SQLite cache for Phase 7.

Precomputes static damage/opponent models once per spawned worker, caches
results in results/phase7/phase7_eval_cache.sqlite with full key isolation,
and tracks invocations/wall-clock in Phase7Budget.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.phase7_common import PHASE7, Phase7Budget
from src.updated_engine import (
    UPDATED_DIR,
    UPDATED_ENGINE_HASH,
    UpdatedEngineAdapter,
    digest,
    ensure_updated_imports,
    summarize_outcome,
)

# Worker-local singletons (initialized once per spawned process)
_W_ADAPTER: UpdatedEngineAdapter | None = None
_W_DM = None
_W_OM = None
_W_POL_ENG = None
_W_EXT_POLICIES: dict[str, Any] = {}
_W_CYNTHIA_BOTS: dict[str, Any] = {}

_L6_MAP = {
    "public_l6": "public",
    "offensive_l6": "offensive",
    "defensive_l6": "defensive",
    "speed_l6": "speed",
}


def _init_worker() -> None:
    global _W_ADAPTER, _W_DM, _W_OM, _W_POL_ENG, _W_EXT_POLICIES, _W_CYNTHIA_BOTS
    ensure_updated_imports()
    from src.phase7_damage_model import ExactDamageModel
    from src.phase7_opponent_model import CalibratedOpponentModel
    from src.phase7_policies import Phase7PolicyEngine

    _W_ADAPTER = UpdatedEngineAdapter(cache_path=PHASE7 / "_worker_unused.sqlite", verify=False)
    _W_DM = ExactDamageModel.from_updated_data(_W_ADAPTER.data)
    _W_OM = CalibratedOpponentModel(_W_DM)
    _W_POL_ENG = Phase7PolicyEngine(_W_DM, _W_OM)
    _W_EXT_POLICIES = {
        "P1": _W_ADAPTER._load_policy_callable(PHASE7.parent / "phase6" / "v2_sandbox_policy.py", sandbox=False),
        "org_best": _W_ADAPTER._load_policy_callable(UPDATED_DIR / "examples" / "best_policy.py", sandbox=False),
        "org_example": _W_ADAPTER._load_policy_callable(UPDATED_DIR / "examples" / "example_policy.py", sandbox=False),
    }
    _W_CYNTHIA_BOTS = {}


def _get_bot(variant: str):
    from engine.cynthia import CynthiaBot

    if variant not in _W_CYNTHIA_BOTS:
        _W_CYNTHIA_BOTS[variant] = CynthiaBot(variant=variant)
    bot = _W_CYNTHIA_BOTS[variant]
    bot.reset()
    return bot


def _resolve_policy_fn(policy_name: str, params_dict: dict[str, Any] | None):
    from src.phase7_policies import Phase7Params

    if policy_name == "P0":
        return _W_ADAPTER._baseline
    if policy_name in _W_EXT_POLICIES:
        return _W_EXT_POLICIES[policy_name]
    p = Phase7Params(**(params_dict or {}))
    if policy_name == "P2":
        return lambda obs: _W_POL_ENG.choose_p2(obs, p)
    if policy_name == "P3":
        return lambda obs: _W_POL_ENG.choose_p3(obs, p)
    if policy_name == "P4":
        return lambda obs: _W_POL_ENG.choose_p4(obs, p)
    if policy_name == "P5":
        return lambda obs: _W_POL_ENG.choose_p5(obs, p)
    if policy_name == "P6":
        return lambda obs: _W_POL_ENG.choose_p6(obs, p)
    raise ValueError(f"Unknown Phase 7 policy: {policy_name}")


def _synth_opp_action(obs: dict[str, Any], opp_config: dict[str, Any], bot):
    from engine.damage import calculate_damage
    from engine.stats import calc_stats

    behavior = opp_config["behavior"]
    if behavior in _L6_MAP:
        return bot.choose_move(obs)
    params = opp_config.get("behavior_params", {})
    actions = obs.get("legal_actions", [])
    ms = [a for a in actions if a.get("action") == "move"]
    ss = [a for a in actions if a.get("action") == "switch"]
    if not ms:
        return max(ss, key=lambda a: -a.get("index", 0)) if ss else {"action": "struggle"}
    own = obs["active_pokemon"]
    opp = obs["opponent_active"]
    data = _W_ADAPTER.data
    scores = []
    for act in ms:
        mv = own["moves"][act["index"]]
        m = data.moves[mv["identifier"]]
        d = data.pokemon[own["species"]]
        t = data.pokemon[opp["species"]]
        damage = sum(calculate_damage(d, t, m, data.type_chart, roll=x) for x in range(85, 101)) / 16.0
        acc = (m.accuracy or 100) / 100.0
        score = damage * (acc ** params.get("accuracy_weight", 1.0) if behavior == "accuracy" else (acc ** params.get("mixed_accuracy_weight", 0.75) if behavior == "mixed" else 1.0))
        hp = calc_stats(t)["hp"] * opp.get("hp_percent", 100.0) / 100.0
        if behavior in ("ko", "mixed"):
            score += params.get("ko_bonus", 70.0) if damage >= hp else 0.0
        scores.append((score, -act["index"], act))
    return max(scores)[2]


def _run_canonical_in_worker(
    team: list[dict[str, Any]],
    opp_config: dict[str, Any],
    seed: int,
    policy_fn,
) -> dict[str, Any]:
    data = _W_ADAPTER.data
    Battle = _W_ADAPTER._Battle
    baseline = _W_ADAPTER._baseline
    behavior = opp_config["behavior"]
    l6_var = _L6_MAP.get(behavior)
    bot = _get_bot(l6_var) if l6_var else None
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
        variant="public" if l6_var else "phase7_synthetic",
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
            act_b = _synth_opp_action(obs_b, opp_config, bot)
            valid_b = [x["index"] for x in obs_b["legal_actions"] if x["action"] == "switch"]
            idx_b = act_b.get("index") if act_b.get("action") == "switch" else None
            battle.replace("b", idx_b if idx_b in valid_b else valid_b[0])
        if battle.is_over:
            break
        if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
            obs_a = battle.observation("a")
            obs_b = battle.observation("b")
            battle.step(_call(obs_a, forced=False), _synth_opp_action(obs_b, opp_config, bot))

    return summarize_outcome({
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
        "log": battle.log,
    })


def _worker_batch(jobs: list[tuple[str, list[dict[str, Any]], Any, int, str, dict[str, Any] | None]]) -> list[dict[str, Any]]:
    """Run a batch of uncached jobs inside an initialized worker."""
    out = []
    for mode, team, opp_or_var, seed, policy_name, params_dict in jobs:
        pfn = _resolve_policy_fn(policy_name, params_dict)
        if mode == "canonical":
            res = _run_canonical_in_worker(team, opp_or_var, seed, pfn)
        elif mode == "fair_public":
            res = _W_ADAPTER.run_battle(
                team,
                seed,
                variant=opp_or_var,
                policy=None if policy_name == "P0" else pfn,
                policy_id=policy_name,
                redirect_policy_variant=False,
                use_cache=False,
            )
        elif mode == "runner_policy_redirect":
            res = _W_ADAPTER.run_battle(
                team,
                seed,
                variant=opp_or_var,
                policy=None if policy_name == "P0" else pfn,
                policy_id=policy_name,
                redirect_policy_variant=True,
                use_cache=False,
            )
        else:
            raise ValueError(f"Unknown mode {mode}")
        out.append(res)
    return out


class Phase7Evaluator:
    """Parent-owned SQLite cache + budget + persistent Windows spawn pool."""

    def __init__(self, workers: int = 10, cache_path: Path | None = None):
        self.workers = int(workers)
        self.cache_path = cache_path or (PHASE7 / "phase7_eval_cache.sqlite")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS evals (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.db.commit()
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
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
            "params": params_dict or {},
        })

    def evaluate_items(
        self,
        items: list[tuple[str, list[dict[str, Any]], Any, int, str, dict[str, Any] | None]],
        budget: Phase7Budget,
        category: str,
    ) -> tuple[list[dict[str, Any]], float, int]:
        """Evaluate (mode, team, opp_or_var, seed, policy_name, params_dict) using cache first."""
        results: list[dict[str, Any] | None] = [None] * len(items)
        missing_jobs = []
        missing_indices = []
        missing_keys = []
        dedup: dict[str, list[int]] = {}

        for i, item in enumerate(items):
            mode, team, opp_or_var, seed, pol_name, pdict = item
            k = self.cache_key(mode, team, opp_or_var, seed, pol_name, pdict)
            row = self.db.execute("SELECT result FROM evals WHERE key=?", (k,)).fetchone()
            if row:
                results[i] = json.loads(row[0])
                continue
            if k in dedup:
                dedup[k].append(i)
                continue
            dedup[k] = [i]
            missing_jobs.append(item)
            missing_indices.append(i)
            missing_keys.append(k)

        wall_s = 0.0
        if missing_jobs:
            budget.reserve(len(missing_jobs), category=category)
            n_chunks = max(1, min(self.workers * 2, len(missing_jobs)))
            width = (len(missing_jobs) + n_chunks - 1) // n_chunks
            chunks = [missing_jobs[j : j + width] for j in range(0, len(missing_jobs), width)]
            t0 = time.perf_counter()
            chunk_outs = list(self.pool.map(_worker_batch, chunks))
            wall_s = time.perf_counter() - t0
            flat = [r for sub in chunk_outs for r in sub]
            for k, res in zip(missing_keys, flat):
                self.db.execute("INSERT OR REPLACE INTO evals VALUES (?, ?)", (k, json.dumps(res, separators=(",", ":"))))
                for idx in dedup[k]:
                    results[idx] = res
            self.db.commit()

        return [r for r in results if r is not None], wall_s, len(missing_jobs)
