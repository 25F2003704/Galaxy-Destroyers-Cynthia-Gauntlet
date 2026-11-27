"""Phase 9.5 parallel evaluator, strict cache isolation, crit diagnostics, and team validation."""
from __future__ import annotations

import json
import multiprocessing as mp
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.phase7_common import json_atomic
from src.phase7_damage_model import ExactDamageModel
from src.phase7_opponent_model import CalibratedOpponentModel
from src.phase8_common import compute_canonical_metrics, compute_public_metrics, sha256_file
from src.phase8_runner import _L6_MAP_8
from src.phase9_5_common import PHASE9_5, ROOT, Phase9_5Budget
from src.phase9_5_crit_engine import CRIT_SCENARIOS, make_mechanics_config
from src.phase9_5_opponents import B_BEHAVIORS, ensure_p95_banks, synth_opp_b_action
from src.phase9_5_policies import Phase9_5Params, Phase9_5PolicyEngine, build_policy_candidates
from src.updated_engine import (
    UPDATED_DIR,
    UPDATED_ENGINE_HASH,
    UpdatedEngineAdapter,
    digest,
    ensure_updated_imports,
    summarize_outcome,
)

# Worker singletons
_W_ADAPTER: UpdatedEngineAdapter | None = None
_W_DM: ExactDamageModel | None = None
_W_OM: CalibratedOpponentModel | None = None
_W_PE: Phase9_5PolicyEngine | None = None
_W_EXT: dict[str, Any] = {}
_W_BOTS: dict[str, Any] = {}
_W_CFGS: dict[str, Any] = {}
_POL_HASH_CACHE: dict[str, str] = {}


def _policy_hash(pname: str) -> str:
    if pname not in _POL_HASH_CACHE:
        p9_file = PHASE9_5 / "frozen" / "final_policy.py"
        map_files = {
            "P_A_frozen_p9": p9_file,
            "P9_frozen_champ": p9_file,
            "P2_frozen_p7": ROOT / "results" / "phase7" / "best_policy.py",
            "P1_adapted_v2": ROOT / "results" / "phase6" / "v2_sandbox_policy.py",
            "org_best": UPDATED_DIR / "examples" / "best_policy.py",
            "org_example": UPDATED_DIR / "examples" / "example_policy.py",
            "P0": UPDATED_DIR / "engine" / "baseline_policy.py",
        }
        if pname in map_files and map_files[pname].is_file():
            _POL_HASH_CACHE[pname] = sha256_file(map_files[pname])
        else:
            _POL_HASH_CACHE[pname] = sha256_file(ROOT / "src" / "phase9_5_policies.py")
    return _POL_HASH_CACHE[pname]


def _init_worker() -> None:
    global _W_ADAPTER, _W_DM, _W_OM, _W_PE, _W_EXT, _W_BOTS, _W_CFGS
    ensure_updated_imports()
    _W_ADAPTER = UpdatedEngineAdapter(cache_path=PHASE9_5 / "_worker_unused.sqlite", verify=False)
    _W_DM = ExactDamageModel.from_updated_data(_W_ADAPTER.data)
    _W_OM = CalibratedOpponentModel(_W_DM)
    _W_PE = Phase9_5PolicyEngine(_W_DM, _W_OM)
    _W_EXT = {}
    cand_files = {
        "P9_frozen_champ": PHASE9_5 / "frozen" / "final_policy.py",
        "P2_frozen_p7": ROOT / "results" / "phase7" / "best_policy.py",
        "P1_adapted_v2": ROOT / "results" / "phase6" / "v2_sandbox_policy.py",
        "org_best": UPDATED_DIR / "examples" / "best_policy.py",
        "org_example": UPDATED_DIR / "examples" / "example_policy.py",
    }
    for k, path in cand_files.items():
        if path.is_file():
            _W_EXT[k] = _W_ADAPTER._load_policy_callable(path, sandbox=False)
    _W_BOTS = {}
    _W_CFGS = {k: make_mechanics_config(k) for k in CRIT_SCENARIOS}


def _get_bot(variant: str):
    from engine.cynthia import CynthiaBot

    if variant not in _W_BOTS:
        _W_BOTS[variant] = CynthiaBot(variant=variant)
    bot = _W_BOTS[variant]
    bot.reset()
    return bot


def _resolve_policy_fn(pol_name: str, p95_dict: dict[str, Any] | None):
    if pol_name == "P0":
        return _W_ADAPTER._baseline
    if pol_name in _W_EXT:
        return _W_EXT[pol_name]
    cands = build_policy_candidates()
    if pol_name in cands and p95_dict is None:
        par = cands[pol_name]
        return lambda obs: _W_PE.choose(obs, par)
    from src.phase7_policies import Phase7Params

    d = p95_dict or {}
    base = Phase7Params(**(d.get("base") or {})) if "base" in d else Phase7Params(**{k: v for k, v in d.items() if k in Phase7Params.__dataclass_fields__})
    par = Phase9_5Params(
        base=base,
        own_crit_probs=tuple(d.get("own_crit_probs", (0.0625, 0.125, 0.25, 1.0 / 3.0, 0.5))),
        opp_crit_probs=tuple(d.get("opp_crit_probs", (0.0625, 0.125, 0.25, 1.0 / 3.0, 0.5))),
        crit_damage_mult=float(d.get("crit_damage_mult", 2.0)),
        allow_tactical_switch=bool(d.get("allow_tactical_switch", False)),
        crit_ohko_aversion=float(d.get("crit_ohko_aversion", 0.0)),
        use_bayes_crit_history=bool(d.get("use_bayes_crit_history", False)),
        bayes_prior_boost=float(d.get("bayes_prior_boost", 0.14)),
        bayes_prior_n=float(d.get("bayes_prior_n", 14.0)),
        safe_lead_accuracy_bias=float(d.get("safe_lead_accuracy_bias", 0.0)),
    )
    return lambda obs: _W_PE.choose(obs, par)


def _extract_crit_trace(battle) -> dict[str, Any]:
    log = battle.log
    a_hits = a_crits = b_hits = b_crits = 0
    ko_by_a_crit = ko_by_b_crit = 0
    mon_stats: dict[str, dict[str, int]] = {}
    last_att_side = None
    last_att_sp = None
    last_move = None
    last_dmg_crit = False

    def _ms(sp: str) -> dict[str, int]:
        if sp not in mon_stats:
            mon_stats[sp] = {"hits": 0, "crits": 0, "kos": 0, "fainted_to_crit": 0}
        return mon_stats[sp]

    for ev in log:
        et = ev.get("type")
        if et == "move_used":
            last_att_side = ev.get("side")
            last_att_sp = ev.get("pokemon")
            last_move = ev.get("move")
            last_dmg_crit = False
        elif et in ("switch", "miss", "battle_end"):
            last_att_side = None
        elif et == "damage" and last_att_side is not None and ev.get("note") != "Struggle recoil" and ev.get("effectiveness", 1.0) > 0:
            is_c = bool(ev.get("crit"))
            last_dmg_crit = is_c
            if last_att_side == "a":
                a_hits += 1
                if is_c:
                    a_crits += 1
                if last_att_sp:
                    d = _ms(last_att_sp)
                    d["hits"] += 1
                    if is_c:
                        d["crits"] += 1
            else:
                b_hits += 1
                if is_c:
                    b_crits += 1
        elif et == "faint":
            f_side = ev.get("side")
            f_sp = ev.get("pokemon")
            if f_side == "b" and last_att_side == "a":
                if last_dmg_crit:
                    ko_by_a_crit += 1
                if last_att_sp:
                    _ms(last_att_sp)["kos"] += 1
            elif f_side == "a" and last_att_side == "b" and last_dmg_crit:
                ko_by_b_crit += 1
                if f_sp:
                    _ms(f_sp)["fainted_to_crit"] += 1
    return {
        "a_hits": a_hits,
        "a_crits": a_crits,
        "b_hits": b_hits,
        "b_crits": b_crits,
        "ko_by_a_crit": ko_by_a_crit,
        "ko_by_b_crit": ko_by_b_crit,
        "mon_stats": mon_stats,
    }


def _synth_opp_legacy(obs: dict[str, Any], opp_config: dict[str, Any], data) -> dict[str, Any]:
    """Replicate Phase 8/9 synthetic accuracy / ko / mixed opponent behaviors cleanly."""
    from engine.damage import calculate_damage
    from engine.stats import calc_stats

    behavior = opp_config["behavior"]
    params = opp_config.get("behavior_params", {})
    actions = obs.get("legal_actions", [])
    ms = [a for a in actions if a.get("action") == "move"]
    ss = [a for a in actions if a.get("action") == "switch"]
    if not ms:
        return max(ss, key=lambda a: -a.get("index", 0)) if ss else {"action": "struggle"}
    own = obs["active_pokemon"]
    opp = obs["opponent_active"]
    d = data.pokemon[own["species"]]
    t = data.pokemon[opp["species"]]
    hp = calc_stats(t)["hp"] * opp.get("hp_percent", 100.0) / 100.0
    w_acc = (
        params.get("accuracy_weight", 1.0)
        if behavior == "accuracy"
        else (params.get("mixed_accuracy_weight", 0.75) if behavior == "mixed" else 1.0)
    )
    scores = []
    for act in ms:
        mv = own["moves"][act["index"]]
        m = data.moves[mv["identifier"]]
        dmg = sum(calculate_damage(d, t, m, data.type_chart, roll=x) for x in range(85, 101)) / 16.0
        acc = (m.accuracy or 100) / 100.0
        sc = dmg * (acc ** w_acc)
        if behavior in ("ko", "mixed") and dmg >= hp:
            sc += params.get("ko_bonus", 70.0)
        scores.append((sc, -act["index"], act))
    return max(scores)[2]


def _run_one_task(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    mode = task["mode"]
    seed = int(task["seed"])
    team = task["team"]
    crit_scenario = task["crit_scenario"]
    pol_name = task["policy_name"]
    pol_params = task.get("policy_params")
    opp_config = task.get("opp_config")
    public_variant = task.get("public_variant", "public")
    pfn = _resolve_policy_fn(pol_name, pol_params)

    # Untouched official runner path for fair public baselines / reproduction / official holdouts
    if mode in ("official_public", "official_redirect"):
        assert crit_scenario == "C0"
        raw = _W_ADAPTER.run_battle(
            team,
            seed,
            variant=str(public_variant),
            policy=None if pol_name == "P0" else pfn,
            policy_id=pol_name,
            redirect_policy_variant=(mode == "official_redirect"),
            use_cache=False,
        )
        alive_b = len((raw.get("survivors_hp") or {}).get("b") or {})
        rem_hp_a = sum((raw.get("survivors_hp") or {}).get("a", {}).values())
        summ = summarize_outcome(raw)
        summ["enemy_kos"] = 6 - alive_b
        summ["own_remaining_hp"] = rem_hp_a
        summ["own_alive_count"] = len((raw.get("survivors_hp") or {}).get("a") or {})
        return task["cache_key"], summ

    data = _W_ADAPTER.data
    Battle = _W_ADAPTER._Battle
    baseline = _W_ADAPTER._baseline
    cfg = _W_CFGS[crit_scenario]

    if mode == "exp_public":
        # Experimental crit mechanics applied symmetrically against fair CynthiaBot (never Giratina policy boss)
        v_eff = str(public_variant)
        bot = _get_bot(v_eff)
        battle = Battle(team_a=team, team_b=bot.team_for_seed(seed), seed=seed, data=data, config=cfg, debug=False, variant=v_eff)
        opp_fn = lambda o: bot.choose_move(o)
        var_label = f"{v_eff}:{crit_scenario}"
    elif mode in ("canonical", "exp_behavior"):
        assert opp_config is not None
        behavior = opp_config["behavior"]
        if behavior in _L6_MAP_8:
            bot = _get_bot(_L6_MAP_8[behavior])
            bot.team = [dict(p) for p in opp_config["team"]]
            b_team = bot.team_for_seed(seed) if opp_config.get("public_shuffle", True) else opp_config["team"]
            opp_fn = lambda o: bot.choose_move(o)
            var_label = _L6_MAP_8[behavior]
        elif behavior in B_BEHAVIORS:
            b_team = opp_config["team"]
            opp_fn = lambda o: synth_opp_b_action(o, behavior, _W_DM, _W_OM, battle_seed=seed)
            var_label = f"{crit_scenario}:{behavior}"
        else:
            b_team = opp_config["team"]
            opp_fn = lambda o: _synth_opp_legacy(o, opp_config, data)
            var_label = opp_config["config_id"]
        battle = Battle(team_a=team, team_b=b_team, seed=seed, data=data, config=cfg, debug=False, variant=var_label if behavior in _L6_MAP_8 else "phase9_5_exp")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    policy_fallbacks: list[dict[str, Any]] = []

    def _call(obs: dict[str, Any], forced: bool = False) -> dict[str, Any]:
        if hasattr(pfn, "last_fallback_reason"):
            pfn.last_fallback_reason = None
        try:
            act = pfn(obs)
        except Exception as exc:
            if len(policy_fallbacks) < 50:
                policy_fallbacks.append({"turn": battle.turn, "reason": f"exception: {exc}"})
            return baseline(obs)
        reason = getattr(pfn, "last_fallback_reason", None)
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
            oa = battle.observation("a")
            aa = _call(oa, forced=True)
            va = [x["index"] for x in oa["legal_actions"] if x["action"] == "switch"]
            ia = aa.get("index") if aa.get("action") == "switch" else None
            battle.replace("a", ia if ia in va else va[0])
        if battle.needs_replacement("b"):
            ob = battle.observation("b")
            ab = opp_fn(ob)
            vb = [x["index"] for x in ob["legal_actions"] if x["action"] == "switch"]
            ib = ab.get("index") if ab.get("action") == "switch" else None
            battle.replace("b", ib if ib in vb else vb[0])
        if battle.is_over:
            break
        if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
            oa = battle.observation("a")
            ob = battle.observation("b")
            battle.step(_call(oa, forced=False), opp_fn(ob))

    summ = summarize_outcome({
        "result": "win" if battle.winner == "a" else "loss",
        "winner": battle.winner,
        "turns": battle.turn,
        "end_reason": battle.end_reason,
        "variant": var_label,
        "policy_fallbacks": policy_fallbacks,
        "first_faint_a": battle.first_faint.get("a"),
        "first_faint_b": battle.first_faint.get("b"),
        "survivors_hp": {
            "a": {p.species: p.current_hp for p in battle.teams["a"] if not p.fainted},
            "b": {p.species: p.current_hp for p in battle.teams["b"] if not p.fainted},
        },
        "log": [],
    })
    summ["enemy_kos"] = sum(1 for p in battle.teams["b"] if p.fainted)
    summ["own_remaining_hp"] = sum(p.current_hp for p in battle.teams["a"] if not p.fainted)
    summ["own_alive_count"] = sum(1 for p in battle.teams["a"] if not p.fainted)
    summ.update(_extract_crit_trace(battle))
    return task["cache_key"], summ


def make_cache_key(
    team: list[dict[str, Any]],
    mode: str,
    crit_scenario: str,
    policy_name: str,
    policy_params: dict[str, Any] | None,
    opp_config: dict[str, Any] | None,
    public_variant: str,
    seed: int,
) -> str:
    return digest({
        "engine_hash": UPDATED_ENGINE_HASH,
        "exp_ver": "phase9_5-v1",
        "mode": mode,
        "crit_scenario": crit_scenario,
        "team": team,
        "policy_name": policy_name,
        "policy_src_hash": _policy_hash(policy_name),
        "policy_params": policy_params or {},
        "opp_config_id": opp_config["config_id"] if opp_config else public_variant,
        "opp_behavior": opp_config["behavior"] if opp_config else public_variant,
        "seed": int(seed),
    })


class Phase9_5Evaluator:
    """Thread/Process-safe cached evaluator wired directly to Phase9_5Budget."""

    def __init__(self, budget: Phase9_5Budget, max_workers: int = 12):
        self.budget = budget
        self.max_workers = max_workers
        self.db_path = PHASE9_5 / "phase9_5_cache.sqlite"
        self.db = sqlite3.connect(self.db_path, timeout=30.0)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS evals ("
            "cache_key TEXT PRIMARY KEY, "
            "crit_scenario TEXT, "
            "mode TEXT, "
            "payload TEXT NOT NULL, "
            "created REAL NOT NULL)"
        )
        self.db.commit()
        self.adapter = UpdatedEngineAdapter(cache_path=PHASE9_5 / "_eval_unused.sqlite", verify=False)
        self._pool: ProcessPoolExecutor | None = None

    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            ctx = mp.get_context("spawn")
            self._pool = ProcessPoolExecutor(max_workers=self.max_workers, mp_context=ctx, initializer=_init_worker)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.db.close()
        self.adapter.close()

    def run_batch(
        self,
        team: list[dict[str, Any]],
        policy_name: str,
        policy_params: dict[str, Any] | None,
        mode: str,
        crit_scenario: str,
        seeds: list[int],
        opp_configs: list[dict[str, Any] | None] | None = None,
        public_variant: str = "public",
        category: str = "eval",
    ) -> list[dict[str, Any]]:
        if opp_configs is None:
            opp_configs = [None] * len(seeds)
        assert len(opp_configs) == len(seeds)

        tasks: list[dict[str, Any]] = []
        keys: list[str] = []
        for s, cfg in zip(seeds, opp_configs):
            k = make_cache_key(team, mode, crit_scenario, policy_name, policy_params, cfg, public_variant, s)
            keys.append(k)
            tasks.append({
                "cache_key": k,
                "team": team,
                "mode": mode,
                "crit_scenario": crit_scenario,
                "policy_name": policy_name,
                "policy_params": policy_params,
                "opp_config": cfg,
                "public_variant": public_variant,
                "seed": int(s),
            })

        # Deduplicate lookups cleanly while keeping order
        cached: dict[str, dict[str, Any]] = {}
        uniq_keys = list(dict.fromkeys(keys))
        for i in range(0, len(uniq_keys), 500):
            chunk = uniq_keys[i : i + 500]
            ph = ",".join("?" * len(chunk))
            for k, pl in self.db.execute(f"SELECT cache_key, payload FROM evals WHERE cache_key IN ({ph})", chunk):
                cached[k] = json.loads(pl)

        cache_hits = sum(1 for k in keys if k in cached)
        if cache_hits > 0:
            self.budget.record_cache_hits(cache_hits)

        missing_tasks = []
        seen_miss: set[str] = set()
        for t in tasks:
            k = t["cache_key"]
            if k not in cached and k not in seen_miss:
                seen_miss.add(k)
                missing_tasks.append(t)

        if missing_tasks:
            self.budget.reserve(len(missing_tasks), category=category)
            now = time.time()
            try:
                pool = self._get_pool()
                res_list = list(pool.map(_run_one_task, missing_tasks, chunksize=max(1, min(16, len(missing_tasks) // (self.max_workers * 2) + 1))))
            except Exception:
                # Reset pool once on transient spawn failure
                if self._pool is not None:
                    self._pool.shutdown(wait=False)
                    self._pool = None
                pool = self._get_pool()
                res_list = list(pool.map(_run_one_task, missing_tasks, chunksize=8))

            rows_ins = []
            for k, out in res_list:
                cached[k] = out
                rows_ins.append((k, crit_scenario, mode, json.dumps(out), now))
            self.db.executemany("INSERT OR REPLACE INTO evals(cache_key, crit_scenario, mode, payload, created) VALUES(?,?,?,?,?)", rows_ins)
            self.db.commit()

        return [cached[k] for k in keys]
