"""Phase 9 accelerated runner, independent canonical & adversarial generators, and diagnostics."""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.phase7_canonical import (
    CANONICAL,
    ORDERS,
    STRONG_FAMILIES,
    _axis_rng,
    _choose_moves,
    _legal_moves,
    _order_team,
    enumerate_rosters,
)
from src.phase7_common import json_atomic
from src.phase8_canonical import P8_BEHAVIORS
from src.phase8_runner import _L6_MAP_8
from src.phase9_common import PHASE9, PHASE9_SEED_MANIFEST, ROOT, Phase9Budget, sha256_file
from src.updated_engine import (
    UPDATED_DIR,
    UPDATED_ENGINE_HASH,
    UpdatedEngineAdapter,
    digest,
    ensure_updated_imports,
    summarize_outcome,
)

# Worker singletons
_W9_ADAPTER: UpdatedEngineAdapter | None = None
_W9_DM = None
_W9_OM = None
_W9_PE = None
_W9_EXT: dict[str, Any] = {}
_W9_BOTS: dict[str, Any] = {}
_POL_HASH9: dict[str, str] = {}


def _policy_hash9(pname: str) -> str:
    if pname not in _POL_HASH9:
        if pname == "P9_frozen_champ":
            _POL_HASH9[pname] = sha256_file(PHASE9 / "frozen" / "champion_policy.py")
        elif pname in ("P2", "P3", "P6"):
            _POL_HASH9[pname] = sha256_file(ROOT / "src" / "phase7_policies.py")
        elif pname == "org_best":
            _POL_HASH9[pname] = sha256_file(UPDATED_DIR / "examples" / "best_policy.py")
        elif pname == "P0":
            _POL_HASH9[pname] = sha256_file(UPDATED_DIR / "engine" / "baseline_policy.py")
        else:
            _POL_HASH9[pname] = pname
    return _POL_HASH9[pname]


def _init_worker_9() -> None:
    global _W9_ADAPTER, _W9_DM, _W9_OM, _W9_PE, _W9_EXT, _W9_BOTS
    ensure_updated_imports()
    from src.phase7_damage_model import ExactDamageModel
    from src.phase7_opponent_model import CalibratedOpponentModel
    from src.phase7_policies import Phase7PolicyEngine

    _W9_ADAPTER = UpdatedEngineAdapter(cache_path=PHASE9 / "_worker_unused.sqlite", verify=False)
    _W9_DM = ExactDamageModel.from_updated_data(_W9_ADAPTER.data)
    _W9_OM = CalibratedOpponentModel(_W9_DM)
    _W9_PE = Phase7PolicyEngine(_W9_DM, _W9_OM)
    _W9_EXT = {
        "org_best": _W9_ADAPTER._load_policy_callable(UPDATED_DIR / "examples/best_policy.py", sandbox=False),
        "P9_frozen_champ": _W9_ADAPTER._load_policy_callable(PHASE9 / "frozen/champion_policy.py", sandbox=False),
    }
    _W9_BOTS = {}


def _get_bot_9(variant: str):
    from engine.cynthia import CynthiaBot

    if variant not in _W9_BOTS:
        _W9_BOTS[variant] = CynthiaBot(variant=variant)
    bot = _W9_BOTS[variant]
    bot.reset()
    return bot


def _resolve_policy_9(pname: str, pdict: dict[str, Any] | None):
    from src.phase7_policies import Phase7Params

    if pname == "P0":
        return _W9_ADAPTER._baseline
    if pname in _W9_EXT:
        return _W9_EXT[pname]
    p = Phase7Params(**(pdict or {}))
    if pname == "P2":
        return lambda obs: _W9_PE.choose_p2(obs, p)
    if pname == "P3":
        return lambda obs: _W9_PE.choose_p3(obs, p)
    if pname == "P6":
        return lambda obs: _W9_PE.choose_p6(obs, p)
    raise ValueError(f"Unknown policy {pname}")


def _synth_opp_9(obs: dict[str, Any], opp_config: dict[str, Any], bot) -> dict[str, Any]:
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
    data = _W9_ADAPTER.data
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


def _run_battle_metrics_9(
    team: list[dict[str, Any]],
    opp_team: list[dict[str, Any]] | None,
    opp_config: dict[str, Any] | None,
    mode: str,
    seed: int,
    pol_name: str,
    pfn,
    debug_log: bool = False,
) -> dict[str, Any]:
    data = _W9_ADAPTER.data
    Battle = _W9_ADAPTER._Battle
    baseline = _W9_ADAPTER._baseline

    if mode == "canonical":
        assert opp_config is not None
        behavior = opp_config["behavior"]
        l6_var = _L6_MAP_8.get(behavior)
        bot = _get_bot_9(l6_var) if l6_var else None
        if bot is not None:
            bot.team = [dict(p) for p in opp_config["team"]]
            b_team = bot.team_for_seed(seed) if opp_config.get("public_shuffle", True) else opp_config["team"]
        else:
            b_team = opp_config["team"]
        battle = Battle(team_a=team, team_b=b_team, seed=seed, data=data, debug=debug_log, variant="public" if l6_var else "phase9_synthetic")
        opp_fn = lambda o: _synth_opp_9(o, opp_config, bot)
        var_label = opp_config["config_id"]
    elif mode in ("fair_public", "runner_policy_redirect"):
        raw = _W9_ADAPTER.run_battle(
            team,
            int(seed),
            variant=str(opp_team),
            policy=None if pol_name == "P0" else pfn,
            policy_id=pol_name,
            redirect_policy_variant=(mode == "runner_policy_redirect"),
            use_cache=False,
        )
        # Reconstruct enemy KOs & remaining HP directly from survivors_hp
        total_b = 6
        alive_b = len((raw.get("survivors_hp") or {}).get("b") or {})
        rem_hp_a = sum((raw.get("survivors_hp") or {}).get("a", {}).values())
        summ = summarize_outcome(raw)
        summ["enemy_kos"] = total_b - alive_b
        summ["own_remaining_hp"] = rem_hp_a
        summ["own_alive_count"] = len((raw.get("survivors_hp") or {}).get("a") or {})
        return summ
    else:
        raise ValueError(f"Unknown mode {mode}")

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
            obs_a = battle.observation("a")
            act_a = _call(obs_a, forced=True)
            valid_a = [x["index"] for x in obs_a["legal_actions"] if x["action"] == "switch"]
            idx_a = act_a.get("index") if act_a.get("action") == "switch" else None
            battle.replace("a", idx_a if idx_a in valid_a else valid_a[0])
        if battle.needs_replacement("b"):
            obs_b = battle.observation("b")
            act_b = opp_fn(obs_b)
            valid_b = [x["index"] for x in obs_b["legal_actions"] if x["action"] == "switch"]
            idx_b = act_b.get("index") if act_b.get("action") == "switch" else None
            battle.replace("b", idx_b if idx_b in valid_b else valid_b[0])
        if battle.is_over:
            break
        if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
            obs_a = battle.observation("a")
            obs_b = battle.observation("b")
            battle.step(_call(obs_a, forced=False), opp_fn(obs_b))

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
    summ["opp_active_end"] = battle.active_mon("b").species
    summ["enemy_fainted"] = [p.species for p in battle.teams["b"] if p.fainted]
    summ["own_fainted"] = [p.species for p in battle.teams["a"] if p.fainted]
    if debug_log:
        summ["log"] = battle.log
    return summ


def _worker_batch_9(items: list[tuple]) -> list[dict[str, Any]]:
    out = []
    for item in items:
        mode, team, opp_or_var, seed, pol_name, pdict, dbg = item
        pfn = _resolve_policy_9(pol_name, pdict)
        if mode == "canonical":
            out.append(_run_battle_metrics_9(team, None, opp_or_var, "canonical", int(seed), pol_name, pfn, debug_log=dbg))
        else:
            out.append(_run_battle_metrics_9(team, opp_or_var, None, mode, int(seed), pol_name, pfn, debug_log=dbg))
    return out


class Phase9Evaluator:
    def __init__(self, workers: int = 10, cache_path: Path | None = None):
        self.workers = int(workers)
        self.cache_path = cache_path or (PHASE9 / "phase9_eval_cache.sqlite")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS evals (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.db.commit()
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker_9,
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
        dbg: bool = False,
    ) -> str:
        return digest({
            "phase": 9,
            "engine_hash": UPDATED_ENGINE_HASH,
            "mode": mode,
            "team_ordered": team,
            "opponent": opp_or_var,
            "seed": int(seed),
            "policy_name": policy_name,
            "policy_src_hash": _policy_hash9(policy_name),
            "params": params_dict or {},
            "dbg": bool(dbg),
        })

    def evaluate_items(
        self,
        items: list[tuple[str, list[dict[str, Any]], Any, int, str, dict[str, Any] | None, bool]],
        budget: Phase9Budget,
        category: str,
    ) -> tuple[list[dict[str, Any]], float, int, int]:
        results: list[dict[str, Any] | None] = [None] * len(items)
        missing_jobs = []
        missing_keys = []
        dedup: dict[str, list[int]] = {}
        hits = 0

        for i, item in enumerate(items):
            mode, team, opp_or_var, seed, pol_name, pdict, dbg = item
            k = self.cache_key(mode, team, opp_or_var, seed, pol_name, pdict, dbg=dbg)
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
            chunk_outs = list(self.pool.map(_worker_batch_9, chunks))
            wall_s = time.perf_counter() - t0
            flat = [r for sub in chunk_outs for r in sub]
            for k, res in zip(missing_keys, flat):
                self.db.execute("INSERT OR REPLACE INTO evals VALUES (?, ?)", (k, json.dumps(res, separators=(",", ":"))))
                for idx in dedup[k]:
                    results[idx] = res
            self.db.commit()

        return [r for r in results if r is not None], wall_s, len(missing_jobs), hits


def build_independent_canonical_bank(adapter: UpdatedEngineAdapter, configs_per_roster: int = 10) -> dict[str, Any]:
    """Build Task 3 independent Phase 9 canonical bank (84 x 10 = 840 configs)."""
    path = PHASE9 / "checkpoints" / "phase9_canonical_bank.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    ensure_updated_imports()
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM

    gen_seed = PHASE9_SEED_MANIFEST["phase9_disjoint_blocks"]["canonical_eval_gen_seed"]
    intel_path = ROOT / "results" / "phase4" / "canonical_movesets.json"
    intel = json.loads(intel_path.read_text(encoding="utf-8")) if intel_path.is_file() else None

    configs = []
    for ri, roster in enumerate(enumerate_rosters()):
        picks = []
        for axis, vals in (("moveset_family", STRONG_FAMILIES), ("behavior", P8_BEHAVIORS), ("team_order", ORDERS)):
            v = list(vals)
            rng = _axis_rng(gen_seed + ri * 3001, roster, f"p9-{axis}")
            rng.shuffle(v)
            picks.append([v[i % len(v)] for i in range(configs_per_roster)])
        for ci, (fam, beh, ord_f) in enumerate(zip(*picks)):
            mr = _axis_rng(gen_seed + ri * 3001 + ci * 29, roster, "p9-moves")
            tm = [{"species": s, "moves": _choose_moves(adapter.data, s, fam, mr, intel)} for s in roster]
            orr = _axis_rng(gen_seed + ri * 3001 + ci * 29, roster, "p9-order")
            tm = _order_team(adapter.data, CYNTHIA_PUBLIC_TEAM, tm, ord_f, orr)
            pr = _axis_rng(gen_seed + ri * 3001 + ci * 29, roster, "p9-params")
            configs.append({
                "config_id": f"p9-r{ri:02d}-c{ci:02d}-{digest({'p':9,'ri':ri,'ci':ci})[:8]}",
                "roster_index": ri,
                "config_index": ci,
                "roster": list(roster),
                "team": tm,
                "moveset_family": fam,
                "behavior": beh,
                "behavior_params": {
                    "accuracy_weight": round(pr.uniform(0.75, 1.45), 4),
                    "ko_bonus": round(pr.uniform(50, 115), 3),
                    "mixed_accuracy_weight": round(pr.uniform(0.65, 1.15), 4),
                },
                "order_family": ord_f,
                "public_shuffle": beh.endswith("_l6"),
            })

    doc = {
        "generator_seed": gen_seed,
        "roster_count": 84,
        "configurations_per_roster": configs_per_roster,
        "configuration_count": len(configs),
        "configurations": configs,
    }
    json_atomic(path, doc)
    return doc


def build_adversarial_stress_suite(adapter: UpdatedEngineAdapter, champ_team: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Task 4: Construct 8 independent adversarial stress suites (300 configs each) from public data only."""
    path = PHASE9 / "checkpoints" / "adversarial_stress_suite.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    ensure_updated_imports()
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM
    from src.phase7_damage_model import ExactDamageModel

    data = adapter.data
    dm = ExactDamageModel.from_updated_data(data)
    all_84 = enumerate_rosters()
    champ_sps = [m["species"] for m in champ_team]

    # Precompute legal Gen 4 moves per canonical species ranked specifically against our champion team
    counter_moves_by_sp: dict[str, list[str]] = {}
    high_acc_moves_by_sp: dict[str, list[str]] = {}
    prio_moves_by_sp: dict[str, list[str]] = {}
    for sp in CANONICAL:
        legal = _legal_moves(data, sp)
        scored_vs_champ = []
        scored_acc = []
        scored_prio = []
        for mid in legal:
            mv = dm.moves[mid]
            if mv.category == "status" or mv.power <= 0:
                continue
            avg_dmg = sum(
                dm.move_metrics(sp, mid, tsp, dm.pokemon[tsp].stats["hp"], dm.pokemon[sp].stats["hp"])["expected_damage"]
                / dm.pokemon[tsp].stats["hp"]
                for tsp in champ_sps
            ) / len(champ_sps)
            acc_w = 1.35 if (mv.accuracy is None or mv.accuracy >= 95) else 0.55
            prio_w = 2.0 if mv.priority > 0 else 1.0
            scored_vs_champ.append((avg_dmg, mid))
            scored_acc.append((avg_dmg * acc_w, mid))
            scored_prio.append((avg_dmg * prio_w, mid))
        scored_vs_champ.sort(reverse=True)
        scored_acc.sort(reverse=True)
        scored_prio.sort(reverse=True)

        # Diversified type coverage picking top moves against champ team
        def _diverse_top4(lst):
            out = []
            used_t = set()
            rem = [m for _, m in lst]
            while rem and len(out) < 4:
                pick = max(rem, key=lambda m: (1 if dm.moves[m].move_type not in used_t else 0, next(s for s, x in lst if x == m)))
                rem.remove(pick)
                out.append(pick)
                used_t.add(dm.moves[pick].move_type)
            return out

        counter_moves_by_sp[sp] = _diverse_top4(scored_vs_champ)
        high_acc_moves_by_sp[sp] = _diverse_top4(scored_acc)
        prio_moves_by_sp[sp] = _diverse_top4(scored_prio)

    gsl_rosters = [r for r in all_84 if {"garchomp", "spiritomb", "lucario"}.issubset(set(r))]
    bulky_water_rosters = [r for r in all_84 if {"milotic", "gastrodon"}.issubset(set(r))]
    rng = random.Random(4350009)

    def _make_cfg(tag: str, idx: int, roster: tuple[str, ...], moves_fn, behavior: str, ko_bonus: float = 85.0, acc_w: float = 1.0) -> dict[str, Any]:
        tm = [{"species": s, "moves": list(moves_fn(s, idx))} for s in roster]
        if behavior in ("public_l6", "defensive_l6"):
            # Order lead toward bulky/GSL opener
            tm = _order_team(data, CYNTHIA_PUBLIC_TEAM, tm, "bulky_lead" if idx % 2 else "public", rng)
        else:
            rng.shuffle(tm)
        return {
            "config_id": f"{tag}-{idx:03d}",
            "roster": list(roster),
            "team": tm,
            "moveset_family": tag,
            "behavior": behavior,
            "behavior_params": {"accuracy_weight": acc_w, "ko_bonus": ko_bonus, "mixed_accuracy_weight": 0.9},
            "public_shuffle": behavior.endswith("_l6"),
        }

    suites: dict[str, list[dict[str, Any]]] = {
        "adv_garchomp_spiritomb_lucario_core": [
            _make_cfg("adv_gsl", i, gsl_rosters[i % len(gsl_rosters)], lambda s, k: counter_moves_by_sp[s], ("public_l6", "defensive_l6", "mixed")[i % 3])
            for i in range(300)
        ],
        "adv_bulky_water_wall": [
            _make_cfg("adv_bw", i, bulky_water_rosters[i % len(bulky_water_rosters)], lambda s, k: counter_moves_by_sp[s], ("defensive_l6", "status_l6", "mixed")[i % 3])
            for i in range(300)
        ],
        "adv_high_acc_mixed_coverage": [
            _make_cfg("adv_acc", i, all_84[i % 84], lambda s, k: high_acc_moves_by_sp[s], "accuracy", acc_w=1.4)
            for i in range(300)
        ],
        "adv_priority_speed_rush": [
            _make_cfg("adv_prio", i, all_84[(i * 7) % 84], lambda s, k: prio_moves_by_sp[s], ("speed_l6", "ko")[i % 2])
            for i in range(300)
        ],
        "adv_aggressive_ko_hunter": [
            _make_cfg("adv_agg", i, all_84[(i * 11) % 84], lambda s, k: counter_moves_by_sp[s], ("ko", "offensive_l6")[i % 2], ko_bonus=120.0)
            for i in range(300)
        ],
        "adv_defensive_l6_switcher": [
            _make_cfg("adv_def", i, all_84[(i * 13) % 84], lambda s, k: counter_moves_by_sp[s], "defensive_l6")
            for i in range(300)
        ],
        "adv_status_l6_attrition": [
            _make_cfg("adv_stat", i, all_84[(i * 17) % 84], lambda s, k: counter_moves_by_sp[s], "status_l6")
            for i in range(300)
        ],
        "adv_counter_pick_movesets": [
            _make_cfg("adv_cnt", i, all_84[(i * 5) % 84], lambda s, k: counter_moves_by_sp[s], ("mixed", "public_l6")[i % 2])
            for i in range(300)
        ],
    }
    json_atomic(path, suites)
    return suites
