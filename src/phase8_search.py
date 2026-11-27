"""Phase 8 multi-fidelity surrogate-assisted evolutionary search, local polish, and co-adaptation.

Implements Tasks 4, 5, 6, 7, 8, 9, and validation selection strictly on Phase 8
training and validation banks before freezing champions for untouched holdout testing.
"""
from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.phase7_common import PHASE7, json_atomic, load_player_archive
from src.phase7_damage_model import ExactDamageModel
from src.phase7_opponent_model import CANONICAL_POOL, CalibratedOpponentModel
from src.phase7_policies import Phase7Params
from src.phase8_canonical import ensure_phase8_banks, full_84_schedule, rotating_train_panel
from src.phase8_common import (
    PHASE8,
    PHASE8_SEED_MANIFEST,
    Phase8Budget,
    compute_canonical_metrics,
    compute_fitness_F,
    compute_public_metrics,
)
from src.phase8_runner import Phase8Evaluator
from src.phase8_surrogate import Phase8Surrogate, roster_group_key
from src.updated_engine import UPDATED_ENGINE_HASH, UpdatedEngineAdapter, digest

ARCH_FAMILIES = (
    "three_carry",
    "four_combat",
    "five_combat",
    "balanced",
    "slaking",
    "no_slaking",
    "fast_offense",
    "bulky_offense",
    "mixed_offense",
    "defensive_pivot",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def team_sig(team: list[dict[str, Any]]) -> str:
    return digest([{"species": m["species"], "moves": list(m["moves"])} for m in team])


def team_cost(team: list[dict[str, Any]], rmap: dict[str, dict[str, Any]]) -> int:
    return sum(int(rmap[m["species"]]["cost"]) for m in team)


def team_valid(team: list[dict[str, Any]], rmap: dict[str, dict[str, Any]], legal_moves: dict[str, list[str]]) -> bool:
    if len(team) != 6 or len({m["species"] for m in team}) != 6:
        return False
    if any(m["species"] not in rmap for m in team):
        return False
    if team_cost(team, rmap) > 40:
        return False
    for m in team:
        mvs = m.get("moves") or []
        if len(mvs) != 4 or len(set(mvs)) != 4:
            return False
        if any(mv not in legal_moves[m["species"]] for mv in mvs):
            return False
    return True


def _load_intelligence() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[list[str]]], dict[str, list[str]], dict[str, list[str]]]:
    p8_csv = PHASE8 / "pokemon_rankings_p2.csv"
    p8_cmap = PHASE8 / "candidate_movesets_p2.json"
    if not p8_csv.is_file() or not p8_cmap.is_file():
        from src.phase8_intelligence import build_p2_intelligence
        build_p2_intelligence()

    roster = list(csv.DictReader(p8_csv.open(encoding="utf-8", newline="")))
    for r in roster:
        r["cost"] = int(r["cost"])
        r["hp"] = int(r["hp"])
        r["atk"] = int(r["atk"])
        r["def"] = int(r["def"])
        r["spa"] = int(r["spa"])
        r["spd"] = int(r["spd"])
        r["spe"] = int(r["spe"])
        r["overall_p2_strength"] = float(r["overall_p2_strength"])
        r["point_efficiency"] = float(r["point_efficiency"])
        r["survivability"] = float(r["survivability"])
        r["phys_best_move_score"] = float(r["phys_best_move_score"])
        r["spec_best_move_score"] = float(r["spec_best_move_score"])
    rmap = {r["species"]: r for r in roster}

    raw_cm = json.loads(p8_cmap.read_text(encoding="utf-8"))
    cmap = {sp: [c["moves"] for c in lst] for sp, lst in raw_cm["candidates"].items()}
    top_legal = raw_cm["top_legal_moves"]

    # Full legal moves from updated_simulator to allow arbitrary legal move mutations too
    from src.updated_engine import ensure_updated_imports
    ensure_updated_imports()
    from engine.data import is_move_supported, load_all
    data = load_all()
    all_legal = {
        sp: sorted(
            m for m in data.learnsets.get(sp, set())
            if m in data.moves and data.moves[m].learnable_in_gen4 and is_move_supported(data.moves[m])
        )
        for sp in rmap
    }
    return roster, rmap, cmap, top_legal, all_legal


def _new_mon(sp: str, cmap: dict[str, list[list[str]]], rng: random.Random) -> dict[str, Any]:
    return {"species": sp, "moves": list(rng.choice(cmap[sp]))}


def _repair_team(
    team: list[dict[str, Any]],
    roster: list[dict[str, Any]],
    rmap: dict[str, dict[str, Any]],
    cmap: dict[str, list[list[str]]],
    rng: random.Random,
) -> list[dict[str, Any]] | None:
    out = []
    seen = set()
    for m in team:
        sp = m["species"]
        if sp in seen or sp not in rmap:
            continue
        seen.add(sp)
        out.append({"species": sp, "moves": list(m["moves"])})

    pool = [r for r in roster if r["species"] not in seen]
    rng.shuffle(pool)
    while len(out) < 6:
        cur = team_cost(out, rmap)
        need_after = 6 - len(out) - 1
        # Reserve >=1 pt per remaining slot
        opts = [r for r in pool if cur + r["cost"] + need_after <= 40]
        if not opts:
            return None
        pick = rng.choices(opts[: min(25, len(opts))], weights=[max(0.05, r["overall_p2_strength"]) for r in opts[: min(25, len(opts))]])[0]
        out.append(_new_mon(pick["species"], cmap, rng))
        seen.add(pick["species"])
        pool.remove(pick)

    while team_cost(out, rmap) > 40:
        hi_idx = max(range(6), key=lambda i: rmap[out[i]["species"]]["cost"])
        old = out.pop(hi_idx)
        seen.remove(old["species"])
        cur = team_cost(out, rmap)
        opts = [r for r in pool if r["species"] not in seen and cur + r["cost"] <= 40]
        if not opts:
            return None
        pick = rng.choice(opts[: min(20, len(opts))])
        out.insert(hi_idx, _new_mon(pick["species"], cmap, rng))
        seen.add(pick["species"])
        pool.remove(pick)
    return out


def generate_architecture_team(
    family: str,
    roster: list[dict[str, Any]],
    rmap: dict[str, dict[str, Any]],
    cmap: dict[str, list[list[str]]],
    rng: random.Random,
) -> list[dict[str, Any]] | None:
    pool = list(roster)
    if family == "no_slaking":
        pool = [r for r in pool if r["species"] != "slaking"]
    rng.shuffle(pool)

    def _weight(r: dict[str, Any], chosen: list[dict[str, Any]]) -> float:
        base = max(0.05, r["overall_p2_strength"] + 0.15) ** 2
        if family == "three_carry":
            carries = sum(1 for m in chosen if rmap[m["species"]]["cost"] >= 9)
            if carries < 3 and r["cost"] < 9:
                return base * 0.08
            if carries >= 3 and r["cost"] > 5:
                return base * 0.08
        elif family == "four_combat":
            strong = sum(1 for m in chosen if rmap[m["species"]]["cost"] >= 7)
            if strong < 4 and r["cost"] < 7:
                return base * 0.10
            if strong >= 4 and r["cost"] > 5:
                return base * 0.10
        elif family == "five_combat":
            useful = sum(1 for m in chosen if rmap[m["species"]]["cost"] >= 5)
            if useful < 5 and r["cost"] < 5:
                return base * 0.10
            if useful >= 5 and r["cost"] > 4:
                return base * 0.10
        elif family == "balanced":
            return base / (1.0 + 0.45 * abs(r["cost"] - 6.6))
        elif family == "fast_offense":
            return base * (0.4 + r["spe"] / 100.0) ** 2
        elif family == "bulky_offense":
            bulk = (r["hp"] + r["def"] + r["spd"]) / 300.0
            return base * (0.5 + bulk) ** 1.8
        elif family == "mixed_offense":
            mix = 1.8 if (r["phys_best_move_score"] > 0.7 and r["spec_best_move_score"] > 0.7) else 0.7
            return base * mix
        elif family == "defensive_pivot":
            return base * (0.4 + r["survivability"] * 2.0) ** 2
        return base

    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    cost = 0
    if family == "slaking" and "slaking" in rmap:
        chosen.append(_new_mon("slaking", cmap, rng))
        used.add("slaking")
        cost += rmap["slaking"]["cost"]

    while len(chosen) < 6:
        left = 6 - len(chosen) - 1
        opts = [
            r for r in pool
            if r["species"] not in used and cost + r["cost"] + left <= 40
        ]
        if not opts:
            return None
        # Also ensure remaining slots can fit within remaining budget
        min_costs = sorted(r["cost"] for r in opts)
        feasible = [
            r for r in opts
            if cost + r["cost"] + sum(sorted(q["cost"] for q in opts if q["species"] != r["species"])[:left]) <= 40
        ]
        if not feasible:
            return None
        # Sample from weighted candidates (top noisy pool for high quality + exploration)
        wts = [_weight(r, chosen) for r in feasible]
        pick = rng.choices(feasible, weights=wts, k=1)[0]
        chosen.append(_new_mon(pick["species"], cmap, rng))
        used.add(pick["species"])
        cost += pick["cost"]

    if family in ("fast_offense", "slaking"):
        chosen.sort(key=lambda m: (rmap[m["species"]]["spe"], rmap[m["species"]]["overall_p2_strength"]), reverse=True)
    elif rng.random() < 0.7:
        rng.shuffle(chosen)
    return chosen


def classify_architecture(team: list[dict[str, Any]], rmap: dict[str, dict[str, Any]]) -> str:
    costs = sorted((rmap[m["species"]]["cost"] for m in team), reverse=True)
    sps = {m["species"] for m in team}
    if "slaking" in sps:
        return "slaking"
    if sum(1 for c in costs if c >= 9) >= 3:
        return "three_carry"
    if sum(1 for c in costs if c >= 7) >= 4:
        return "four_combat"
    if sum(1 for c in costs if c >= 5) >= 5:
        return "five_combat"
    mean_surv = sum(rmap[m["species"]]["survivability"] for m in team) / 6.0
    mean_spe = sum(rmap[m["species"]]["spe"] for m in team) / 6.0
    if mean_surv >= 0.45:
        return "defensive_pivot"
    if mean_spe >= 110:
        return "fast_offense"
    return "balanced"


def mutate_team(
    team: list[dict[str, Any]],
    roster: list[dict[str, Any]],
    rmap: dict[str, dict[str, Any]],
    cmap: dict[str, list[list[str]]],
    top_legal: dict[str, list[str]],
    all_legal: dict[str, list[str]],
    rng: random.Random,
    mut_stats: Counter,
    novel_pool: set[str],
    preferred_ops: tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    t = [{"species": m["species"], "moves": list(m["moves"])} for m in team]
    ops = preferred_ops or (
        "replace_one", "replace_two", "move", "moveset",
        "move_order", "team_order", "lead", "upgrade_downgrade", "novel_species",
    )
    wts_map = {
        "replace_one": 18,
        "replace_two": 12,
        "move": 16,
        "moveset": 14,
        "move_order": 7,
        "team_order": 10,
        "lead": 9,
        "upgrade_downgrade": 8,
        "novel_species": 6,
    }
    op = rng.choices(ops, weights=[wts_map.get(o, 10) for o in ops], k=1)[0]
    mut_stats[f"{op}_attempts"] += 1
    idx = rng.randrange(6)

    if op == "replace_one":
        cur_c = team_cost(t, rmap) - rmap[t[idx]["species"]]["cost"]
        used = {m["species"] for j, m in enumerate(t) if j != idx}
        cand = [r for r in roster if r["species"] not in used and cur_c + r["cost"] <= 40]
        if cand:
            pick = rng.choices(cand[: min(60, len(cand))], weights=[max(0.05, r["overall_p2_strength"]) for r in cand[: min(60, len(cand))]])[0]
            t[idx] = _new_mon(pick["species"], cmap, rng)
    elif op == "novel_species":
        cur_c = team_cost(t, rmap) - rmap[t[idx]["species"]]["cost"]
        used = {m["species"] for j, m in enumerate(t) if j != idx}
        cand = [r for r in roster if r["species"] not in used and r["species"] in novel_pool and cur_c + r["cost"] <= 40]
        if cand:
            pick = rng.choice(cand)
            t[idx] = _new_mon(pick["species"], cmap, rng)
    elif op == "replace_two":
        a, b = rng.sample(range(6), 2)
        others = {t[j]["species"] for j in range(6) if j not in (a, b)}
        rem_budget = 40 - sum(rmap[t[j]["species"]]["cost"] for j in range(6) if j not in (a, b))
        cand = [r for r in roster if r["species"] not in others and r["cost"] <= rem_budget]
        rng.shuffle(cand)
        for x in cand[:25]:
            y_opts = [y for y in cand if y["species"] != x["species"] and x["cost"] + y["cost"] <= rem_budget]
            if y_opts:
                y = rng.choice(y_opts[:12])
                t[a] = _new_mon(x["species"], cmap, rng)
                t[b] = _new_mon(y["species"], cmap, rng)
                break
    elif op == "upgrade_downgrade":
        a, b = rng.sample(range(6), 2)
        others = {t[j]["species"] for j in range(6) if j not in (a, b)}
        rem_budget = 40 - sum(rmap[t[j]["species"]]["cost"] for j in range(6) if j not in (a, b))
        olda, oldb = rmap[t[a]["species"]]["cost"], rmap[t[b]["species"]]["cost"]
        up = [r for r in roster if r["species"] not in others and r["cost"] >= olda and r["cost"] <= rem_budget - 1]
        if up:
            x = rng.choices(up[:25], weights=[max(0.05, r["overall_p2_strength"]) for r in up[:25]])[0]
            dn = [r for r in roster if r["species"] not in others and r["species"] != x["species"] and r["cost"] <= rem_budget - x["cost"] and r["cost"] <= oldb]
            if dn:
                y = rng.choices(dn[:25], weights=[max(0.05, r["point_efficiency"]) for r in dn[:25]])[0]
                t[a] = _new_mon(x["species"], cmap, rng)
                t[b] = _new_mon(y["species"], cmap, rng)
    elif op == "move":
        sp = t[idx]["species"]
        pool_m = top_legal[sp] if rng.random() < 0.80 else all_legal[sp]
        opts = [m for m in pool_m if m not in t[idx]["moves"]]
        if opts:
            t[idx]["moves"][rng.randrange(4)] = rng.choice(opts)
    elif op == "moveset":
        sp = t[idx]["species"]
        t[idx]["moves"] = list(rng.choice(cmap[sp]))
    elif op == "move_order":
        rng.shuffle(t[idx]["moves"])
    elif op == "team_order":
        a, b = rng.sample(range(6), 2)
        t[a], t[b] = t[b], t[a]
    elif op == "lead":
        j = rng.randrange(1, 6)
        t[0], t[j] = t[j], t[0]

    rep = _repair_team(t, roster, rmap, cmap, rng)
    if rep and team_valid(rep, rmap, all_legal):
        mut_stats[f"{op}_valid"] += 1
        return rep, op
    return [dict(species=m["species"], moves=list(m["moves"])) for m in team], op


def crossover_teams(
    pa: list[dict[str, Any]],
    pb: list[dict[str, Any]],
    roster: list[dict[str, Any]],
    rmap: dict[str, dict[str, Any]],
    cmap: dict[str, list[list[str]]],
    all_legal: dict[str, list[str]],
    rng: random.Random,
    mut_stats: Counter,
) -> list[dict[str, Any]]:
    mut_stats["crossover_attempts"] += 1
    take = rng.randint(2, 4)
    inds = set(rng.sample(range(6), take))
    child = [{"species": m["species"], "moves": list(m["moves"])} for i, m in enumerate(pa) if i in inds]
    used = {m["species"] for m in child}
    for m in pb:
        if m["species"] not in used:
            child.append({"species": m["species"], "moves": list(m["moves"])})
            used.add(m["species"])
    rep = _repair_team(child, roster, rmap, cmap, rng)
    if rep and team_valid(rep, rmap, all_legal):
        mut_stats["crossover_valid"] += 1
        return rep
    return [{"species": m["species"], "moves": list(m["moves"])} for m in pa]


def _update_pareto(archive: list[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]]:
    """Maintain non-dominated Pareto archive over (public_wr, canonical_macro, lower_tail, -win_turns)."""
    def _vec(r: dict[str, Any]) -> tuple[float, float, float, float]:
        p = float(r["public_win_rate"])
        m = float(r["canonical_macro"])
        tail = 0.67 * float(r["canonical_q10"]) + 0.33 * float(r["canonical_worst"])
        spd = -(float(r["avg_turns_in_wins"]) if r["avg_turns_in_wins"] is not None else 99.0)
        return (p, m, tail, spd)

    cand_v = _vec(record)
    sig = record["team_sig"]
    filtered = [x for x in archive if x["team_sig"] != sig]
    # Check if dominated by any existing entry
    for x in filtered:
        xv = _vec(x)
        if all(a >= b for a, b in zip(xv, cand_v)) and any(a > b for a, b in zip(xv, cand_v)):
            return archive
    # Remove any existing entries dominated by record
    out = []
    for x in filtered:
        xv = _vec(x)
        if all(a >= b for a, b in zip(cand_v, xv)) and any(a > b for a, b in zip(cand_v, xv)):
            continue
        out.append(x)
    out.append(record)
    out.sort(key=lambda x: x["fitness_F"], reverse=True)
    return out[:60]


def evaluate_team_schedule(
    ev: Phase8Evaluator,
    budget: Phase8Budget,
    teams: list[dict[str, Any]],
    canon_configs: list[dict[str, Any]],
    canon_seeds: list[int],
    pub_seeds: list[int],
    policy_name: str,
    params_dict: dict[str, Any] | None,
    category: str,
    smooth_small_panel: bool = False,
) -> list[dict[str, Any]]:
    canon_items = [
        ("canonical", t, cfg, s, policy_name, params_dict)
        for t in teams
        for cfg, s in zip(canon_configs, canon_seeds)
    ]
    pub_items = [
        ("fair_public", t, "public", s, policy_name, params_dict)
        for t in teams
        for s in pub_seeds
    ]
    c_res, _, _, _ = ev.evaluate_items(canon_items, budget, category) if canon_items else ([], 0.0, 0, 0)
    p_res, _, _, _ = ev.evaluate_items(pub_items, budget, category) if pub_items else ([], 0.0, 0, 0)

    c_stride = len(canon_configs)
    p_stride = len(pub_seeds)
    out = []
    for ti, t in enumerate(teams):
        c_rows = c_res[ti * c_stride : (ti + 1) * c_stride]
        p_rows = p_res[ti * p_stride : (ti + 1) * p_stride] if p_stride else []
        cm = compute_canonical_metrics(c_rows, canon_configs, smooth_small_panel=smooth_small_panel)
        pm = compute_public_metrics(p_rows)
        f_val = compute_fitness_F(pm, cm)
        out.append({
            "team_sig": team_sig(t),
            "team": t,
            "policy": policy_name,
            "params": params_dict or {},
            "fitness_F": f_val,
            "public_win_rate": pm["win_rate"],
            "canonical_macro": cm["macro_mean"],
            "canonical_q10": cm["q10_roster"],
            "canonical_worst": cm["worst_roster"],
            "raw_q10": cm["raw_q10_roster"],
            "raw_worst": cm["raw_worst_roster"],
            "avg_turns_in_wins": cm["avg_turns_in_wins"],
            "fallbacks": cm["fallbacks"] + pm["fallbacks"],
            "canonical_detail": cm,
            "public_detail": pm,
        })
    return out


def run_phase8_campaign(workers: int | None = None, generations: int = 20) -> dict[str, Any]:
    t_campaign_start = time.perf_counter()
    adapter = UpdatedEngineAdapter(cache_path=PHASE8 / "_search_init.sqlite", verify=False)
    try:
        banks = ensure_phase8_banks(adapter)
        archive = load_player_archive(adapter)
        if workers is None:
            wb_path = PHASE8 / "checkpoints" / "worker_benchmark.json"
            if wb_path.is_file():
                workers = int(json.loads(wb_path.read_text(encoding="utf-8"))["recommended_workers"])
            else:
                workers = 10
    finally:
        adapter.close()

    roster, rmap, cmap, top_legal, all_legal = _load_intelligence()
    # Novel species pool: species outside top 80 by naive rank to promote genuine discovery
    top80 = {r["species"] for r in roster[:80]}
    novel_pool = {r["species"] for r in roster if r["species"] not in top80}

    dm = ExactDamageModel.from_updated_data()
    om = CalibratedOpponentModel(dm)
    surrogate = Phase8Surrogate(dm, om)
    p2_params = Phase7Params(**json.loads((PHASE7 / "policy_parameters.json").read_text())["frozen_best"]["params"]).to_dict()
    p3_params = Phase7Params(threat_mode="upper_q85", ko_opp_reward=1.50, risk_aversion=0.20, switch_gain_margin=0.22).to_dict()

    blocks = PHASE8_SEED_MANIFEST["phase8_disjoint_blocks"]
    train_bank = banks["training"]
    valid_bank = banks["validation"]
    train_84_cfgs, train_84_seeds = full_84_schedule(train_bank, blocks["canonical_train_battle_seeds"]["start"], reps_per_config=1, max_configs_per_roster=1)
    valid_336_cfgs, valid_336_seeds = full_84_schedule(valid_bank, blocks["canonical_valid_battle_seeds"]["start"] + 10000, reps_per_config=1, max_configs_per_roster=4)
    pub_train_12 = [blocks["public_train_seeds"]["start"] + i for i in range(12)]
    pub_train_40 = [blocks["public_train_seeds"]["start"] + i for i in range(40)]
    pub_valid_80 = [blocks["public_valid_seeds"]["start"] + i for i in range(80)]

    budget = Phase8Budget()
    ev = Phase8Evaluator(workers=workers)
    rng = random.Random(808001)

    mut_stats: Counter = Counter()
    mut_improvements: Counter = Counter()
    origin_tags: dict[str, str] = {}
    stage_c_archive: dict[str, dict[str, Any]] = {}
    pareto_archive: list[dict[str, Any]] = []
    gen_history: list[dict[str, Any]] = []
    total_generated = 0
    stage_b_seen_sigs: set[str] = set()

    # Helper to format team cleanly into legal ordered dicts
    def _clean(raw_t):
        return [{"species": m["species"].lower(), "moves": [x.lower() for x in m["moves"]]} for m in raw_t]

    try:
        # ------------------------------------------------------------------
        # Initial Seed Archive + 10 Architecture Families -> Stage C (84+40)
        # ------------------------------------------------------------------
        init_ckpt = PHASE8 / "checkpoints" / "initial_population.json"
        if init_ckpt.is_file():
            init_doc = json.loads(init_ckpt.read_text(encoding="utf-8"))
            for r in init_doc["stage_c_records"]:
                stage_c_archive[r["team_sig"]] = r
                pareto_archive = _update_pareto(pareto_archive, r)
            total_generated = int(init_doc["total_generated"])
            population = list(init_doc["population"])
        else:
            seeds_teams: list[tuple[list[dict[str, Any]], str]] = []
            seen_s = set()
            for a in archive:
                ct = _clean(a["team"])
                if team_valid(ct, rmap, all_legal):
                    sg = team_sig(ct)
                    if sg not in seen_s:
                        seen_s.add(sg)
                        seeds_teams.append((ct, f"historical:{a['name']}"))

            # 3 initial teams per each of the 10 architecture families (30 new)
            for fam in ARCH_FAMILIES:
                cnt = 0
                tries = 0
                while cnt < 3 and tries < 200:
                    tries += 1
                    cand = generate_architecture_team(fam, roster, rmap, cmap, rng)
                    if cand and team_valid(cand, rmap, all_legal):
                        sg = team_sig(cand)
                        if sg not in seen_s:
                            seen_s.add(sg)
                            seeds_teams.append((cand, f"init_arch:{fam}"))
                            cnt += 1

            total_generated += len(seeds_teams)
            for t, tag in seeds_teams:
                origin_tags[team_sig(t)] = tag

            init_res = evaluate_team_schedule(
                ev, budget, [t for t, _ in seeds_teams],
                train_84_cfgs, train_84_seeds, pub_train_40,
                "P2", p2_params, "stageC_init", smooth_small_panel=False,
            )
            for r in init_res:
                r["architecture"] = classify_architecture(r["team"], rmap)
                r["origin"] = origin_tags.get(r["team_sig"], "init")
                r["cost"] = team_cost(r["team"], rmap)
                stage_c_archive[r["team_sig"]] = r
                pareto_archive = _update_pareto(pareto_archive, r)

            population = [r["team"] for r in sorted(init_res, key=lambda x: x["fitness_F"], reverse=True)[:48]]
            json_atomic(init_ckpt, {
                "total_generated": total_generated,
                "population": population,
                "stage_c_records": list(stage_c_archive.values()),
            })

        # Bootstrap surrogate v1 from Stage C archive
        surrogate.retrain_grouped_cv(list(stage_c_archive.values()), generation=0)

        # ------------------------------------------------------------------
        # Evolutionary Multi-Fidelity Generations (Stage A -> B -> C)
        # ------------------------------------------------------------------
        start_gen = 1
        ckpts = sorted((PHASE8 / "checkpoints").glob("gen_*.json"))
        if ckpts:
            last = json.loads(ckpts[-1].read_text(encoding="utf-8"))
            start_gen = int(last["generation"]) + 1
            population = last["population"]
            for r in last.get("new_stage_c", []):
                stage_c_archive[r["team_sig"]] = r
                pareto_archive = _update_pareto(pareto_archive, r)
            total_generated = int(last["total_generated"])
            gen_history = last.get("gen_history", [])
            for k, v in last.get("mut_stats", {}).items():
                mut_stats[k] = v
            surrogate.retrain_grouped_cv(list(stage_c_archive.values()), generation=start_gen - 1)

        seen_groups = {roster_group_key(r["team"]) for r in stage_c_archive.values()}

        for gen in range(start_gen, generations + 1):
            if budget.remaining_for_search() < 2600 or budget.time_remaining() < 1500:
                break

            # Build parent pool ordered by Stage C fitness (fallback Stage B)
            known_ranked = sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True)
            elites = [r["team"] for r in known_ranked[:10]]
            parent_pool = population if len(population) >= 12 else [r["team"] for r in known_ranked[:36]]

            # Stage A: Generate ~220 unique candidate teams via crossover, mutation, and architecture immigrants
            candidates_a: list[tuple[list[dict[str, Any]], str, str | None]] = []
            seen_a = set(stage_b_seen_sigs)

            # 1) Architecture immigrants (30) across all 10 families
            for fam in ARCH_FAMILIES:
                for _ in range(3):
                    cand = generate_architecture_team(fam, roster, rmap, cmap, rng)
                    if cand and team_valid(cand, rmap, all_legal):
                        sg = team_sig(cand)
                        if sg not in seen_a:
                            seen_a.add(sg)
                            candidates_a.append((cand, f"immigrant:{fam}", None))

            # 2) Tournament crossover + mutation (190)
            scored_parents = [(stage_c_archive.get(team_sig(t), {}).get("fitness_F", 0.5), t) for t in parent_pool]
            tries = 0
            while len(candidates_a) < 220 and tries < 800:
                tries += 1
                p1 = max(rng.sample(scored_parents, min(4, len(scored_parents))), key=lambda x: x[0])[1]
                if rng.random() < 0.38 and len(scored_parents) >= 4:
                    p2 = max(rng.sample(scored_parents, min(4, len(scored_parents))), key=lambda x: x[0])[1]
                    child = crossover_teams(p1, p2, roster, rmap, cmap, all_legal, rng, mut_stats)
                    child, op = mutate_team(child, roster, rmap, cmap, top_legal, all_legal, rng, mut_stats, novel_pool)
                    tag = f"xover+{op}"
                else:
                    child, op = mutate_team(p1, roster, rmap, cmap, top_legal, all_legal, rng, mut_stats, novel_pool)
                    tag = f"mut:{op}"
                sg = team_sig(child)
                if sg not in seen_a:
                    seen_a.add(sg)
                    candidates_a.append((child, tag, team_sig(p1)))

            total_generated += len(candidates_a)
            sur_feats_count = len(candidates_a)
            budget.record_surrogate_screens(sur_feats_count)

            # Surrogate 60/20/20 selection -> pick 38 new candidates for Stage B + 6 elites to track on current panel
            cand_only = [c[0] for c in candidates_a]
            meta_by_sig = {team_sig(c[0]): (c[1], c[2]) for c in candidates_a}
            selected_b = surrogate.select_60_20_20(cand_only, k=38, rng=rng, seen_groups=seen_groups)

            panel_cfgs, panel_seeds = rotating_train_panel(train_bank, panel_idx=gen - 1, num_panels=4, config_slot=0)
            b_teams = [t for t, _, _ in selected_b] + elites[:6]
            b_res = evaluate_team_schedule(
                ev, budget, b_teams, panel_cfgs, panel_seeds, pub_train_12,
                "P2", p2_params, f"stageB_gen{gen:02d}", smooth_small_panel=True,
            )

            # Record origin, mutation improvement tracking, and update seen signatures
            new_b_res = b_res[: len(selected_b)]
            for (t, otag, pred_s), res in zip(selected_b, new_b_res):
                sg = res["team_sig"]
                stage_b_seen_sigs.add(sg)
                seen_groups.add(roster_group_key(t))
                mtag, p_sg = meta_by_sig.get(sg, ("unknown", None))
                res["selection_tag"] = otag
                res["mut_tag"] = mtag
                res["pred_F"] = pred_s
                if p_sg and p_sg in stage_c_archive and res["fitness_F"] > stage_c_archive[p_sg]["fitness_F"] - 0.03:
                    op_name = mtag.split(":")[-1].split("+")[-1]
                    mut_improvements[f"{op_name}_promising"] += 1

            # Stage C: Promote top 6 Stage-B candidates + up to 2 architecture-diverse runners-up not yet in Stage C
            new_b_sorted = sorted(new_b_res, key=lambda r: r["fitness_F"], reverse=True)
            promo_teams: list[dict[str, Any]] = []
            promo_meta: dict[str, tuple[str, float]] = {}
            promo_arch_seen = set()
            for r in new_b_sorted:
                if r["team_sig"] in stage_c_archive:
                    continue
                if len(promo_teams) < 6:
                    promo_teams.append(r["team"])
                    promo_meta[r["team_sig"]] = (r.get("selection_tag", ""), r.get("pred_F", 0.0))
                    promo_arch_seen.add(classify_architecture(r["team"], rmap))
            for r in new_b_sorted:
                if len(promo_teams) >= 8:
                    break
                if r["team_sig"] in stage_c_archive or r["team_sig"] in promo_meta:
                    continue
                arch = classify_architecture(r["team"], rmap)
                if arch not in promo_arch_seen:
                    promo_teams.append(r["team"])
                    promo_meta[r["team_sig"]] = (r.get("selection_tag", ""), r.get("pred_F", 0.0))
                    promo_arch_seen.add(arch)

            new_c_res: list[dict[str, Any]] = []
            if promo_teams and budget.remaining_for_search() >= len(promo_teams) * 124:
                new_c_res = evaluate_team_schedule(
                    ev, budget, promo_teams, train_84_cfgs, train_84_seeds, pub_train_40,
                    "P2", p2_params, f"stageC_gen{gen:02d}", smooth_small_panel=False,
                )
                for r in new_c_res:
                    r["architecture"] = classify_architecture(r["team"], rmap)
                    r["cost"] = team_cost(r["team"], rmap)
                    stag, pscore = promo_meta.get(r["team_sig"], ("", 0.0))
                    r["origin"] = stag
                    r["surrogate_pred_F"] = pscore
                    stage_c_archive[r["team_sig"]] = r
                    pareto_archive = _update_pareto(pareto_archive, r)

            # Build next population: elites (16) + top Stage B survivors (24) + diverse architecture reps (8)
            next_pop = [r["team"] for r in sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True)[:16]]
            seen_pop = {team_sig(t) for t in next_pop}
            for r in new_b_sorted:
                if r["team_sig"] not in seen_pop:
                    next_pop.append(r["team"])
                    seen_pop.add(r["team_sig"])
                if len(next_pop) >= 40:
                    break
            # Architecture quota reps from Stage C archive
            by_arch: dict[str, dict[str, Any]] = {}
            for r in sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True):
                a = r.get("architecture") or classify_architecture(r["team"], rmap)
                if a not in by_arch:
                    by_arch[a] = r
            for r in by_arch.values():
                if r["team_sig"] not in seen_pop and len(next_pop) < 48:
                    next_pop.append(r["team"])
                    seen_pop.add(r["team_sig"])
            population = next_pop

            # Periodic surrogate retrain every 2 generations
            sur_info = None
            if gen % 2 == 0:
                sur_info = surrogate.retrain_grouped_cv(list(stage_c_archive.values()), generation=gen)

            best_c = max(stage_c_archive.values(), key=lambda x: x["fitness_F"])
            mean_top10_c = sum(r["fitness_F"] for r in sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True)[:10]) / min(10, len(stage_c_archive))
            gen_row = {
                "generation": gen,
                "generated_cumulative": total_generated,
                "distinct_stage_c": len(stage_c_archive),
                "best_stage_c_F": best_c["fitness_F"],
                "best_stage_c_macro": best_c["canonical_macro"],
                "best_stage_c_public": best_c["public_win_rate"],
                "top10_mean_F": round(mean_top10_c, 6),
                "best_arch": best_c.get("architecture", ""),
                "surrogate_model": surrogate.active_model_name,
                "budget_used": budget.used,
                "elapsed_s": round(time.perf_counter() - t_campaign_start, 1),
            }
            gen_history.append(gen_row)
            json_atomic(PHASE8 / "checkpoints" / f"gen_{gen:02d}.json", {
                "generation": gen,
                "total_generated": total_generated,
                "population": population,
                "new_stage_c": new_c_res,
                "gen_history": gen_history,
                "mut_stats": dict(mut_stats),
                "sur_info": sur_info,
            })

        # ------------------------------------------------------------------
        # Task 9: Loss Diagnosis & Targeted Local Improvement
        # ------------------------------------------------------------------
        local_ckpt = PHASE8 / "checkpoints" / "task9_local_polish.json"
        if local_ckpt.is_file():
            local_doc = json.loads(local_ckpt.read_text(encoding="utf-8"))
            for r in local_doc.get("promoted_records", []):
                stage_c_archive[r["team_sig"]] = r
                pareto_archive = _update_pareto(pareto_archive, r)
            loss_rows = local_doc["loss_rows"]
        else:
            top_elites = sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True)[:4]
            # Detailed per-battle loss inspection on the 4 top Stage-C elites
            loss_rows = []
            for rank_e, erow in enumerate(top_elites, 1):
                t = erow["team"]
                c_items = [("canonical", t, cfg, s, "P2", p2_params) for cfg, s in zip(train_84_cfgs, train_84_seeds)]
                c_res, _, _, _ = ev.evaluate_items(c_items, budget, "task9_loss_diag")
                opp_end_cnt: Counter = Counter()
                opp_loss_roster_sp: Counter = Counter()
                behavior_losses: Counter = Counter()
                own_faint_first: Counter = Counter()
                total_losses = 0
                for bres, cfg in zip(c_res, train_84_cfgs):
                    if bres["result"] != "win":
                        total_losses += 1
                        behavior_losses[cfg["behavior"]] += 1
                        if bres.get("opp_active_end"):
                            opp_end_cnt[bres["opp_active_end"]] += 1
                        fainted_b = set(bres.get("enemy_fainted") or [])
                        for sp in cfg["roster"]:
                            if sp not in fainted_b:
                                opp_loss_roster_sp[sp] += 1
                        if bres.get("first_faint_a"):
                            own_faint_first[bres["first_faint_a"]] += 1
                loss_rows.append({
                    "elite_rank": rank_e,
                    "team_sig": erow["team_sig"],
                    "team_species": "|".join(m["species"] for m in t),
                    "stage_c_F": erow["fitness_F"],
                    "losses_in_84": total_losses,
                    "top_surviving_opp_species": "; ".join(f"{k}:{v}" for k, v in opp_loss_roster_sp.most_common(5)),
                    "top_closer_opp_species": "; ".join(f"{k}:{v}" for k, v in opp_end_cnt.most_common(4)),
                    "hardest_behaviors": "; ".join(f"{k}:{v}" for k, v in behavior_losses.most_common(4)),
                    "own_first_faints_in_losses": "; ".join(f"{k}:{v}" for k, v in own_faint_first.most_common(4)),
                })

            # Generate systematic targeted local neighbors around top 3 teams (moves, lead, swaps, upgrades)
            local_cands: list[list[dict[str, Any]]] = []
            seen_loc = set(stage_c_archive.keys()) | stage_b_seen_sigs
            for base_row in top_elites[:3]:
                bt = base_row["team"]
                # All lead rotations (5)
                for j in range(1, 6):
                    nt = [dict(species=m["species"], moves=list(m["moves"])) for m in bt]
                    nt[0], nt[j] = nt[j], nt[0]
                    if team_valid(nt, rmap, all_legal) and team_sig(nt) not in seen_loc:
                        seen_loc.add(team_sig(nt))
                        local_cands.append(nt)
                # Alternative candidate movesets + top legal move swaps per slot
                for slot in range(6):
                    sp = bt[slot]["species"]
                    for alt_mvset in cmap[sp]:
                        nt = [dict(species=m["species"], moves=list(m["moves"])) for m in bt]
                        nt[slot]["moves"] = list(alt_mvset)
                        if team_valid(nt, rmap, all_legal) and team_sig(nt) not in seen_loc:
                            seen_loc.add(team_sig(nt))
                            local_cands.append(nt)
                    for mv_i in range(4):
                        for alt_m in top_legal[sp][:8]:
                            if alt_m not in bt[slot]["moves"]:
                                nt = [dict(species=m["species"], moves=list(m["moves"])) for m in bt]
                                nt[slot]["moves"][mv_i] = alt_m
                                if team_valid(nt, rmap, all_legal) and team_sig(nt) not in seen_loc:
                                    seen_loc.add(team_sig(nt))
                                    local_cands.append(nt)
                # Targeted single-species upgrades/swaps using top-45 P2 strength species
                used_b = {m["species"] for m in bt}
                for slot in range(6):
                    rem_b = 40 - (team_cost(bt, rmap) - rmap[bt[slot]["species"]]["cost"])
                    for r in roster[:45]:
                        if r["species"] not in used_b and r["cost"] <= rem_b:
                            nt = [dict(species=m["species"], moves=list(m["moves"])) for m in bt]
                            nt[slot] = {"species": r["species"], "moves": list(cmap[r["species"]][0])}
                            if team_valid(nt, rmap, all_legal) and team_sig(nt) not in seen_loc:
                                seen_loc.add(team_sig(nt))
                                local_cands.append(nt)

            total_generated += len(local_cands)
            budget.record_surrogate_screens(len(local_cands))
            # Screen top 54 local neighbors on stratified panel 0, promote top 14 to full 84+40
            sel_loc = surrogate.select_60_20_20(local_cands, k=min(54, len(local_cands)), rng=rng, seen_groups=seen_groups)
            p0_cfgs, p0_seeds = rotating_train_panel(train_bank, panel_idx=0, num_panels=4, config_slot=0)
            loc_b = evaluate_team_schedule(ev, budget, [x[0] for x in sel_loc], p0_cfgs, p0_seeds, pub_train_12, "P2", p2_params, "task9_local_screen", smooth_small_panel=True)
            loc_promo = [r["team"] for r in sorted(loc_b, key=lambda x: x["fitness_F"], reverse=True)[:14]]
            loc_c = evaluate_team_schedule(ev, budget, loc_promo, train_84_cfgs, train_84_seeds, pub_train_40, "P2", p2_params, "task9_local_full")
            for r in loc_c:
                r["architecture"] = classify_architecture(r["team"], rmap)
                r["cost"] = team_cost(r["team"], rmap)
                r["origin"] = "local_polish"
                stage_c_archive[r["team_sig"]] = r
                pareto_archive = _update_pareto(pareto_archive, r)
            local_doc = {"loss_rows": loss_rows, "local_generated": len(local_cands), "promoted_records": loc_c}
            json_atomic(local_ckpt, local_doc)

        # Final grouped-CV surrogate retrain with all Stage-C evaluated teams
        surrogate.retrain_grouped_cv(list(stage_c_archive.values()), generation=generations + 1)

        # ------------------------------------------------------------------
        # Task 8: Policy & Team Co-Adaptation (Compare P2, P3, P6, P0, org_best)
        # ------------------------------------------------------------------
        coadapt_ckpt = PHASE8 / "checkpoints" / "task8_coadapt.json"
        if coadapt_ckpt.is_file():
            coadapt_doc = json.loads(coadapt_ckpt.read_text(encoding="utf-8"))
        else:
            # Pick 8 diverse Stage-C teams across distinct architectures
            diverse_teams: list[dict[str, Any]] = []
            seen_arch = set()
            for r in sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True):
                a = r.get("architecture") or classify_architecture(r["team"], rmap)
                if a not in seen_arch:
                    seen_arch.add(a)
                    diverse_teams.append(r)
                if len(diverse_teams) >= 8:
                    break
            for r in sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True):
                if len(diverse_teams) >= 8:
                    break
                if r["team_sig"] not in {d["team_sig"] for d in diverse_teams}:
                    diverse_teams.append(r)

            pol_specs = [
                ("P2_mean_threat", "P2", p2_params),
                ("P3_tactical", "P3", p3_params),
                ("P6_adaptive", "P6", Phase7Params(threat_mode="mean", ko_opp_reward=1.50, risk_aversion=0.18).to_dict()),
                ("P0_updated_default", "P0", None),
                ("org_best_ref", "org_best", None),
            ]
            policy_comp_rows = []
            best_p0_rec = None
            for plabel, pname, pdict in pol_specs:
                res_list = evaluate_team_schedule(
                    ev, budget, [d["team"] for d in diverse_teams],
                    train_84_cfgs, train_84_seeds, pub_train_40,
                    pname, pdict, f"task8_cmp_{pname}",
                )
                for dr, pr in zip(diverse_teams, res_list):
                    row = {
                        "team_sig": dr["team_sig"],
                        "architecture": dr.get("architecture", ""),
                        "species": "|".join(m["species"] for m in dr["team"]),
                        "policy_label": plabel,
                        "policy": pname,
                        "fitness_F": pr["fitness_F"],
                        "public_win_rate": pr["public_win_rate"],
                        "canonical_macro": pr["canonical_macro"],
                        "canonical_q10": pr["canonical_q10"],
                        "canonical_worst": pr["canonical_worst"],
                        "avg_turns_in_wins": pr["avg_turns_in_wins"],
                        "fallbacks": pr["fallbacks"],
                    }
                    policy_comp_rows.append(row)
                    if pname == "P0" and (best_p0_rec is None or pr["fitness_F"] > best_p0_rec["fitness_F"]):
                        best_p0_rec = pr

            # Secondary bounded pivot-team search under P3 tactical switching (to test if co-adapted pivot overtakes P2)
            p3_seeds = [r["team"] for r in diverse_teams if r.get("architecture") in ("defensive_pivot", "bulky_offense", "balanced")][:4]
            while len(p3_seeds) < 8:
                cand = generate_architecture_team("defensive_pivot", roster, rmap, cmap, rng)
                if cand and team_valid(cand, rmap, all_legal):
                    p3_seeds.append(cand)
            p3_cands = list(p3_seeds)
            for _ in range(28):
                base_p3 = rng.choice(p3_seeds)
                ch, _ = mutate_team(base_p3, roster, rmap, cmap, top_legal, all_legal, rng, mut_stats, novel_pool, preferred_ops=("replace_one", "moveset", "team_order"))
                p3_cands.append(ch)
            p3_cfgs, p3_bseeds = rotating_train_panel(train_bank, panel_idx=1, num_panels=4, config_slot=1)
            p3_b = evaluate_team_schedule(ev, budget, p3_cands, p3_cfgs, p3_bseeds, pub_train_12, "P3", p3_params, "task8_pivot_p3_screen", smooth_small_panel=True)
            p3_top4 = [r["team"] for r in sorted(p3_b, key=lambda x: x["fitness_F"], reverse=True)[:4]]
            p3_full = evaluate_team_schedule(ev, budget, p3_top4, train_84_cfgs, train_84_seeds, pub_train_40, "P3", p3_params, "task8_pivot_p3_full")

            # Also check top Phase8 team with P2 coordinate parameter tweaks vs default P2_mean_threat on validation
            best_t = sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True)[0]["team"]
            tweak_specs = [
                ("P2_mean_threat", "P2", p2_params),
                ("P2_high_ko", "P2", Phase7Params(threat_mode="mean", ko_opp_reward=1.80, risk_aversion=0.10, agg_mix=0.70).to_dict()),
                ("P2_safe_prio", "P2", Phase7Params(threat_mode="mean", ko_opp_reward=1.45, priority_weight=0.22, own_hp_weight=0.95).to_dict()),
                ("P3_best_pivot", "P3", p3_params),
            ]
            coadapt_doc = {
                "policy_comp_rows": policy_comp_rows,
                "best_p0_record": best_p0_rec,
                "p3_pivot_full": p3_full,
                "tweak_specs": tweak_specs,
            }
            json_atomic(coadapt_ckpt, coadapt_doc)

        # ------------------------------------------------------------------
        # Stage D: Independent Validation Bank (336 canonical + 80 public)
        # ------------------------------------------------------------------
        val_ckpt = PHASE8 / "checkpoints" / "stageD_validation.json"
        if val_ckpt.is_file():
            val_doc = json.loads(val_ckpt.read_text(encoding="utf-8"))
        else:
            # Select top 10 diverse Stage-C teams + top P3 pivot team + top P0 team for validation
            val_arms: list[tuple[str, list[dict[str, Any]], str, dict[str, Any] | None]] = []
            seen_val = set()
            for r in sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True):
                if r["team_sig"] not in seen_val and len(val_arms) < 8:
                    seen_val.add(r["team_sig"])
                    val_arms.append((f"p8_c{len(val_arms)+1}_{r.get('architecture','')}", r["team"], "P2", p2_params))
            # Add architecture reps if missed
            for fam in ARCH_FAMILIES:
                cand_f = [r for r in sorted(stage_c_archive.values(), key=lambda x: x["fitness_F"], reverse=True) if r.get("architecture") == fam]
                if cand_f and cand_f[0]["team_sig"] not in seen_val and len(val_arms) < 11:
                    seen_val.add(cand_f[0]["team_sig"])
                    val_arms.append((f"p8_arch_{fam}", cand_f[0]["team"], "P2", p2_params))

            # Add team-specific P2 parameter refinements on top validation candidate
            top_t = val_arms[0][1]
            for label, pname, pdict in coadapt_doc["tweak_specs"][1:3]:
                val_arms.append((f"coadapt_{label}", top_t, pname, pdict))
            # Add P3 pivot winner
            best_p3_row = max(coadapt_doc["p3_pivot_full"], key=lambda x: x["fitness_F"])
            val_arms.append(("p3_pivot_best", best_p3_row["team"], "P3", p3_params))

            # Evaluate all arms on independent 336 canonical + 80 public validation block!
            val_rows = []
            for label, tm, pname, pdict in val_arms:
                vr = evaluate_team_schedule(
                    ev, budget, [tm], valid_336_cfgs, valid_336_seeds, pub_valid_80,
                    pname, pdict, "stageD_validation",
                )[0]
                vr["val_label"] = label
                vr["architecture"] = classify_architecture(tm, rmap)
                vr["cost"] = team_cost(tm, rmap)
                val_rows.append(vr)

            # Evaluate default-policy (P0) candidates on validation to pick champion_default_team.json cleanly
            p0_cands = [val_arms[0][1], coadapt_doc["best_p0_record"]["team"]]
            for a in archive:
                if a["name"] in ("phase3_champion", "phase2_champion"):
                    p0_cands.append(_clean(a["team"]))
            p0_val_rows = evaluate_team_schedule(
                ev, budget, p0_cands, valid_336_cfgs, valid_336_seeds, pub_valid_80,
                "P0", None, "stageD_default_val",
            )
            best_p0_val = max(p0_val_rows, key=lambda x: (x["fitness_F"], x["canonical_macro"]))

            val_rows.sort(key=lambda x: (x["fitness_F"], x["canonical_macro"]), reverse=True)
            champ = val_rows[0]
            val_doc = {
                "validation_rows": val_rows,
                "frozen_champion": {
                    "label": champ["val_label"],
                    "team": champ["team"],
                    "team_sig": champ["team_sig"],
                    "architecture": champ["architecture"],
                    "cost": champ["cost"],
                    "policy": champ["policy"],
                    "params": champ["params"],
                    "validation_F": champ["fitness_F"],
                    "validation_macro": champ["canonical_macro"],
                    "validation_public": champ["public_win_rate"],
                },
                "frozen_default_champion": {
                    "team": best_p0_val["team"],
                    "team_sig": best_p0_val["team_sig"],
                    "architecture": classify_architecture(best_p0_val["team"], rmap),
                    "cost": team_cost(best_p0_val["team"], rmap),
                    "policy": "P0",
                    "validation_F": best_p0_val["fitness_F"],
                    "validation_macro": best_p0_val["canonical_macro"],
                    "validation_public": best_p0_val["public_win_rate"],
                },
                "diverse_finalists": [
                    {
                        "label": r["val_label"],
                        "team": r["team"],
                        "team_sig": r["team_sig"],
                        "architecture": r["architecture"],
                        "policy": r["policy"],
                        "params": r["params"],
                        "validation_F": r["fitness_F"],
                    }
                    for r in val_rows[:4]
                ],
            }
            json_atomic(val_ckpt, val_doc)

        # Write search-stage CSVs & archives cleanly
        top20 = sorted(stage_c_archive.values(), key=lambda x: (x["fitness_F"], x["canonical_macro"]), reverse=True)[:20]
        json_atomic(PHASE8 / "top_20_teams.json", [
            {
                "rank": i + 1,
                "team_sig": r["team_sig"],
                "architecture": r.get("architecture"),
                "cost": r.get("cost"),
                "fitness_F": r["fitness_F"],
                "canonical_macro": r["canonical_macro"],
                "canonical_q10": r["canonical_q10"],
                "canonical_worst": r["canonical_worst"],
                "public_win_rate": r["public_win_rate"],
                "avg_turns_in_wins": r["avg_turns_in_wins"],
                "team": r["team"],
            }
            for i, r in enumerate(top20)
        ])
        json_atomic(PHASE8 / "pareto_archive.json", pareto_archive)
        _write_csv(PHASE8 / "generation_history.csv", gen_history)
        _write_csv(PHASE8 / "surrogate_training_history.csv", surrogate.training_history)
        _write_csv(PHASE8 / "surrogate_validation.csv", surrogate.validation_rows)
        _write_csv(PHASE8 / "policy_comparison.csv", coadapt_doc["policy_comp_rows"])
        _write_csv(PHASE8 / "loss_analysis.csv", loss_rows)

        # Architecture comparison summary
        by_arch_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in stage_c_archive.values():
            by_arch_rows[r.get("architecture") or classify_architecture(r["team"], rmap)].append(r)
        arch_comp = []
        for a, lst in sorted(by_arch_rows.items()):
            best_a = max(lst, key=lambda x: x["fitness_F"])
            arch_comp.append({
                "architecture": a,
                "evaluated_stage_c": len(lst),
                "best_F": best_a["fitness_F"],
                "mean_F": round(sum(x["fitness_F"] for x in lst) / len(lst), 6),
                "best_canonical_macro": best_a["canonical_macro"],
                "best_public_wr": best_a["public_win_rate"],
                "best_team_species": "|".join(m["species"] for m in best_a["team"]),
            })
        arch_comp.sort(key=lambda x: x["best_F"], reverse=True)
        _write_csv(PHASE8 / "architecture_comparison.csv", arch_comp)

        mut_rows = []
        op_names = sorted({k.rsplit("_", 1)[0] for k in mut_stats})
        for op in op_names:
            att = mut_stats.get(f"{op}_attempts", 0)
            val = mut_stats.get(f"{op}_valid", 0)
            prom = mut_improvements.get(f"{op}_promising", 0)
            mut_rows.append({
                "operator": op,
                "attempts": att,
                "valid": val,
                "valid_rate": round(val / max(1, att), 4),
                "promising_rate": round(prom / max(1, val), 4),
            })
        _write_csv(PHASE8 / "mutation_statistics.csv", mut_rows)

        json_atomic(PHASE8 / "champion_team.json", val_doc["frozen_champion"])
        json_atomic(PHASE8 / "champion_default_team.json", val_doc["frozen_default_champion"])

        return {
            "total_generated": total_generated,
            "distinct_stage_c": len(stage_c_archive),
            "budget_used": budget.used,
            "cache_hits": budget.cache_hits,
            "surrogate_screens": budget.surrogate_screens,
            "frozen_champion": val_doc["frozen_champion"],
            "frozen_default": val_doc["frozen_default_champion"],
            "top_arch": arch_comp[0] if arch_comp else None,
        }
    finally:
        ev.close()


if __name__ == "__main__":
    print(json.dumps(run_phase8_campaign(), indent=2))
