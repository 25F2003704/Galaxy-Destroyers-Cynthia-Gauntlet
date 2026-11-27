"""Task 6: Disjoint Phase 9.5 canonical 84-roster banks and B1..B10 adversarial synthetic behaviors.

All opponent behaviors strictly obey spec observation visibility (no peeking at player unrevealed moves
or hidden RNG seeds). Public behaviors L6 are mapped cleanly via CynthiaBot variants; B1..B10 implement
explicit diverse strategies covering accuracy caution, crit awareness, KO aggression, priority ambush,
defensive/counter switching, bounded 2-ply lookahead, variance seeking, and per-battle mixed behavior.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from src.phase7_canonical import (
    CANONICAL,
    ORDERS,
    STRONG_FAMILIES,
    _axis_rng,
    _choose_moves,
    _order_team,
    enumerate_rosters,
)
from src.phase7_common import json_atomic
from src.phase7_damage_model import CRIT_STAGE_PROBS, ExactDamageModel, turn_order_probs
from src.phase7_opponent_model import CalibratedOpponentModel
from src.phase8_canonical import P8_BEHAVIORS
from src.phase9_5_common import PHASE9_5, PHASE9_5_SEED_MANIFEST, ROOT
from src.updated_engine import UPDATED_ENGINE_HASH, UpdatedEngineAdapter, digest, ensure_updated_imports

B_BEHAVIORS: tuple[str, ...] = (
    "B1_max_expected_dmg",
    "B2_accuracy_penalized",
    "B3_crit_aware",
    "B4_ko_aggressive",
    "B5_priority_ambush",
    "B6_defensive_switch",
    "B7_counter_switch",
    "B8_bounded_two_ply",
    "B9_variance_seeking",
    "B10_team_randomized_mix",
)


def generate_p95_bank(
    adapter: UpdatedEngineAdapter,
    name: str,
    gen_seed: int,
    configs_per_roster: int,
    save: bool = True,
) -> dict[str, Any]:
    """Generate a disjoint 84-roster canonical opponent bank under Phase 9.5 seeds."""
    ensure_updated_imports()
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM

    intel_path = ROOT / "results" / "phase4" / "canonical_movesets.json"
    intelligence = json.loads(intel_path.read_text(encoding="utf-8")) if intel_path.is_file() else None

    configs = []
    for ri, roster in enumerate(enumerate_rosters()):
        picks = []
        for axis, values in (
            ("moveset_family", STRONG_FAMILIES),
            ("behavior", P8_BEHAVIORS),
            ("team_order", ORDERS),
        ):
            vals = list(values)
            rng = _axis_rng(gen_seed + ri * 3037, roster, f"p95-{axis}")
            rng.shuffle(vals)
            picks.append([vals[i % len(vals)] for i in range(configs_per_roster)])

        for ci, (family, behavior, order) in enumerate(zip(*picks)):
            move_rng = _axis_rng(gen_seed + ri * 3037 + ci * 29, roster, "p95-moves")
            team = [{"species": s, "moves": _choose_moves(adapter.data, s, family, move_rng, intelligence)} for s in roster]
            order_rng = _axis_rng(gen_seed + ri * 3037 + ci * 29, roster, "p95-order")
            team = _order_team(adapter.data, CYNTHIA_PUBLIC_TEAM, team, order, order_rng)
            param_rng = _axis_rng(gen_seed + ri * 3037 + ci * 29, roster, "p95-params")
            params = {
                "accuracy_weight": round(param_rng.uniform(0.80, 1.45), 4),
                "ko_bonus": round(param_rng.uniform(45.0, 110.0), 3),
                "mixed_accuracy_weight": round(param_rng.uniform(0.65, 1.15), 4),
            }
            cid = digest({"phase": "9.5", "seed": gen_seed, "roster": roster, "cell": (family, behavior, order), "index": ci})[:10]
            configs.append({
                "config_id": f"p95-{name[:1]}-r{ri:02d}-c{ci:02d}-{cid}",
                "roster_index": ri,
                "config_index": ci,
                "roster": list(roster),
                "team": team,
                "moveset_family": family,
                "behavior": behavior,
                "behavior_params": params,
                "order_family": order,
                "generator_seed": gen_seed,
                "synthetic": True,
                "public_shuffle": behavior.endswith("_l6"),
                "engine_hash": UPDATED_ENGINE_HASH,
            })

    manifest = {
        "bank": name,
        "generator_seed": gen_seed,
        "design_version": "phase9_5-independent-v1",
        "roster_count": 84,
        "configurations_per_roster": configs_per_roster,
        "configuration_count": len(configs),
        "engine_hash": UPDATED_ENGINE_HASH,
        "configurations": configs,
    }
    manifest["hash"] = digest({k: v for k, v in manifest.items() if k != "hash"})
    if save:
        json_atomic(PHASE9_5 / "canonical_banks" / f"{name}_manifest.json", manifest)
    return manifest


def ensure_p95_banks(adapter: UpdatedEngineAdapter) -> dict[str, dict[str, Any]]:
    blocks = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    specs = (
        ("training", blocks["canonical_train_bank_gen_seed"], 4),   # 336 configs
        ("validation", blocks["canonical_valid_bank_gen_seed"], 4), # 336 configs
        ("holdout", blocks["canonical_holdout_bank_gen_seed"], 6),  # 504 configs (x2=1008 or x3=1512)
    )
    out = {}
    for name, gseed, cpr in specs:
        path = PHASE9_5 / "canonical_banks" / f"{name}_manifest.json"
        if path.is_file():
            out[name] = json.loads(path.read_text(encoding="utf-8"))
        else:
            out[name] = generate_p95_bank(adapter, name, gseed, cpr, save=True)
    return out


def _opp_player_hp_est(dm: ExactDamageModel, opp_obs: dict[str, Any]) -> int:
    sp = str(opp_obs.get("species", "")).strip().lower()
    pk = dm.pokemon.get(sp)
    max_hp = pk.stats["hp"] if pk else 150
    pct = float(opp_obs.get("hp_percent", 100.0))
    return max(1, round(max_hp * pct / 100.0))


def _mon_hp(dm: ExactDamageModel, mon: dict[str, Any]) -> tuple[int, int]:
    sp = str(mon.get("species", "")).strip().lower()
    pk = dm.pokemon.get(sp)
    max_hp = int(mon.get("max_hp") or (pk.stats["hp"] if pk else 120))
    cur_hp = int(mon.get("current_hp") if mon.get("current_hp") is not None else round(max_hp * float(mon.get("hp_percent", 100.0)) / 100.0))
    return max(0, cur_hp), max(1, max_hp)


def _best_incoming_threat_on(
    dm: ExactDamageModel,
    om: CalibratedOpponentModel,
    attacker_obs: dict[str, Any],
    target_mon: dict[str, Any],
    crit_shift_p: float = 0.0,
) -> tuple[float, float]:
    """Estimate player active's best move expected HP-fraction damage & KO prob onto opp target_mon using only known_moves + public prior."""
    asp = str(attacker_obs.get("species", "")).strip().lower()
    dsp = str(target_mon.get("species", "")).strip().lower()
    dhp, dmax = _mon_hp(dm, target_mon)
    dhp = max(1, dhp)
    kn = attacker_obs.get("known_moves") or []
    ast = attacker_obs.get("stat_stages") or {}
    dst = target_mon.get("stat_stages") or {}
    brn = attacker_obs.get("status") == "burn"

    # Strict permit: use known_moves if >=2 else species public pool top-6 (no leaking player bench/unrevealed moves!)
    cand_moves = list(kn)
    if len(cand_moves) < 4:
        legal = [
            m for m in dm.learnsets.get(asp, ())
            if m in dm.moves and dm.moves[m].power > 0 and m not in cand_moves
        ]
        # Score heuristically from public base stats/STAB only
        cand_moves.extend(legal[: max(0, 6 - len(cand_moves))])
    if not cand_moves:
        return 0.25, 0.0

    best_frac = 0.0
    best_ko = 0.0
    for mid in cand_moves[:8]:
        mt = dm.move_metrics(asp, mid, dsp, dhp, 100, ast, dst, brn)
        if crit_shift_p > 0.0:
            rn = dm.exact_rolls(asp, mid, dsp, ast, dst, brn, False)
            rc = dm.exact_rolls(asp, mid, dsp, ast, dst, brn, True)
            ea = mt["eff_acc"]
            ef = min(1.0, ((1.0 - crit_shift_p) * sum(rn) / 16.0 + crit_shift_p * sum(rc) / 16.0) * ea / dhp)
            kp = ea * ((1.0 - crit_shift_p) * (sum(1 for x in rn if x >= dhp) / 16.0) + crit_shift_p * (sum(1 for x in rc if x >= dhp) / 16.0))
        else:
            ef = mt["expected_capped_damage"] / dhp
            kp = mt["ko_prob"]
        w = 1.0 if mid in kn else 0.55
        best_frac = max(best_frac, w * ef)
        best_ko = max(best_ko, w * kp)
    return best_frac, best_ko


def _pick_switch_counter(
    dm: ExactDamageModel,
    om: CalibratedOpponentModel,
    bnc: list[dict[str, Any]],
    sws: list[dict[str, Any]],
    player_obs: dict[str, Any],
    mode: str,
) -> tuple[dict[str, Any], float]:
    bi = {b.get("index"): b for b in bnc}
    php = _opp_player_hp_est(dm, player_obs)
    psp = str(player_obs.get("species", "")).strip().lower()
    pst = player_obs.get("stat_stages") or {}
    pspe = dm.effective_speed(psp, pst, player_obs.get("status"))
    best_a = sws[0]
    best_sc = -1e9
    for a in sws:
        mon = bi.get(a["index"])
        if not mon or mon.get("fainted"):
            continue
        sp = str(mon.get("species", "")).strip().lower()
        chp, mhp = _mon_hp(dm, mon)
        hf = chp / mhp
        st = mon.get("stat_stages") or {}
        ospe = dm.effective_speed(sp, st, mon.get("status"))
        best_off = 0.0
        best_ko = 0.0
        for mv in mon.get("moves") or []:
            if int(mv.get("pp", 1)) <= 0:
                continue
            mt = dm.move_metrics(sp, mv["identifier"], psp, php, chp, st, pst, mon.get("status") == "burn")
            best_off = max(best_off, mt["expected_capped_damage"] / php)
            best_ko = max(best_ko, mt["ko_prob"])
        inc_dmg, inc_ko = _best_incoming_threat_on(dm, om, player_obs, mon)
        if mode == "defensive":
            sc = 1.15 * hf - 1.40 * inc_dmg - 1.25 * inc_ko + 0.70 * best_off + 0.35 * best_ko + (0.12 if ospe > pspe else 0.0)
        else:  # counter
            sc = 1.30 * best_off + 1.10 * best_ko + 0.65 * hf - 1.05 * inc_dmg - 0.90 * inc_ko + (0.18 if ospe > pspe else 0.0)
        if sc > best_sc or (sc == best_sc and a["index"] < best_a["index"]):
            best_sc = sc
            best_a = a
    return best_a, best_sc


def synth_opp_b_action(
    obs: dict[str, Any],
    behavior: str,
    dm: ExactDamageModel,
    om: CalibratedOpponentModel,
    battle_seed: int = 0,
    sub_choice: str | None = None,
) -> dict[str, Any]:
    """Execute synthetic opponent behaviors B1..B10 strictly using public battle observations."""
    if behavior == "B10_team_randomized_mix":
        if sub_choice is None:
            pool = B_BEHAVIORS[:9]
            h = hashlib.sha256(f"{battle_seed}:{obs.get('active_pokemon', {}).get('species', '')}".encode()).digest()
            behavior = pool[int.from_bytes(h[:4], "little") % len(pool)]
        else:
            behavior = sub_choice

    lg = obs.get("legal_actions") or []
    if not lg:
        return {"action": "struggle"}
    ms = [a for a in lg if a.get("action") == "move"]
    sws = [a for a in lg if a.get("action") == "switch"]
    own = obs["active_pokemon"]
    player = obs["opponent_active"]
    bnc = obs.get("bench") or []

    # Forced switch
    if not ms:
        if not sws:
            return {"action": "struggle"}
        sw_mode = "defensive" if behavior in ("B6_defensive_switch",) else "counter"
        act, _ = _pick_switch_counter(dm, om, bnc, sws, player, sw_mode)
        return act

    sp = str(own.get("species", "")).strip().lower()
    psp = str(player.get("species", "")).strip().lower()
    chp, mhp = _mon_hp(dm, own)
    php = _opp_player_hp_est(dm, player)
    ost = own.get("stat_stages") or {}
    pst = player.get("stat_stages") or {}
    ospe = dm.effective_speed(sp, ost, own.get("status"))
    pspe = dm.effective_speed(psp, pst, player.get("status"))
    brn = own.get("status") == "burn"

    # Evaluate active moves
    mv_rows = []
    for a in ms:
        mv = own["moves"][a["index"]]
        mid = str(mv.get("identifier", "")).strip().lower()
        mt = dm.move_metrics(sp, mid, psp, php, chp, ost, pst, brn)
        rn = dm.exact_rolls(sp, mid, psp, ost, pst, brn, False)
        rc = dm.exact_rolls(sp, mid, psp, ost, pst, brn, True)
        pf, _ = turn_order_probs(ospe, int(mt["priority"]), pspe, 0)
        mv_obj = dm.moves.get(mid)
        crit_rate = mv_obj.crit_rate if mv_obj else 0

        if behavior == "B1_max_expected_dmg":
            sc = mt["expected_capped_damage"]
        elif behavior == "B2_accuracy_penalized":
            sc = (mt["expected_capped_damage"] * (mt["eff_acc"] ** 0.35)) + 0.15 * php * mt["sure_ko"]
        elif behavior == "B3_crit_aware":
            p_elev = min(1.0, CRIT_STAGE_PROBS[min(4, max(0, crit_rate))] + 0.20)
            ea = mt["eff_acc"]
            exp_c = ea * ((1.0 - p_elev) * sum(min(php, x) for x in rn) / 16.0 + p_elev * sum(min(php, x) for x in rc) / 16.0)
            ko_c = ea * ((1.0 - p_elev) * (sum(1 for x in rn if x >= php) / 16.0) + p_elev * (sum(1 for x in rc if x >= php) / 16.0))
            sc = (exp_c / php) + 1.45 * ko_c + 0.12 * crit_rate
        elif behavior == "B4_ko_aggressive":
            sc = (mt["expected_capped_damage"] / php) + 2.0 * mt["ko_prob"] * (0.65 + 0.35 * pf) + (0.6 if mt["sure_ko"] > 0.99 else 0.0)
        elif behavior == "B5_priority_ambush":
            pri = mt["priority"]
            p_pct = float(player.get("hp_percent", 100.0))
            pri_bonus = 0.0
            if pri > 0 and (p_pct <= 55.0 or ospe < pspe or mt["ko_prob"] > 0.25):
                pri_bonus = 0.75 + 0.95 * mt["ko_prob"]
            sc = (mt["expected_capped_damage"] / php) + 1.35 * mt["ko_prob"] + pri_bonus
        elif behavior == "B9_variance_seeking":
            behind = (chp / mhp) < (float(player.get("hp_percent", 100.0)) / 100.0)
            max_c = min(php, rc[-1]) / php
            ko_c = mt["eff_acc"] * (sum(1 for x in rc if x >= php) / 16.0)
            sc = (0.55 if behind else 0.80) * (mt["expected_capped_damage"] / php) + (0.75 if behind else 0.35) * max_c + 1.35 * ko_c
        else:  # B6, B7, B8 base move score
            sc = (mt["expected_capped_damage"] / php) + 1.40 * mt["ko_prob"] * (0.7 + 0.3 * pf) - 0.35 * (mt["expected_recoil"] / mhp)

        mv_rows.append((sc, -a["index"], a, mt, pf))

    mv_rows.sort(reverse=True)
    best_mv_sc, _, best_mv_act, best_mt, best_pf = mv_rows[0]

    if behavior in ("B6_defensive_switch", "B7_counter_switch") and sws:
        # Hysteresis: do not switch if opponent switched last turn
        hist = obs.get("battle_history") or []
        trn = int(obs.get("turn", 1))
        just_sw = any(e.get("type") == "switch" and e.get("side") == "b" and (trn - int(e.get("turn", 0))) <= 2 for e in hist[-12:])
        if not just_sw and (best_pf * best_mt["ko_prob"]) < 0.75:
            inc_dmg, inc_ko = _best_incoming_threat_on(dm, om, player, own)
            stay_sc = best_mv_sc + 0.65 * (chp / mhp) - (1.20 if behavior == "B6_defensive_switch" else 0.95) * inc_dmg - 1.10 * inc_ko
            sw_act, sw_sc = _pick_switch_counter(dm, om, bnc, sws, player, "defensive" if behavior == "B6_defensive_switch" else "counter")
            margin = 0.42 if behavior == "B6_defensive_switch" else 0.48
            if sw_sc > stay_sc + margin:
                return sw_act

    if behavior == "B8_bounded_two_ply":
        # Fast bounded 2-ply minimax-expectimax over top-3 moves + best switch
        inc_dmg, inc_ko = _best_incoming_threat_on(dm, om, player, own, crit_shift_p=0.125)
        best_2ply = -1e9
        chosen = best_mv_act
        for m_sc, _, a, mt, pf in mv_rows[:3]:
            ko = mt["ko_prob"]
            surv = max(0.0, 1.0 - (1.0 - pf * ko) * max(inc_ko, inc_dmg * 0.75))
            val = m_sc + 0.80 * surv * (chp / mhp) - 0.85 * (1.0 - pf * ko) * inc_ko
            if val > best_2ply:
                best_2ply = val
                chosen = a
        if sws:
            hist = obs.get("battle_history") or []
            trn = int(obs.get("turn", 1))
            just_sw = any(e.get("type") == "switch" and e.get("side") == "b" and (trn - int(e.get("turn", 0))) <= 2 for e in hist[-12:])
            if not just_sw and (best_pf * best_mt["ko_prob"]) < 0.70:
                sw_act, sw_sc = _pick_switch_counter(dm, om, bnc, sws, player, "counter")
                if sw_sc - 0.45 > best_2ply:
                    return sw_act
        return chosen

    return best_mv_act
