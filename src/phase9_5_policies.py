"""Task 7: Candidate crit-robust battle policies P_A..P_H.

Strictly uses permitted Battle.observation("a") inputs and public Gen 4 static data.
Never peeks at RNG seeds, hidden crit modifiers, or unrevealed opponent bench/moves.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from src.phase7_damage_model import CRIT_STAGE_PROBS, FIXED_DAMAGE_MOVES, MULTI_HIT_DIST, OHKO_MOVES, ExactDamageModel, turn_order_probs
from src.phase7_opponent_model import CalibratedOpponentModel
from src.phase7_policies import Phase7Params, Phase7PolicyEngine, _opp_hp_estimate, _own_hp, _recent_switch_cycle_penalty, _species_value, _threat_value
from src.phase9_5_common import CRIT_WEIGHTS_PRIMARY
from src.phase9_5_crit_engine import BASE_CRIT_PROBS, CRIT_SCENARIOS

# Precomputed mixture stage probabilities over {C0, C1, C2, C3, C4} with CRIT_WEIGHTS_PRIMARY
MIXTURE_CRIT_PROBS: tuple[float, ...] = tuple(
    round(
        sum(CRIT_WEIGHTS_PRIMARY[s] * CRIT_SCENARIOS[s]["probs"][idx] for s in CRIT_WEIGHTS_PRIMARY),
        6,
    )
    for idx in range(5)
)


@dataclass(frozen=True)
class Phase9_5Params:
    base: Phase7Params = field(default_factory=Phase7Params)
    own_crit_probs: tuple[float, ...] = BASE_CRIT_PROBS
    opp_crit_probs: tuple[float, ...] = BASE_CRIT_PROBS
    crit_damage_mult: float = 2.0
    allow_tactical_switch: bool = False
    crit_ohko_aversion: float = 0.0
    use_bayes_crit_history: bool = False
    bayes_prior_boost: float = 0.14
    bayes_prior_n: float = 14.0
    safe_lead_accuracy_bias: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": self.base.to_dict(),
            "own_crit_probs": list(self.own_crit_probs),
            "opp_crit_probs": list(self.opp_crit_probs),
            "crit_damage_mult": self.crit_damage_mult,
            "allow_tactical_switch": self.allow_tactical_switch,
            "crit_ohko_aversion": self.crit_ohko_aversion,
            "use_bayes_crit_history": self.use_bayes_crit_history,
            "bayes_prior_boost": self.bayes_prior_boost,
            "bayes_prior_n": self.bayes_prior_n,
            "safe_lead_accuracy_bias": self.safe_lead_accuracy_bias,
        }


def move_metrics_with_crit(
    dm: ExactDamageModel,
    atk_species: str,
    move_id: str,
    def_species: str,
    def_cur_hp: int,
    own_cur_hp: int,
    crit_probs: tuple[float, ...],
    atk_stages: dict[str, int] | None = None,
    def_stages: dict[str, int] | None = None,
    attacker_burned: bool = False,
) -> dict[str, float]:
    """Compute move metrics parameterized cleanly by any hypothetical crit_probs tuple (no mutating shared dm cache)."""
    if crit_probs == CRIT_STAGE_PROBS:
        return dm.move_metrics(atk_species, move_id, def_species, def_cur_hp, own_cur_hp, atk_stages, def_stages, attacker_burned)

    m = dm.moves.get(move_id)
    if not m or m.category == "status":
        return dm.move_metrics(atk_species, move_id, def_species, def_cur_hp, own_cur_hp, atk_stages, def_stages, attacker_burned)

    eff_acc = dm.effective_accuracy(move_id, atk_stages, def_stages)
    if move_id in FIXED_DAMAGE_MOVES or move_id in OHKO_MOVES:
        return dm.move_metrics(atk_species, move_id, def_species, def_cur_hp, own_cur_hp, atk_stages, def_stages, attacker_burned)

    def_p = dm.pokemon.get(def_species)
    eff = dm.type_effectiveness(m.move_type, def_p.types) if def_p else 0.0
    if eff <= 0.0 or m.power <= 0:
        return dm.move_metrics(atk_species, move_id, def_species, def_cur_hp, own_cur_hp, atk_stages, def_stages, attacker_burned)

    rolls_norm = dm.exact_rolls(atk_species, move_id, def_species, atk_stages, def_stages, attacker_burned, False)
    rolls_crit = dm.exact_rolls(atk_species, move_id, def_species, atk_stages, def_stages, attacker_burned, True)

    crit_idx = min(len(crit_probs) - 1, max(0, m.crit_rate))
    p_crit = crit_probs[crit_idx]
    mean_norm = sum(rolls_norm) / 16.0
    mean_crit = sum(rolls_crit) / 16.0
    exp_hits = float(m.min_hits) if (m.max_hits <= 1 or m.min_hits == m.max_hits) else 3.0
    avg_hit = (1.0 - p_crit) * mean_norm + p_crit * mean_crit

    hit_dist: tuple[tuple[int, float], ...] = (
        ((m.min_hits, 1.0),) if (m.max_hits > 1 and m.min_hits == m.max_hits) else (MULTI_HIT_DIST if m.max_hits > 1 else ((1, 1.0),))
    )

    exp_dmg = eff_acc * exp_hits * avg_hit
    ko_if_hit = 0.0
    capped_if_hit = 0.0
    for hc, hp in hit_dist:
        if hc == 1:
            ko_norm = sum(1 for x in rolls_norm if x >= def_cur_hp) / 16.0
            ko_crit = sum(1 for x in rolls_crit if x >= def_cur_hp) / 16.0
            cap_norm = sum(min(x, def_cur_hp) for x in rolls_norm) / 16.0
            cap_crit = sum(min(x, def_cur_hp) for x in rolls_crit) / 16.0
            ko_if_hit += hp * ((1.0 - p_crit) * ko_norm + p_crit * ko_crit)
            capped_if_hit += hp * ((1.0 - p_crit) * cap_norm + p_crit * cap_crit)
        else:
            capped_if_hit += hp * min(float(def_cur_hp), hc * avg_hit)
            if hc * rolls_norm[0] >= def_cur_hp:
                ko_if_hit += hp
            elif hc * rolls_crit[-1] >= def_cur_hp:
                lo_n, hi_n = hc * rolls_norm[0], hc * rolls_norm[-1]
                lo_c, hi_c = hc * rolls_crit[0], hc * rolls_crit[-1]
                f_n = 1.0 if lo_n >= def_cur_hp else (0.0 if hi_n < def_cur_hp else (hi_n - def_cur_hp) / max(1.0, hi_n - lo_n))
                f_c = 1.0 if lo_c >= def_cur_hp else (0.0 if hi_c < def_cur_hp else (hi_c - def_cur_hp) / max(1.0, hi_c - lo_c))
                ko_if_hit += hp * ((1.0 - p_crit) * f_n + p_crit * f_c)

    ko_prob = eff_acc * ko_if_hit
    crit_ko_prob = eff_acc * p_crit * (sum(1 for x in rolls_crit if x >= def_cur_hp) / 16.0 if m.max_hits <= 1 else ko_if_hit)
    exp_capped = eff_acc * capped_if_hit
    sure_ko = 1.0 if (eff_acc >= 0.999 and rolls_norm[0] * m.min_hits >= def_cur_hp) else 0.0
    drain_pct = m.drain
    exp_heal = max(0.0, math.floor(exp_capped * drain_pct / 100.0)) if (drain_pct > 0 and exp_capped > 0) else 0.0
    exp_recoil = min(float(own_cur_hp), max(1.0, math.floor(exp_capped * abs(drain_pct) / 100.0)) * eff_acc) if (drain_pct < 0 and exp_capped > 0) else 0.0

    return {
        "expected_damage": exp_dmg,
        "expected_capped_damage": exp_capped,
        "min_damage": float(rolls_norm[0] * m.min_hits),
        "max_damage": float(rolls_crit[-1] * m.max_hits),
        "ko_prob": ko_prob,
        "crit_ko_prob": crit_ko_prob,
        "sure_ko": sure_ko,
        "expected_heal": exp_heal,
        "expected_recoil": exp_recoil,
        "eff_acc": eff_acc,
        "priority": float(m.priority),
        "crit_prob": p_crit,
    }


def empirical_bayes_crit_probs(obs: dict[str, Any], prior_boost: float = 0.14, prior_n: float = 14.0) -> tuple[float, ...]:
    """Infer conservative symmetric crit boost strictly from obs['battle_history']."""
    hist = obs.get("battle_history") or []
    hits = 0
    crits = 0
    saw_move = False
    for ev in hist:
        et = ev.get("type")
        if et == "move_used":
            saw_move = True
        elif et in ("switch", "faint", "battle_end", "miss"):
            saw_move = False
        elif et == "damage" and saw_move and ev.get("note") != "Struggle recoil" and ev.get("effectiveness", 1.0) > 0:
            hits += 1
            if ev.get("crit"):
                crits += 1
    prior_p0 = min(0.5, BASE_CRIT_PROBS[0] + prior_boost)
    post_p0 = (crits + prior_n * prior_p0) / max(1.0, hits + prior_n)
    delta = max(0.0, min(0.25, post_p0 - BASE_CRIT_PROBS[0]))
    return tuple(round(min(1.0, p + delta), 6) for p in BASE_CRIT_PROBS)


class Phase9_5PolicyEngine:
    """Crit-aware generalization of Phase7PolicyEngine operating purely on permitted obs."""

    def __init__(self, dmg_model: ExactDamageModel, opp_model: CalibratedOpponentModel):
        self.dm = dmg_model
        self.om = opp_model
        self._p7 = Phase7PolicyEngine(dmg_model, opp_model)

    def _opp_action_dist(
        self,
        opp_species: str,
        opp_known: list[str] | tuple[str, ...],
        opp_stages: dict[str, int] | None,
        opp_status: str | None,
        target_species: str,
        target_hp: int,
        target_stages: dict[str, int] | None,
        crit_probs: tuple[float, ...],
        agg_mix: float,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        if crit_probs == CRIT_STAGE_PROBS:
            entries, summ = self.om.action_distribution(
                opp_species, opp_known, opp_stages, opp_status, target_species, target_hp, target_stages, agg_mix=agg_mix
            )
            summ = dict(summ)
            summ["crit_ohko_risk"] = summ["expected_ko_prob"]
            return entries, summ

        sp = opp_species.strip().lower()
        tsp = target_species.strip().lower()
        inc_probs = self.om.move_inclusion_probs(sp, opp_known)
        if not inc_probs:
            return [], {
                "mean_threat": 0.0, "risk_adjusted_threat": 0.0, "upper_q85_threat": 0.0,
                "worst_case_threat": 0.0, "expected_ko_prob": 0.0, "max_ko_prob": 0.0, "crit_ohko_risk": 0.0,
            }

        hp = max(1, int(target_hp))
        opp_spe = self.dm.effective_speed(sp, opp_stages, opp_status)
        tgt_spe = self.dm.effective_speed(tsp, target_stages, None)
        opp_slower = opp_spe < tgt_spe
        entries: list[dict[str, Any]] = []
        for mid, p_inc in inc_probs.items():
            met = move_metrics_with_crit(
                self.dm, sp, mid, tsp, hp, 100, crit_probs, opp_stages, target_stages, opp_status == "burn"
            )
            exp_frac = min(1.0, met["expected_capped_damage"] / hp)
            ko_p = met["ko_prob"]
            prio = met["priority"]
            acc = met["eff_acc"]
            u_agg = exp_frac + 0.55 * ko_p + (0.25 if (opp_slower and prio > 0 and ko_p > 0.3) else 0.0)
            u_safe = exp_frac * (1.0 if acc >= 0.90 else 0.80) + 0.35 * met["sure_ko"] - 0.08 * (met["expected_recoil"] / 100.0)
            entries.append({
                "move_id": mid, "p_in_set": p_inc, "exp_frac": exp_frac, "ko_prob": ko_p,
                "u_agg": u_agg, "u_safe": u_safe, "metrics": met,
            })

        max_agg = max(e["u_agg"] for e in entries)
        max_safe = max(e["u_safe"] for e in entries)
        w_agg = [e["p_in_set"] * math.exp((e["u_agg"] - max_agg) / 0.18) for e in entries]
        w_safe = [e["p_in_set"] * math.exp((e["u_safe"] - max_safe) / 0.18) for e in entries]
        s_agg = sum(w_agg) or 1.0
        s_safe = sum(w_safe) or 1.0
        for e, wa, ws in zip(entries, w_agg, w_safe):
            e["p_choose"] = agg_mix * (wa / s_agg) + (1.0 - agg_mix) * (ws / s_safe)
        entries.sort(key=lambda e: (-e["p_choose"], e["move_id"]))

        mean_t = sum(e["p_choose"] * e["exp_frac"] for e in entries)
        var_t = sum(e["p_choose"] * ((e["exp_frac"] - mean_t) ** 2) for e in entries)
        risk_adj = min(1.5, mean_t + 0.65 * math.sqrt(max(0.0, var_t)))
        worst_t = max((e["exp_frac"] for e in entries), default=0.0)
        exp_ko = sum(e["p_choose"] * e["ko_prob"] for e in entries)
        max_ko = max((e["ko_prob"] for e in entries), default=0.0)
        crit_ohko_risk = sum(e["p_choose"] * e["metrics"].get("crit_ko_prob", e["ko_prob"]) for e in entries)

        cum = 0.0
        q85 = worst_t
        for e in sorted(entries, key=lambda x: x["exp_frac"]):
            cum += e["p_choose"]
            if cum >= 0.85:
                q85 = e["exp_frac"]
                break

        return entries, {
            "mean_threat": mean_t, "risk_adjusted_threat": risk_adj, "upper_q85_threat": q85,
            "worst_case_threat": worst_t, "expected_ko_prob": exp_ko, "max_ko_prob": max_ko,
            "crit_ohko_risk": crit_ohko_risk,
        }

    def _score_own_moves(
        self,
        mon: dict[str, Any],
        opp: dict[str, Any],
        opp_entries: list[dict[str, Any]],
        opp_sum: dict[str, float],
        opp_rem: int,
        p: Phase9_5Params,
        own_crit_probs: tuple[float, ...],
    ) -> list[dict[str, Any]]:
        bp = p.base
        sp = str(mon.get("species", "")).strip().lower()
        tsp = str(opp.get("species", "")).strip().lower()
        own_hp, own_max = _own_hp(self.dm, mon)
        opp_hp, _ = _opp_hp_estimate(self.dm, opp)
        own_st = mon.get("stat_stages") or {}
        opp_st = opp.get("stat_stages") or {}
        brn = mon.get("status") == "burn"
        own_spe = self.dm.effective_speed(sp, own_st, mon.get("status"))
        opp_spe = self.dm.effective_speed(tsp, opp_st, opp.get("status"))
        opp_exp_dmg = _threat_value(opp_sum, bp.threat_mode)
        opp_ko = opp_sum["expected_ko_prob"]

        results = []
        for idx, mv in enumerate(mon.get("moves") or []):
            pp = int(mv.get("pp") if mv.get("pp") is not None else 1)
            if pp <= 0:
                continue
            mid = str(mv.get("identifier", "")).strip().lower()
            met = move_metrics_with_crit(
                self.dm, sp, mid, tsp, opp_hp, max(1, own_hp), own_crit_probs, own_st, opp_st, brn
            )
            prio = int(met["priority"])
            p_first = (
                sum(e["p_choose"] * turn_order_probs(own_spe, prio, opp_spe, int(e["metrics"]["priority"]))[0] for e in opp_entries)
                if opp_entries else turn_order_probs(own_spe, prio, opp_spe, 0)[0]
            )
            p_exec = p_first + (1.0 - p_first) * (1.0 - opp_ko)
            dmg_frac = met["expected_capped_damage"] / max(1, opp_hp)
            ko_p = met["ko_prob"]
            avoided = (p_first * ko_p) * opp_exp_dmg * bp.own_hp_weight
            acc_bias = p.safe_lead_accuracy_bias * (1.0 - met["eff_acc"]) if (opp_rem >= 4 or ko_p < 0.70) else 0.0

            sc = (
                bp.opp_hp_weight * dmg_frac * p_exec
                + bp.ko_opp_reward * ko_p * p_exec
                + avoided
                + bp.priority_weight * max(0, prio) * (0.25 if own_spe > opp_spe else 1.0)
                + bp.drain_weight * (met["expected_heal"] / max(1, own_max)) * p_exec
                - bp.recoil_weight * (met["expected_recoil"] / max(1, own_max)) * p_exec
                - acc_bias
            )
            if met["sure_ko"] >= 1.0 and p_first >= 0.999:
                sc += 1.25
            elif met["sure_ko"] >= 1.0:
                sc += 0.55
            if pp <= 2 and met["sure_ko"] < 1.0:
                sc -= bp.pp_low_penalty
            if opp_rem <= 1 and dmg_frac > 0:
                sc += bp.endgame_weight * min(1.0, dmg_frac)
            results.append({"index": idx, "move_id": mid, "score": sc, "p_first": p_first, "metrics": met})
        results.sort(key=lambda r: (-r["score"], r["index"]))
        return results

    def _eval_switch(
        self,
        mon: dict[str, Any],
        opp: dict[str, Any],
        opp_rem: int,
        p: Phase9_5Params,
        opp_crit_probs: tuple[float, ...],
        own_crit_probs: tuple[float, ...],
        is_forced: bool,
        obs: dict[str, Any],
    ) -> float:
        bp = p.base
        sp = str(mon.get("species", "")).strip().lower()
        chp, mhp = _own_hp(self.dm, mon)
        if chp <= 0 or mon.get("fainted"):
            return -9999.0
        opp_sp = str(opp.get("species", "")).strip().lower()
        oe, osum = self._opp_action_dist(
            opp_sp, opp.get("known_moves") or [], opp.get("stat_stages"), opp.get("status"),
            sp, chp, mon.get("stat_stages"), opp_crit_probs, bp.agg_mix,
        )
        et = _threat_value(osum, bp.threat_mode)
        ek = osum["expected_ko_prob"]
        crit_risk = osum.get("crit_ohko_risk", ek)
        if not is_forced:
            shp = max(0, round(chp * max(0.0, 1.0 - et)))
            if shp <= 0 or ek >= 0.70 or (p.crit_ohko_aversion > 0 and crit_risk >= 0.38):
                return -5.0 - ek - p.crit_ohko_aversion * crit_risk
            smon = dict(mon, current_hp=shp)
        else:
            smon = mon
        ms = self._score_own_moves(smon, opp, oe, osum, opp_rem, p, own_crit_probs)
        bo = ms[0]["score"] if ms else 0.0
        hf = _own_hp(self.dm, smon)[0] / mhp
        ov = _species_value(self.dm, mon)
        osp = self.dm.effective_speed(opp_sp, opp.get("stat_stages"), opp.get("status"))
        msp = self.dm.effective_speed(sp, mon.get("stat_stages"), mon.get("status"))
        tmp = bp.tempo_weight if msp > osp else (-0.5 * bp.tempo_weight if msp < osp else 0.0)
        pp = bp.counter_preserve_weight * ov * et if (opp_rem >= 3 and et > 0.45) else 0.0
        cp = 0.0 if is_forced else _recent_switch_cycle_penalty(obs, sp, bp)
        return (
            (1.0 if is_forced else 0.55) * bo
            + bp.own_hp_weight * hf
            - (0.85 if is_forced else 1.25) * et
            - bp.ko_own_penalty * ek * (0.6 if is_forced else 1.3)
            - p.crit_ohko_aversion * crit_risk * (0.3 if is_forced else 0.8)
            + tmp - pp - cp
        )

    def choose(self, obs: dict[str, Any], p: Phase9_5Params) -> dict[str, Any]:
        # Bit-exact fast path when nominal Phase 9 params are used
        if (
            not p.allow_tactical_switch
            and not p.use_bayes_crit_history
            and p.own_crit_probs == BASE_CRIT_PROBS
            and p.opp_crit_probs == BASE_CRIT_PROBS
            and p.crit_ohko_aversion == 0.0
            and p.safe_lead_accuracy_bias == 0.0
        ):
            return self._p7.choose_p2(obs, p.base)

        lg = obs.get("legal_actions") or []
        if not lg:
            return {"action": "struggle"}
        ms = [a for a in lg if a.get("action") == "move"]
        sws = [a for a in lg if a.get("action") == "switch"]
        own = obs.get("active_pokemon") or {}
        opp = obs.get("opponent_active") or {}
        bnc = obs.get("bench") or []
        opp_rem = int(obs.get("opponent_remaining_count", 6))

        if p.use_bayes_crit_history:
            dyn_probs = empirical_bayes_crit_probs(obs, p.bayes_prior_boost, p.bayes_prior_n)
            own_cp = dyn_probs
            opp_cp = dyn_probs
        else:
            own_cp = p.own_crit_probs
            opp_cp = p.opp_crit_probs

        if not ms:
            if not sws:
                return {"action": "struggle"}
            bi = {b.get("index"): b for b in bnc}
            best_a, best_s = sws[0], -1e9
            for sa in sws:
                mon = bi.get(sa.get("index"))
                if not mon or mon.get("fainted"):
                    continue
                sc = self._eval_switch(mon, opp, opp_rem, p, opp_cp, own_cp, True, obs)
                if sc > best_s or (sc == best_s and sa["index"] < best_a["index"]):
                    best_s, best_a = sc, sa
            return best_a

        if any(a.get("action") == "struggle" for a in lg):
            return {"action": "struggle"}

        sp = str(own.get("species", "")).strip().lower()
        chp, mhp = _own_hp(self.dm, own)
        oe, osum = self._opp_action_dist(
            str(opp.get("species", "")).lower(), opp.get("known_moves") or [], opp.get("stat_stages"), opp.get("status"),
            sp, max(1, chp), own.get("stat_stages"), opp_cp, p.base.agg_mix,
        )
        scored = self._score_own_moves(own, opp, oe, osum, opp_rem, p, own_cp)
        legal_idx = {a["index"] for a in ms}
        legal_scored = [r for r in scored if r["index"] in legal_idx]
        if not legal_scored:
            return ms[0]

        top_m = legal_scored[0]
        best_move_act = {"action": "move", "index": top_m["index"]}
        sure_fast_ko = top_m["metrics"]["sure_ko"] >= 1.0 and top_m["p_first"] >= 0.999

        if not p.allow_tactical_switch or sure_fast_ko or not sws:
            return best_move_act

        bp = p.base
        threat_stay = _threat_value(osum, bp.threat_mode)
        ko_stay = osum["expected_ko_prob"]
        crit_risk_stay = osum.get("crit_ohko_risk", ko_stay)
        ov = _species_value(self.dm, own)
        stay_val = (
            top_m["score"]
            + bp.own_hp_weight * (chp / mhp)
            - bp.own_hp_weight * threat_stay * (0.6 + 0.8 * ov)
            - bp.ko_own_penalty * ko_stay * ov
            - p.crit_ohko_aversion * crit_risk_stay * ov
        )
        pk = self.dm.pokemon.get(sp)
        if (pk.cost if pk else 5) <= 3 and ko_stay > 0.5:
            stay_val += bp.sacrifice_bonus

        bi = {b.get("index"): b for b in bnc}
        best_sw_act, best_sw_val = None, -1e9
        for sa in sws:
            mon = bi.get(sa.get("index"))
            if not mon or mon.get("fainted"):
                continue
            sc = self._eval_switch(mon, opp, opp_rem, p, opp_cp, own_cp, False, obs) - bp.switch_cost
            if sc > best_sw_val or (sc == best_sw_val and sa["index"] < best_sw_act["index"]):
                best_sw_val, best_sw_act = sc, sa

        if best_sw_act is not None and best_sw_val > stay_val + bp.switch_gain_margin and threat_stay > 0.30:
            return best_sw_act
        return best_move_act


# Frozen Phase 9 champion base hyperparams
_FROZEN_P9_BASE = Phase7Params(
    threat_mode="mean",
    agg_mix=0.70,
    risk_aversion=0.10,
    ko_opp_reward=1.80,
)

C3_PROBS = tuple(CRIT_SCENARIOS["C3"]["probs"])


def build_policy_candidates() -> dict[str, Phase9_5Params]:
    """Return P_A through P_H policy parameterizations for Stage C screening."""
    return {
        "P_A_frozen_p9": Phase9_5Params(base=_FROZEN_P9_BASE),
        "P_B_cons_opp_crit": Phase9_5Params(
            base=Phase7Params(threat_mode="risk_adjusted", agg_mix=0.70, risk_aversion=0.15, ko_opp_reward=1.80, ko_own_penalty=1.45),
            own_crit_probs=BASE_CRIT_PROBS,
            opp_crit_probs=C3_PROBS,
        ),
        "P_C_symm_crit_c3": Phase9_5Params(
            base=_FROZEN_P9_BASE,
            own_crit_probs=C3_PROBS,
            opp_crit_probs=C3_PROBS,
        ),
        "P_D_bayes_mix_plausible": Phase9_5Params(
            base=Phase7Params(threat_mode="risk_adjusted", agg_mix=0.68, risk_aversion=0.15, ko_opp_reward=1.75),
            own_crit_probs=MIXTURE_CRIT_PROBS,
            opp_crit_probs=MIXTURE_CRIT_PROBS,
        ),
        "P_E_crit_ohko_averse_sw": Phase9_5Params(
            base=Phase7Params(threat_mode="risk_adjusted", agg_mix=0.68, risk_aversion=0.15, ko_opp_reward=1.80, switch_gain_margin=0.22),
            own_crit_probs=MIXTURE_CRIT_PROBS,
            opp_crit_probs=C3_PROBS,
            allow_tactical_switch=True,
            crit_ohko_aversion=0.45,
        ),
        "P_F_safe_ko_endgame": Phase9_5Params(
            base=Phase7Params(threat_mode="mean", agg_mix=0.70, risk_aversion=0.12, ko_opp_reward=1.95, opp_hp_weight=1.0, own_hp_weight=0.90),
            own_crit_probs=tuple(round(0.5 * a + 0.5 * b, 6) for a, b in zip(BASE_CRIT_PROBS, C3_PROBS)),
            opp_crit_probs=C3_PROBS,
            safe_lead_accuracy_bias=0.22,
        ),
        "P_G_empirical_bayes_crit": Phase9_5Params(
            base=_FROZEN_P9_BASE,
            use_bayes_crit_history=True,
            bayes_prior_boost=0.14,
            bayes_prior_n=14.0,
        ),
        "P_H_p2_robust_retune": Phase9_5Params(
            base=Phase7Params(threat_mode="upper_q85", agg_mix=0.65, risk_aversion=0.20, ko_opp_reward=1.70, ko_own_penalty=1.45, own_hp_weight=0.95),
            own_crit_probs=MIXTURE_CRIT_PROBS,
            opp_crit_probs=MIXTURE_CRIT_PROBS,
        ),
    }
