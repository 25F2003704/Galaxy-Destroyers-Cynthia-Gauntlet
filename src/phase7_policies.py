"""Phase 7 competing policy family (P2-P6) and parameterized battle state utility.

All policies operate strictly on permitted Battle.observation("a") dicts and
public static Gen 4 game knowledge via ExactDamageModel and CalibratedOpponentModel.
Never inspects seeds, Battle objects, hidden rosters, or unrevealed moves.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.phase7_damage_model import ExactDamageModel, turn_order_probs
from src.phase7_opponent_model import CalibratedOpponentModel


@dataclass(frozen=True)
class Phase7Params:
    # Threat model & risk parameters
    threat_mode: str = "risk_adjusted"  # mean | risk_adjusted | upper_q85 | worst_case
    agg_mix: float = 0.65
    risk_aversion: float = 0.25

    # Utility & tactical weights
    ko_opp_reward: float = 1.40
    ko_own_penalty: float = 1.35
    opp_hp_weight: float = 1.00
    own_hp_weight: float = 0.85
    tempo_weight: float = 0.14
    priority_weight: float = 0.12
    drain_weight: float = 0.45
    recoil_weight: float = 0.65
    pp_low_penalty: float = 0.04
    counter_preserve_weight: float = 0.22
    coverage_weight: float = 0.12
    endgame_weight: float = 0.18
    catastrophic_penalty: float = 0.35

    # Switching & sacrifice parameters
    switch_cost: float = 0.12
    switch_gain_margin: float = 0.18
    sacrifice_bonus: float = 0.20
    switch_hysteresis: float = 0.28

    # Search & adaptive hybrid parameters
    lookahead_discount: float = 0.85
    beam_me: int = 3
    beam_opp: int = 2
    node_budget: int = 36
    adaptive_margin: float = 0.28
    adaptive_use_two_ply: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _opp_hp_estimate(dm: ExactDamageModel, opp: dict[str, Any]) -> tuple[int, int]:
    sp = str(opp.get("species", "")).strip().lower()
    pk = dm.pokemon.get(sp)
    max_hp = pk.stats["hp"] if pk else 150
    pct = float(opp.get("hp_percent", 100.0))
    cur_hp = max(1, round(max_hp * pct / 100.0))
    return cur_hp, max_hp


def _own_hp(dm: ExactDamageModel, mon: dict[str, Any]) -> tuple[int, int]:
    sp = str(mon.get("species", "")).strip().lower()
    pk = dm.pokemon.get(sp)
    max_hp = int(mon.get("max_hp") or (pk.stats["hp"] if pk else 100))
    cur_hp = int(mon.get("current_hp") if mon.get("current_hp") is not None else round(max_hp * float(mon.get("hp_percent", 100.0)) / 100.0))
    return max(0, cur_hp), max(1, max_hp)


def _species_value(dm: ExactDamageModel, mon: dict[str, Any]) -> float:
    """Estimate static remaining value of a player Pokemon (cost + HP fraction)."""
    sp = str(mon.get("species", "")).strip().lower()
    pk = dm.pokemon.get(sp)
    cost = pk.cost if pk else 5
    cur_hp, max_hp = _own_hp(dm, mon)
    hp_frac = cur_hp / max_hp
    return (0.35 + 0.65 * (cost / 14.0)) * hp_frac


def _recent_switch_cycle_penalty(obs: dict[str, Any], target_species: str, params: Phase7Params) -> float:
    """Penalize switching back into a Pokemon that just switched out in last 3 turns."""
    history = obs.get("battle_history") or []
    turn = int(obs.get("turn", 1))
    if not history or turn <= 1:
        return 0.0
    recent = [
        e for e in history[-18:]
        if e.get("type") == "switch" and e.get("side") == "a" and (turn - int(e.get("turn", 0))) <= 3
    ]
    if any(str(e.get("pokemon", "")).lower() == target_species for e in recent):
        return params.switch_hysteresis
    if len(recent) >= 2:
        return params.switch_hysteresis * 0.6
    return 0.0


def _threat_value(summary: dict[str, float], mode: str) -> float:
    if mode == "mean":
        return summary["mean_threat"]
    if mode == "upper_q85":
        return summary["upper_q85_threat"]
    if mode == "worst_case":
        return summary["worst_case_threat"]
    return summary["risk_adjusted_threat"]


class Phase7PolicyEngine:
    """Stateful-cache (static tables only, zero hidden battle state) policy family."""

    def __init__(self, dmg_model: ExactDamageModel, opp_model: CalibratedOpponentModel):
        self.dm = dmg_model
        self.om = opp_model

    def _score_own_moves(
        self,
        mon: dict[str, Any],
        opp: dict[str, Any],
        opp_entries: list[dict[str, Any]],
        opp_threat_sum: dict[str, float],
        opp_remaining: int,
        params: Phase7Params,
    ) -> list[dict[str, Any]]:
        sp = str(mon.get("species", "")).strip().lower()
        tsp = str(opp.get("species", "")).strip().lower()
        own_hp, own_max = _own_hp(self.dm, mon)
        opp_hp, opp_max = _opp_hp_estimate(self.dm, opp)
        own_stages = mon.get("stat_stages") or {}
        opp_stages = opp.get("stat_stages") or {}
        own_burned = (mon.get("status") == "burn")
        own_spe = self.dm.effective_speed(sp, own_stages, mon.get("status"))
        opp_spe = self.dm.effective_speed(tsp, opp_stages, opp.get("status"))

        # Weighted opponent priority / KO threat when opponent moves first
        opp_exp_dmg_frac = _threat_value(opp_threat_sum, params.threat_mode)
        opp_ko_p = opp_threat_sum["expected_ko_prob"]

        moves = mon.get("moves") or []
        results: list[dict[str, Any]] = []
        for idx, mv in enumerate(moves):
            pp = int(mv.get("pp") if mv.get("pp") is not None else 1)
            if pp <= 0:
                continue
            mid = str(mv.get("identifier", "")).strip().lower()
            met = self.dm.move_metrics(
                atk_species=sp,
                move_id=mid,
                def_species=tsp,
                def_cur_hp=opp_hp,
                own_cur_hp=max(1, own_hp),
                atk_stages=own_stages,
                def_stages=opp_stages,
                attacker_burned=own_burned,
            )
            prio = int(met["priority"])
            # Average turn-order probability weighted against opponent's move distribution
            if opp_entries:
                p_first = sum(
                    e["p_choose"] * turn_order_probs(own_spe, prio, opp_spe, int(e["metrics"]["priority"]))[0]
                    for e in opp_entries
                )
            else:
                p_first = turn_order_probs(own_spe, prio, opp_spe, 0)[0]

            # Expected survival factor to execute move (if moving second, may faint first)
            p_execute = p_first + (1.0 - p_first) * (1.0 - opp_ko_p)

            dmg_frac = met["expected_capped_damage"] / max(1, opp_hp)
            ko_p = met["ko_prob"]
            # If we KO before opponent moves, we avoid opponent's attack this turn
            avoided_opp_dmg = (p_first * ko_p) * opp_exp_dmg_frac * params.own_hp_weight

            score = (
                params.opp_hp_weight * dmg_frac * p_execute
                + params.ko_opp_reward * ko_p * p_execute
                + avoided_opp_dmg
                + params.priority_weight * max(0, prio) * (0.25 if own_spe > opp_spe else 1.0)
                + params.drain_weight * (met["expected_heal"] / max(1, own_max)) * p_execute
                - params.recoil_weight * (met["expected_recoil"] / max(1, own_max)) * p_execute
            )
            if met["sure_ko"] >= 1.0 and p_first >= 0.999:
                score += 1.25  # Deterministic clean KO dominates risky alternatives
            elif met["sure_ko"] >= 1.0:
                score += 0.55

            if pp <= 2 and met["sure_ko"] < 1.0:
                score -= params.pp_low_penalty
            if opp_remaining <= 1 and dmg_frac > 0:
                score += params.endgame_weight * min(1.0, dmg_frac)

            results.append({
                "index": idx,
                "move_id": mid,
                "score": score,
                "p_first": p_first,
                "p_execute": p_execute,
                "metrics": met,
            })
        results.sort(key=lambda r: (-r["score"], r["index"]))
        return results

    def _evaluate_switch_target(
        self,
        mon: dict[str, Any],
        opp: dict[str, Any],
        opp_remaining: int,
        params: Phase7Params,
        is_forced: bool,
        obs: dict[str, Any],
    ) -> tuple[float, float, float]:
        """Score bench Pokemon considering switch-entry damage (if tactical switch)."""
        sp = str(mon.get("species", "")).strip().lower()
        cur_hp, max_hp = _own_hp(self.dm, mon)
        if cur_hp <= 0 or mon.get("fainted"):
            return -9999.0, 1.0, 0.0

        opp_sp = str(opp.get("species", "")).strip().lower()
        opp_known = opp.get("known_moves") or []
        opp_entries, opp_sum = self.om.action_distribution(
            opp_species=opp_sp,
            opp_known_moves=opp_known,
            opp_stages=opp.get("stat_stages"),
            opp_status=opp.get("status"),
            target_species=sp,
            target_cur_hp=cur_hp,
            target_stages=mon.get("stat_stages"),
            agg_mix=params.agg_mix,
        )
        entry_threat = _threat_value(opp_sum, params.threat_mode)
        entry_ko_p = opp_sum["expected_ko_prob"]

        # If tactical switch (not forced), opponent hits this mon on switch-in!
        if not is_forced:
            surv_hp = max(0, round(cur_hp * max(0.0, 1.0 - entry_threat)))
            if surv_hp <= 0 or entry_ko_p >= 0.70:
                return -5.0 - entry_ko_p, entry_threat, 0.0
            sim_mon = dict(mon, current_hp=surv_hp)
        else:
            sim_mon = mon

        moves_scored = self._score_own_moves(sim_mon, opp, opp_entries, opp_sum, opp_remaining, params)
        best_off = moves_scored[0]["score"] if moves_scored else 0.0

        hp_frac = (_own_hp(self.dm, sim_mon)[0]) / max_hp
        own_val = _species_value(self.dm, mon)
        opp_spe = self.dm.effective_speed(opp_sp, opp.get("stat_stages"), opp.get("status"))
        my_spe = self.dm.effective_speed(sp, mon.get("stat_stages"), mon.get("status"))
        tempo = params.tempo_weight if my_spe > opp_spe else (-0.5 * params.tempo_weight if my_spe < opp_spe else 0.0)

        preserve_pen = 0.0
        if opp_remaining >= 3 and entry_threat > 0.45:
            preserve_pen = params.counter_preserve_weight * own_val * entry_threat

        cycle_pen = 0.0 if is_forced else _recent_switch_cycle_penalty(obs, sp, params)

        off_weight = 1.0 if is_forced else 0.55
        total = (
            off_weight * best_off
            + params.own_hp_weight * hp_frac
            - (0.85 if is_forced else 1.25) * entry_threat
            - params.ko_own_penalty * entry_ko_p * (0.6 if is_forced else 1.3)
            + tempo
            - preserve_pen
            - cycle_pen
        )
        return total, entry_threat, best_off

    # ------------------------------------------------------------------
    # P2: Calibrated Damage-Aware Greedy (no voluntary switching)
    # ------------------------------------------------------------------
    def choose_p2(self, obs: dict[str, Any], params: Phase7Params | None = None) -> dict[str, Any]:
        params = params or Phase7Params()
        legal = obs.get("legal_actions") or []
        if not legal:
            return {"action": "struggle"}
        move_acts = [a for a in legal if a.get("action") == "move"]
        switch_acts = [a for a in legal if a.get("action") == "switch"]
        own = obs.get("active_pokemon") or {}
        opp = obs.get("opponent_active") or {}
        bench = obs.get("bench") or []
        opp_rem = int(obs.get("opponent_remaining_count", 6))

        if not move_acts:
            if switch_acts:
                return self._best_forced_switch(switch_acts, bench, opp, opp_rem, params, obs)
            return {"action": "struggle"}
        if any(a.get("action") == "struggle" for a in legal):
            return {"action": "struggle"}

        own_sp = str(own.get("species", "")).strip().lower()
        own_hp, _ = _own_hp(self.dm, own)
        opp_entries, opp_sum = self.om.action_distribution(
            str(opp.get("species", "")).lower(),
            opp.get("known_moves") or [],
            opp.get("stat_stages"),
            opp.get("status"),
            own_sp,
            max(1, own_hp),
            own.get("stat_stages"),
            agg_mix=params.agg_mix,
        )
        scored = self._score_own_moves(own, opp, opp_entries, opp_sum, opp_rem, params)
        legal_idx = {a["index"] for a in move_acts}
        for r in scored:
            if r["index"] in legal_idx:
                return {"action": "move", "index": r["index"]}
        return move_acts[0]

    def _best_forced_switch(
        self,
        switch_acts: list[dict[str, Any]],
        bench: list[dict[str, Any]],
        opp: dict[str, Any],
        opp_rem: int,
        params: Phase7Params,
        obs: dict[str, Any],
    ) -> dict[str, Any]:
        by_idx = {b.get("index"): b for b in bench}
        best_act = switch_acts[0]
        best_sc = -1e9
        for sa in switch_acts:
            mon = by_idx.get(sa.get("index"))
            if not mon or mon.get("fainted"):
                continue
            sc, _, _ = self._evaluate_switch_target(mon, opp, opp_rem, params, is_forced=True, obs=obs)
            if sc > best_sc or (sc == best_sc and sa["index"] < best_act["index"]):
                best_sc = sc
                best_act = sa
        return best_act

    # ------------------------------------------------------------------
    # P3: Risk-Aware Tactical (Calibrated Threat + Smart Switching)
    # ------------------------------------------------------------------
    def _p3_evaluate(self, obs: dict[str, Any], params: Phase7Params) -> tuple[dict[str, Any], dict[str, Any]]:
        legal = obs.get("legal_actions") or []
        if not legal:
            return {"action": "struggle"}, {"margin": 1.0, "sure_fast_ko": False, "has_switch": False}
        move_acts = [a for a in legal if a.get("action") == "move"]
        switch_acts = [a for a in legal if a.get("action") == "switch"]
        own = obs.get("active_pokemon") or {}
        opp = obs.get("opponent_active") or {}
        bench = obs.get("bench") or []
        opp_rem = int(obs.get("opponent_remaining_count", 6))

        if not move_acts:
            act = self._best_forced_switch(switch_acts, bench, opp, opp_rem, params, obs) if switch_acts else {"action": "struggle"}
            return act, {"margin": 1.0, "sure_fast_ko": False, "has_switch": False}
        if any(a.get("action") == "struggle" for a in legal):
            return {"action": "struggle"}, {"margin": 1.0, "sure_fast_ko": False, "has_switch": False}

        own_sp = str(own.get("species", "")).strip().lower()
        own_hp, own_max = _own_hp(self.dm, own)
        opp_entries, opp_sum = self.om.action_distribution(
            str(opp.get("species", "")).lower(),
            opp.get("known_moves") or [],
            opp.get("stat_stages"),
            opp.get("status"),
            own_sp,
            max(1, own_hp),
            own.get("stat_stages"),
            agg_mix=params.agg_mix,
        )
        scored_moves = self._score_own_moves(own, opp, opp_entries, opp_sum, opp_rem, params)
        legal_idx = {a["index"] for a in move_acts}
        legal_scored = [r for r in scored_moves if r["index"] in legal_idx]
        if not legal_scored:
            return move_acts[0], {"margin": 1.0, "sure_fast_ko": False, "has_switch": False}

        top_move = legal_scored[0]
        second_score = legal_scored[1]["score"] if len(legal_scored) > 1 else -999.0
        sure_fast_ko = top_move["metrics"]["sure_ko"] >= 1.0 and top_move["p_first"] >= 0.999
        best_act = {"action": "move", "index": top_move["index"]}

        if sure_fast_ko or not switch_acts:
            return best_act, {
                "margin": top_move["score"] - second_score,
                "sure_fast_ko": sure_fast_ko,
                "has_switch": False,
                "scored_moves": legal_scored,
                "opp_entries": opp_entries,
                "opp_sum": opp_sum,
            }

        # Evaluate staying in vs tactical switching
        threat_stay = _threat_value(opp_sum, params.threat_mode)
        ko_stay = opp_sum["expected_ko_prob"]
        own_val = _species_value(self.dm, own)
        stay_value = (
            top_move["score"]
            + params.own_hp_weight * (own_hp / own_max)
            - params.own_hp_weight * threat_stay * (0.6 + 0.8 * own_val)
            - params.ko_own_penalty * ko_stay * own_val
        )
        # Sacrifice bonus: if low-cost/doomed Pokemon can deal decent chip, prefer staying over burning a switch turn
        pk = self.dm.pokemon.get(own_sp)
        own_cost = pk.cost if pk else 5
        if own_cost <= 3 and ko_stay > 0.5:
            stay_value += params.sacrifice_bonus

        by_idx = {b.get("index"): b for b in bench}
        best_sw_act = None
        best_sw_val = -1e9
        switch_candidates = []
        for sa in switch_acts:
            mon = by_idx.get(sa.get("index"))
            if not mon or mon.get("fainted"):
                continue
            sc, entry_t, off_sc = self._evaluate_switch_target(mon, opp, opp_rem, params, is_forced=False, obs=obs)
            # Adjust to comparable scale: switching forfeits current turn's attack
            adj_sc = sc - params.switch_cost
            switch_candidates.append((adj_sc, sa, entry_t))
            if adj_sc > best_sw_val or (adj_sc == best_sw_val and sa["index"] < best_sw_act["index"]):
                best_sw_val = adj_sc
                best_sw_act = sa

        margin = top_move["score"] - second_score
        if best_sw_act is not None and best_sw_val > stay_value + params.switch_gain_margin and threat_stay > 0.30:
            return best_sw_act, {
                "margin": best_sw_val - stay_value,
                "sure_fast_ko": False,
                "switch_competitive": True,
                "scored_moves": legal_scored,
                "switch_candidates": switch_candidates,
                "opp_entries": opp_entries,
                "opp_sum": opp_sum,
            }

        sw_gap = (best_sw_val - stay_value) if best_sw_act is not None else -999.0
        return best_act, {
            "margin": min(margin, stay_value - best_sw_val) if best_sw_act is not None else margin,
            "sure_fast_ko": False,
            "switch_competitive": (sw_gap > -0.35),
            "scored_moves": legal_scored,
            "switch_candidates": switch_candidates,
            "opp_entries": opp_entries,
            "opp_sum": opp_sum,
        }

    def choose_p3(self, obs: dict[str, Any], params: Phase7Params | None = None) -> dict[str, Any]:
        act, _ = self._p3_evaluate(obs, params or Phase7Params())
        return act

    # ------------------------------------------------------------------
    # P4: Bounded 1-Turn Expectimax
    # ------------------------------------------------------------------
    def _expectimax_1ply(
        self,
        obs: dict[str, Any],
        params: Phase7Params,
        max_opp_branches: int = 5,
        max_switches: int = 2,
    ) -> tuple[list[tuple[float, dict[str, Any], list[tuple[dict[str, Any], float, dict[str, Any]]]]], list[dict[str, Any]]]:
        """Evaluate candidate actions with probability-weighted 1-turn expectimax.

        Returns (ranked_actions, opp_entries) where each ranked item is:
          (utility_score, action_dict, [(branch_state_summary, prob, opp_entry), ...])
        """
        legal = obs.get("legal_actions") or []
        move_acts = [a for a in legal if a.get("action") == "move"]
        switch_acts = [a for a in legal if a.get("action") == "switch"]
        own = obs.get("active_pokemon") or {}
        opp = obs.get("opponent_active") or {}
        bench = obs.get("bench") or []
        opp_rem = int(obs.get("opponent_remaining_count", 6))

        own_sp = str(own.get("species", "")).strip().lower()
        opp_sp = str(opp.get("species", "")).strip().lower()
        own_hp, own_max = _own_hp(self.dm, own)
        opp_hp, opp_max = _opp_hp_estimate(self.dm, opp)
        own_stages = own.get("stat_stages") or {}
        opp_stages = opp.get("stat_stages") or {}
        own_spe = self.dm.effective_speed(own_sp, own_stages, own.get("status"))
        opp_spe = self.dm.effective_speed(opp_sp, opp_stages, opp.get("status"))
        own_val = _species_value(self.dm, own)
        alive_bench = [b for b in bench if not b.get("fainted") and _own_hp(self.dm, b)[0] > 0]

        opp_entries, _ = self.om.action_distribution(
            opp_sp, opp.get("known_moves") or [], opp_stages, opp.get("status"), own_sp, max(1, own_hp), own_stages, agg_mix=params.agg_mix
        )
        top_opp = opp_entries[:max_opp_branches]
        tot_p = sum(e["p_choose"] for e in top_opp) or 1.0
        top_opp = [dict(e, p_norm=e["p_choose"] / tot_p) for e in top_opp]

        ranked: list[tuple[float, dict[str, Any], list[tuple[dict[str, Any], float, dict[str, Any]]]]] = []

        # 1. Evaluate all legal move actions
        moves = own.get("moves") or []
        for a in move_acts:
            idx = a["index"]
            if idx >= len(moves) or int(moves[idx].get("pp") or 0) <= 0:
                continue
            mid = str(moves[idx].get("identifier", "")).strip().lower()
            met_me = self.dm.move_metrics(own_sp, mid, opp_sp, opp_hp, max(1, own_hp), own_stages, opp_stages, own.get("status") == "burn")

            exp_util = 0.0
            worst_util = 1e9
            branches_out: list[tuple[dict[str, Any], float, dict[str, Any]]] = []

            for oe in top_opp:
                p_b = oe["p_norm"]
                omid = oe["move_id"]
                met_opp = oe["metrics"]
                p_me_first, p_opp_first = turn_order_probs(own_spe, int(met_me["priority"]), opp_spe, int(met_opp["priority"]))

                # Probability-weighted outcomes combining hit/miss and turn order:
                # Branch A: Player moves first (prob p_me_first)
                u_a, st_a = self._resolve_ordered_pair(
                    own, own_hp, own_max, own_val, mid, met_me, opp, opp_hp, opp_max, opp_rem, omid, met_opp, me_first=True, params=params, alive_bench=alive_bench
                )
                # Branch B: Opponent moves first (prob p_opp_first)
                if p_opp_first > 0.0:
                    u_b, st_b = self._resolve_ordered_pair(
                        own, own_hp, own_max, own_val, mid, met_me, opp, opp_hp, opp_max, opp_rem, omid, met_opp, me_first=False, params=params, alive_bench=alive_bench
                    )
                else:
                    u_b, st_b = u_a, st_a

                u_branch = p_me_first * u_a + p_opp_first * u_b
                exp_util += p_b * u_branch
                worst_util = min(worst_util, u_branch)
                rep_st = st_a if p_me_first >= p_opp_first else st_b
                branches_out.append((rep_st, p_b, oe))

            pp_pen = params.pp_low_penalty if int(moves[idx].get("pp", 2)) <= 2 and met_me["sure_ko"] < 1.0 else 0.0
            final_u = (1.0 - params.risk_aversion) * exp_util + params.risk_aversion * worst_util - pp_pen
            ranked.append((final_u, a, branches_out))

        # 2. Evaluate top candidate switch actions (pre-filtered by P3 switch score)
        if switch_acts and alive_bench:
            by_idx = {b.get("index"): b for b in bench}
            sw_pre = []
            for sa in switch_acts:
                mon = by_idx.get(sa["index"])
                if not mon or mon.get("fainted"):
                    continue
                sc, _, _ = self._evaluate_switch_target(mon, opp, opp_rem, params, is_forced=False, obs=obs)
                sw_pre.append((sc, sa, mon))
            sw_pre.sort(key=lambda x: (-x[0], x[1]["index"]))

            for _, sa, mon in sw_pre[:max_switches]:
                msp = str(mon.get("species", "")).strip().lower()
                mhp, mmax = _own_hp(self.dm, mon)
                mval = _species_value(self.dm, mon)
                opp_ent_m, _ = self.om.action_distribution(
                    opp_sp, opp.get("known_moves") or [], opp.get("stat_stages"), opp.get("status"), msp, max(1, mhp), mon.get("stat_stages"), agg_mix=params.agg_mix
                )
                top_om = opp_ent_m[:max_opp_branches]
                tot_pm = sum(e["p_choose"] for e in top_om) or 1.0
                cycle_pen = _recent_switch_cycle_penalty(obs, msp, params)

                exp_u = 0.0
                worst_u = 1e9
                branches_out = []
                for oe in top_om:
                    pb = oe["p_choose"] / tot_pm
                    met_o = oe["metrics"]
                    dmg_taken = min(float(mhp), met_o["expected_capped_damage"])
                    p_ko_in = met_o["ko_prob"]
                    rem_hp = max(0, round(mhp - dmg_taken))
                    mspe = self.dm.effective_speed(msp, None, mon.get("status"))
                    tempo = params.tempo_weight if mspe > opp_spe else (-0.5 * params.tempo_weight if mspe < opp_spe else 0.0)
                    u = (
                        -params.switch_cost
                        - cycle_pen
                        - params.own_hp_weight * (dmg_taken / mmax) * (0.7 + 0.6 * mval)
                        - params.ko_own_penalty * p_ko_in * (mval + 0.5)
                        + tempo
                        + 0.15 * mval * (1.0 - p_ko_in)
                    )
                    if p_ko_in > 0.6:
                        u -= params.catastrophic_penalty
                    exp_u += pb * u
                    worst_u = min(worst_u, u)
                    st = {
                        "active": dict(mon, current_hp=rem_hp, fainted=(rem_hp <= 0), stat_stages={"attack": 0, "defense": 0, "sp_atk": 0, "sp_def": 0, "speed": 0, "accuracy": 0, "evasion": 0}),
                        "opp_hp": opp_hp,
                        "opp_fainted": False,
                        "opp_known": sorted(set(opp.get("known_moves") or []) | {oe["move_id"]}),
                        "own_fainted": rem_hp <= 0,
                        "bench": [own] + [b for b in bench if b.get("index") != mon.get("index")],
                    }
                    branches_out.append((st, pb, oe))
                final_u = (1.0 - params.risk_aversion) * exp_u + params.risk_aversion * worst_u
                ranked.append((final_u, sa, branches_out))

        ranked.sort(key=lambda item: (-item[0], 0 if item[1]["action"] == "move" else 1, item[1].get("index", 0)))
        return ranked, top_opp

    def _resolve_ordered_pair(
        self,
        own: dict[str, Any],
        own_hp: int,
        own_max: int,
        own_val: float,
        mid: str,
        met_me: dict[str, float],
        opp: dict[str, Any],
        opp_hp: int,
        opp_max: int,
        opp_rem: int,
        omid: str,
        met_opp: dict[str, float],
        me_first: bool,
        params: Phase7Params,
        alive_bench: list[dict[str, Any]],
    ) -> tuple[float, dict[str, Any]]:
        """Expected utility for an ordered (first, second) move exchange."""
        p_ko_me = met_me["ko_prob"]
        p_ko_opp = met_opp["ko_prob"]
        dmg_to_opp = min(float(opp_hp), met_me["expected_capped_damage"])
        dmg_to_me = min(float(own_hp), met_opp["expected_capped_damage"])
        heal_me = met_me["expected_heal"]
        recoil_me = met_me["expected_recoil"]

        if me_first:
            # Opp attacks only if it survives my move
            p_opp_attacks = 1.0 - p_ko_me
            exp_dmg_to_me = p_opp_attacks * dmg_to_me
            exp_ko_to_me = p_opp_attacks * p_ko_opp
            exp_dmg_to_opp = dmg_to_opp
            exp_ko_to_opp = p_ko_me
        else:
            # I attack only if I survive opp's move
            p_me_attacks = 1.0 - p_ko_opp
            exp_dmg_to_opp = p_me_attacks * dmg_to_opp
            exp_ko_to_opp = p_me_attacks * p_ko_me
            exp_dmg_to_me = dmg_to_me
            exp_ko_to_me = p_ko_opp

        net_own_hp_delta = (exp_dmg_to_me + recoil_me * (1.0 if me_first else (1.0 - p_ko_opp)) - heal_me * (1.0 if me_first else (1.0 - p_ko_opp))) / own_max
        opp_hp_delta = exp_dmg_to_opp / max(1, opp_hp)

        own_sp = str(own.get("species", "")).strip().lower()
        opp_sp = str(opp.get("species", "")).strip().lower()
        own_spe = self.dm.effective_speed(own_sp, own.get("stat_stages"), own.get("status"))
        opp_spe = self.dm.effective_speed(opp_sp, opp.get("stat_stages"), opp.get("status"))
        tempo = params.tempo_weight if own_spe > opp_spe else (-0.5 * params.tempo_weight if own_spe < opp_spe else 0.0)

        # Catastrophic penalty if a high-value mon faints without trading meaningfully
        cat_pen = 0.0
        if not me_first and exp_ko_to_me > 0.55 and own_val > 0.5 and exp_dmg_to_opp / opp_max < 0.25:
            cat_pen = params.catastrophic_penalty * exp_ko_to_me

        endgame_b = params.endgame_weight * opp_hp_delta if opp_rem <= 2 else 0.0

        u = (
            params.opp_hp_weight * opp_hp_delta
            + params.ko_opp_reward * exp_ko_to_opp
            - params.own_hp_weight * net_own_hp_delta * (0.6 + 0.7 * own_val)
            - params.ko_own_penalty * exp_ko_to_me * (0.5 + 0.8 * own_val)
            + tempo * (1.0 - exp_ko_to_me) * (1.0 - exp_ko_to_opp)
            + endgame_b
            - cat_pen
        )

        rem_own_hp = max(0, round(own_hp - exp_dmg_to_me - recoil_me + heal_me))
        rem_opp_hp = max(0, round(opp_hp - exp_dmg_to_opp))
        next_known = sorted(set(opp.get("known_moves") or []) | {omid})
        st = {
            "active": dict(own, current_hp=rem_own_hp, fainted=(rem_own_hp <= 0)),
            "opp_hp": rem_opp_hp,
            "opp_fainted": rem_opp_hp <= 0,
            "opp_known": next_known,
            "own_fainted": rem_own_hp <= 0,
            "bench": None,
        }
        return u, st

    def choose_p4(self, obs: dict[str, Any], params: Phase7Params | None = None) -> dict[str, Any]:
        params = params or Phase7Params()
        legal = obs.get("legal_actions") or []
        if not legal:
            return {"action": "struggle"}
        move_acts = [a for a in legal if a.get("action") == "move"]
        switch_acts = [a for a in legal if a.get("action") == "switch"]
        if not move_acts:
            return self._best_forced_switch(switch_acts, obs.get("bench") or [], obs.get("opponent_active") or {}, int(obs.get("opponent_remaining_count", 6)), params, obs) if switch_acts else {"action": "struggle"}
        if any(a.get("action") == "struggle" for a in legal):
            return {"action": "struggle"}

        ranked, _ = self._expectimax_1ply(obs, params, max_opp_branches=5, max_switches=2)
        return ranked[0][1] if ranked else move_acts[0]

    # ------------------------------------------------------------------
    # P5: Bounded 2-Turn Lookahead (Beam + Node Budget)
    # ------------------------------------------------------------------
    def choose_p5(self, obs: dict[str, Any], params: Phase7Params | None = None) -> dict[str, Any]:
        params = params or Phase7Params()
        legal = obs.get("legal_actions") or []
        if not legal:
            return {"action": "struggle"}
        move_acts = [a for a in legal if a.get("action") == "move"]
        switch_acts = [a for a in legal if a.get("action") == "switch"]
        if not move_acts:
            return self._best_forced_switch(switch_acts, obs.get("bench") or [], obs.get("opponent_active") or {}, int(obs.get("opponent_remaining_count", 6)), params, obs) if switch_acts else {"action": "struggle"}
        if any(a.get("action") == "struggle" for a in legal):
            return {"action": "struggle"}

        ranked, _ = self._expectimax_1ply(obs, params, max_opp_branches=4, max_switches=2)
        if not ranked:
            return move_acts[0]
        if len(ranked) == 1:
            return ranked[0][1]

        opp = obs.get("opponent_active") or {}
        opp_rem = int(obs.get("opponent_remaining_count", 6))
        _, opp_max = _opp_hp_estimate(self.dm, opp)
        bench = obs.get("bench") or []

        best_act = ranked[0][1]
        best_val = -1e9
        nodes_used = 0

        for u1, act, branches in ranked[: max(1, params.beam_me)]:
            if nodes_used >= params.node_budget:
                break
            ply2_acc = 0.0
            prob_sum = 0.0
            for st, pb, _oe in branches[: max(1, params.beam_opp)]:
                nodes_used += 1
                if nodes_used > params.node_budget:
                    break
                if st["opp_fainted"]:
                    # Terminal KO gain in ply 1; small continuation advantage
                    v2 = 0.35 if opp_rem > 1 else 1.0
                else:
                    next_bench = st["bench"] if st["bench"] is not None else bench
                    if st["own_fainted"]:
                        alive = [b for b in next_bench if not b.get("fainted") and _own_hp(self.dm, b)[0] > 0]
                        if not alive:
                            v2 = -1.0
                        else:
                            # Approximate best forced replacement for ply 2
                            next_opp = dict(opp, hp_percent=round(100.0 * st["opp_hp"] / max(1, opp_max), 1), known_moves=st["opp_known"])
                            best_rep = max(
                                alive,
                                key=lambda b: self._evaluate_switch_target(b, next_opp, opp_rem, params, is_forced=True, obs=obs)[0],
                            )
                            next_obs = {
                                "turn": int(obs.get("turn", 1)) + 1,
                                "active_pokemon": best_rep,
                                "bench": [b for b in next_bench if b.get("index") != best_rep.get("index")],
                                "opponent_active": next_opp,
                                "opponent_remaining_count": opp_rem,
                                "legal_actions": [{"action": "move", "index": i} for i, m in enumerate(best_rep.get("moves") or []) if int(m.get("pp") or 1) > 0],
                                "battle_history": [],
                            }
                            r2, _ = self._expectimax_1ply(next_obs, params, max_opp_branches=3, max_switches=0)
                            v2 = r2[0][0] if r2 else -0.5
                    else:
                        next_opp = dict(opp, hp_percent=round(100.0 * st["opp_hp"] / max(1, opp_max), 1), known_moves=st["opp_known"])
                        next_active = dict(st["active"])
                        if act["action"] == "move":
                            mvs = [dict(m) for m in (next_active.get("moves") or [])]
                            if act["index"] < len(mvs):
                                mvs[act["index"]]["pp"] = max(0, int(mvs[act["index"]].get("pp") or 1) - 1)
                            next_active["moves"] = mvs
                        next_obs = {
                            "turn": int(obs.get("turn", 1)) + 1,
                            "active_pokemon": next_active,
                            "bench": next_bench,
                            "opponent_active": next_opp,
                            "opponent_remaining_count": opp_rem,
                            "legal_actions": [{"action": "move", "index": i} for i, m in enumerate(next_active.get("moves") or []) if int(m.get("pp") or 0) > 0],
                            "battle_history": [],
                        }
                        if not next_obs["legal_actions"]:
                            v2 = -0.4
                        else:
                            r2, _ = self._expectimax_1ply(next_obs, params, max_opp_branches=3, max_switches=0)
                            v2 = r2[0][0] if r2 else 0.0
                ply2_acc += pb * v2
                prob_sum += pb

            cont = (ply2_acc / prob_sum) if prob_sum > 0 else 0.0
            total_v = u1 + params.lookahead_discount * cont
            if total_v > best_val:
                best_val = total_v
                best_act = act

        return best_act

    # ------------------------------------------------------------------
    # P6: Adaptive Hybrid (Fast P3 on clear decisions, P4/P5 on hard turns)
    # ------------------------------------------------------------------
    def choose_p6(self, obs: dict[str, Any], params: Phase7Params | None = None) -> dict[str, Any]:
        params = params or Phase7Params()
        act_p3, info = self._p3_evaluate(obs, params)
        if info.get("sure_fast_ko"):
            return act_p3
        if not info.get("switch_competitive") and info.get("margin", 0.0) >= params.adaptive_margin:
            return act_p3
        if params.adaptive_use_two_ply:
            return self.choose_p5(obs, params)
        return self.choose_p4(obs, params)
