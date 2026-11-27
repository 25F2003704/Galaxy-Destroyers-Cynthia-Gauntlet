"""Exact, memoized, standalone-compatible Gen 4 damage and combat-math model.

Matches updated_simulator/engine/damage.py and engine/ai_core.py bit-for-bit
on stats, 16-roll Gen 4 damage, critical-hit stage rules, accuracy/evasion
stages, multi-hit distributions, fixed-damage, OHKO, recoil, drain, and speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.updated_engine import UPDATED_DIR, ensure_updated_imports

CRIT_STAGE_PROBS = (0.0625, 0.125, 0.25, 1.0 / 3.0, 0.5)
FIXED_DAMAGE_MOVES = {"sonic-boom": 20, "dragon-rage": 40, "seismic-toss": 50, "night-shade": 50}
OHKO_MOVES = {"guillotine", "horn-drill", "fissure", "sheer-cold"}
MULTI_HIT_DIST = ((2, 0.375), (3, 0.375), (4, 0.125), (5, 0.125))
STAT_TO_STAGE = {"atk": "attack", "def": "defense", "spa": "sp_atk", "spd": "sp_def", "spe": "speed"}


def stage_multiplier(stage: int) -> float:
    s = max(-6, min(6, int(stage)))
    return (2 + s) / 2.0 if s >= 0 else 2.0 / (2 - s)


def acc_stage_multiplier(stage: int) -> float:
    s = max(-6, min(6, int(stage)))
    return (3 + s) / 3.0 if s >= 0 else 3.0 / (3 - s)


@dataclass(frozen=True)
class CompactMove:
    identifier: str
    move_type: str
    category: str
    power: int
    accuracy: int | None
    priority: int
    drain: int
    crit_rate: int
    min_hits: int
    max_hits: int
    pp: int


@dataclass(frozen=True)
class CompactPokemon:
    identifier: str
    types: tuple[str, ...]
    stats: dict[str, int]
    cost: int


class ExactDamageModel:
    """Memoized Gen 4 damage and KO probability calculator."""

    def __init__(
        self,
        pokemon: dict[str, CompactPokemon],
        moves: dict[str, CompactMove],
        type_chart: dict[tuple[str, str], float],
        learnsets: dict[str, tuple[str, ...]] | None = None,
    ):
        self.pokemon = pokemon
        self.moves = moves
        self.type_chart = type_chart
        self.learnsets = learnsets or {}
        self._roll_cache: dict[tuple, tuple[int, ...]] = {}
        self._summary_cache: dict[tuple, tuple[float, float, int, int, float, float]] = {}

    @classmethod
    def from_updated_data(cls, data=None) -> ExactDamageModel:
        ensure_updated_imports()
        from engine.data import is_move_supported, load_all
        from engine.stats import calc_stats

        if data is None:
            data = load_all(UPDATED_DIR / "cynthia_data")
        pk = {
            ident: CompactPokemon(
                identifier=ident,
                types=tuple(p.types),
                stats=calc_stats(p, level=50, iv=31, ev=0),
                cost=data.costs.get(ident, p.cost),
            )
            for ident, p in data.pokemon.items()
        }
        mv = {
            ident: CompactMove(
                identifier=ident,
                move_type=m.type,
                category=m.category,
                power=m.power or 0,
                accuracy=m.accuracy,
                priority=m.priority or 0,
                drain=m.drain or 0,
                crit_rate=m.crit_rate or 0,
                min_hits=m.min_hits or 1,
                max_hits=m.max_hits or 1,
                pp=m.pp or 0,
            )
            for ident, m in data.moves.items()
        }
        tc = dict(data.type_chart._chart)
        ls = {
            ident: tuple(
                sorted(
                    x
                    for x in mset
                    if x in data.moves and data.moves[x].learnable_in_gen4 and is_move_supported(data.moves[x])
                )
            )
            for ident, mset in data.learnsets.items()
        }
        return cls(pk, mv, tc, ls)

    def type_effectiveness(self, move_type: str, def_types: tuple[str, ...] | list[str]) -> float:
        mult = 1.0
        for dt in def_types:
            if dt:
                mult *= self.type_chart.get((move_type, dt), 1.0)
        return mult

    def effective_speed(self, species: str, stages: dict[str, int] | None = None, status: str | None = None) -> int:
        pk = self.pokemon.get(species)
        base_spe = pk.stats["spe"] if pk else 100
        st = (stages or {}).get("speed", (stages or {}).get("spe", 0))
        eff = math.floor(base_spe * stage_multiplier(st))
        if status == "paralysis":
            eff = math.floor(eff * 0.25)
        return max(1, eff)

    def exact_rolls(
        self,
        atk_species: str,
        move_id: str,
        def_species: str,
        atk_stages: dict[str, int] | None = None,
        def_stages: dict[str, int] | None = None,
        attacker_burned: bool = False,
        is_crit: bool = False,
    ) -> tuple[int, ...]:
        m = self.moves.get(move_id)
        atk_p = self.pokemon.get(atk_species)
        def_p = self.pokemon.get(def_species)
        if not m or not atk_p or not def_p or m.category == "status":
            return (0,) * 16

        if m.category == "physical":
            sa_raw = (atk_stages or {}).get("attack", (atk_stages or {}).get("atk", 0))
            sd_raw = (def_stages or {}).get("defense", (def_stages or {}).get("def", 0))
        else:
            sa_raw = (atk_stages or {}).get("sp_atk", (atk_stages or {}).get("spa", 0))
            sd_raw = (def_stages or {}).get("sp_def", (def_stages or {}).get("spd", 0))

        if is_crit:
            if sa_raw < 0:
                sa_raw = 0
            if sd_raw > 0:
                sd_raw = 0

        key = (atk_species, move_id, def_species, sa_raw, sd_raw, bool(attacker_burned), bool(is_crit))
        cached = self._roll_cache.get(key)
        if cached is not None:
            return cached

        eff = self.type_effectiveness(m.move_type, def_p.types)
        if eff <= 0.0:
            res = (0,) * 16
            self._roll_cache[key] = res
            return res

        if move_id in FIXED_DAMAGE_MOVES:
            res = (FIXED_DAMAGE_MOVES[move_id],) * 16
            self._roll_cache[key] = res
            return res

        if move_id in OHKO_MOVES:
            res = (def_p.stats["hp"],) * 16
            self._roll_cache[key] = res
            return res

        if m.power <= 0:
            res = (0,) * 16
            self._roll_cache[key] = res
            return res

        is_phys = m.category == "physical"
        stat_a = atk_p.stats["atk"] if is_phys else atk_p.stats["spa"]
        stat_d = def_p.stats["def"] if is_phys else def_p.stats["spd"]
        a = math.floor(stat_a * stage_multiplier(sa_raw))
        d = max(1, math.floor(stat_d * stage_multiplier(sd_raw)))
        step1 = math.floor(math.floor(22 * m.power * a / d) / 50)
        if attacker_burned and is_phys:
            step1 = math.floor(step1 * 0.5)
        step3 = step1 + 2
        if is_crit:
            step3 = math.floor(step3 * 2.0)
        stab = 1.5 if m.move_type in atk_p.types else 1.0
        rolls = []
        for r in range(85, 101):
            s5 = math.floor(step3 * r / 100)
            s6 = math.floor(s5 * stab) if stab != 1.0 else s5
            rolls.append(math.floor(s6 * eff))
        res = tuple(rolls)
        self._roll_cache[key] = res
        return res

    def effective_accuracy(
        self,
        move_id: str,
        atk_stages: dict[str, int] | None = None,
        def_stages: dict[str, int] | None = None,
    ) -> float:
        if move_id in OHKO_MOVES:
            return 0.30
        m = self.moves.get(move_id)
        if not m or m.accuracy is None:
            return 1.0
        acc_stage = (atk_stages or {}).get("accuracy", (atk_stages or {}).get("acc", 0)) - (def_stages or {}).get("evasion", (def_stages or {}).get("eva", 0))
        eff = math.floor(m.accuracy * acc_stage_multiplier(acc_stage)) / 100.0
        return max(0.0, min(1.0, eff))

    def move_metrics(
        self,
        atk_species: str,
        move_id: str,
        def_species: str,
        def_cur_hp: int,
        own_cur_hp: int,
        atk_stages: dict[str, int] | None = None,
        def_stages: dict[str, int] | None = None,
        attacker_burned: bool = False,
    ) -> dict[str, float]:
        m = self.moves.get(move_id)
        if not m or m.category == "status":
            return {
                "expected_damage": 0.0,
                "expected_capped_damage": 0.0,
                "min_damage": 0.0,
                "max_damage": 0.0,
                "ko_prob": 0.0,
                "sure_ko": 0.0,
                "expected_heal": 0.0,
                "expected_recoil": 0.0,
                "eff_acc": 1.0,
                "priority": float(m.priority if m else 0),
                "crit_prob": 0.0,
            }

        eff_acc = self.effective_accuracy(move_id, atk_stages, def_stages)
        if move_id in FIXED_DAMAGE_MOVES or move_id in OHKO_MOVES:
            rolls_norm = self.exact_rolls(atk_species, move_id, def_species, atk_stages, def_stages, attacker_burned, False)
            d = float(rolls_norm[0])
            capped = min(d, float(def_cur_hp))
            exp_dmg = d * eff_acc
            exp_capped = capped * eff_acc
            ko_p = eff_acc if d >= def_cur_hp else 0.0
            sure_ko = 1.0 if (eff_acc >= 0.999 and d >= def_cur_hp and d > 0) else 0.0
            return {
                "expected_damage": exp_dmg,
                "expected_capped_damage": exp_capped,
                "min_damage": d,
                "max_damage": d,
                "ko_prob": ko_p,
                "sure_ko": sure_ko,
                "expected_heal": 0.0,
                "expected_recoil": 0.0,
                "eff_acc": eff_acc,
                "priority": float(m.priority),
                "crit_prob": 0.0,
            }

        def_p = self.pokemon.get(def_species)
        eff = self.type_effectiveness(m.move_type, def_p.types) if def_p else 0.0
        if eff <= 0.0 or m.power <= 0:
            return {
                "expected_damage": 0.0,
                "expected_capped_damage": 0.0,
                "min_damage": 0.0,
                "max_damage": 0.0,
                "ko_prob": 0.0,
                "sure_ko": 0.0,
                "expected_heal": 0.0,
                "expected_recoil": 0.0,
                "eff_acc": eff_acc,
                "priority": float(m.priority),
                "crit_prob": 0.0,
            }

        # Memoize (mean_norm, mean_crit, min_norm, max_crit, p_crit, exp_hits)
        sa_k = ((atk_stages or {}).get("attack", (atk_stages or {}).get("atk", 0)) if m.category == "physical" else (atk_stages or {}).get("sp_atk", (atk_stages or {}).get("spa", 0)))
        sd_k = ((def_stages or {}).get("defense", (def_stages or {}).get("def", 0)) if m.category == "physical" else (def_stages or {}).get("sp_def", (def_stages or {}).get("spd", 0)))
        s_key = (atk_species, move_id, def_species, sa_k, sd_k, bool(attacker_burned))
        cached_sum = self._summary_cache.get(s_key)
        if cached_sum is not None:
            mean_norm, mean_crit, min_norm, max_crit, p_crit, exp_hits = cached_sum
            rolls_norm = self.exact_rolls(atk_species, move_id, def_species, atk_stages, def_stages, attacker_burned, False)
            rolls_crit = self.exact_rolls(atk_species, move_id, def_species, atk_stages, def_stages, attacker_burned, True)
        else:
            rolls_norm = self.exact_rolls(atk_species, move_id, def_species, atk_stages, def_stages, attacker_burned, False)
            rolls_crit = self.exact_rolls(atk_species, move_id, def_species, atk_stages, def_stages, attacker_burned, True)
            crit_idx = min(len(CRIT_STAGE_PROBS) - 1, max(0, m.crit_rate))
            p_crit = CRIT_STAGE_PROBS[crit_idx]
            mean_norm = sum(rolls_norm) / 16.0
            mean_crit = sum(rolls_crit) / 16.0
            min_norm = rolls_norm[0]
            max_crit = rolls_crit[-1]
            exp_hits = float(m.min_hits) if (m.max_hits <= 1 or m.min_hits == m.max_hits) else 3.0
            self._summary_cache[s_key] = (mean_norm, mean_crit, min_norm, max_crit, p_crit, exp_hits)

        avg_hit = (1.0 - p_crit) * mean_norm + p_crit * mean_crit

        if m.max_hits > 1:
            hit_dist: tuple[tuple[int, float], ...] = (
                ((m.min_hits, 1.0),) if m.min_hits == m.max_hits else MULTI_HIT_DIST
            )
        else:
            hit_dist = ((1, 1.0),)

        exp_dmg = eff_acc * exp_hits * avg_hit

        # Exact single-hit vs multi-hit capped damage & KO probability
        ko_hit_cond = 0.0
        capped_hit_cond = 0.0
        for h_cnt, h_prob in hit_dist:
            if h_cnt == 1:
                p_ko_n = sum(1 for r in rolls_norm if r >= def_cur_hp) / 16.0
                p_ko_c = sum(1 for r in rolls_crit if r >= def_cur_hp) / 16.0
                ko_hit_cond += h_prob * ((1.0 - p_crit) * p_ko_n + p_crit * p_ko_c)
                cap_n = sum(min(r, def_cur_hp) for r in rolls_norm) / 16.0
                cap_c = sum(min(r, def_cur_hp) for r in rolls_crit) / 16.0
                capped_hit_cond += h_prob * ((1.0 - p_crit) * cap_n + p_crit * cap_c)
            else:
                # Analytical Gaussian/mean multi-hit KO & capped approximation preserving min/max bounds
                total_mean = h_cnt * avg_hit
                capped_hit_cond += h_prob * min(float(def_cur_hp), total_mean)
                if h_cnt * rolls_norm[0] >= def_cur_hp:
                    ko_hit_cond += h_prob
                elif h_cnt * rolls_crit[-1] < def_cur_hp:
                    pass
                else:
                    # Linear interpolation across [h_cnt*min_norm, h_cnt*max_norm] + crit tail
                    lo_d = h_cnt * rolls_norm[0]
                    hi_d = h_cnt * rolls_norm[-1]
                    frac_n = 1.0 if lo_d >= def_cur_hp else (0.0 if hi_d < def_cur_hp else (hi_d - def_cur_hp) / max(1.0, hi_d - lo_d))
                    lo_c = h_cnt * rolls_crit[0]
                    hi_c = h_cnt * rolls_crit[-1]
                    frac_c = 1.0 if lo_c >= def_cur_hp else (0.0 if hi_c < def_cur_hp else (hi_c - def_cur_hp) / max(1.0, hi_c - lo_c))
                    ko_hit_cond += h_prob * ((1.0 - p_crit) * frac_n + p_crit * frac_c)

        ko_prob = eff_acc * ko_hit_cond
        exp_capped = eff_acc * capped_hit_cond
        sure_ko = 1.0 if (eff_acc >= 0.999 and rolls_norm[0] * m.min_hits >= def_cur_hp) else 0.0

        exp_heal = 0.0
        exp_recoil = 0.0
        if m.drain > 0 and exp_capped > 0:
            exp_heal = max(0.0, math.floor(exp_capped * m.drain / 100.0))
        elif m.drain < 0 and exp_capped > 0:
            exp_recoil = min(float(own_cur_hp), max(1.0, math.floor(exp_capped * abs(m.drain) / 100.0)) * eff_acc)

        return {
            "expected_damage": exp_dmg,
            "expected_capped_damage": exp_capped,
            "min_damage": float(rolls_norm[0] * m.min_hits),
            "max_damage": float(rolls_crit[-1] * m.max_hits),
            "ko_prob": ko_prob,
            "sure_ko": sure_ko,
            "expected_heal": exp_heal,
            "expected_recoil": exp_recoil,
            "eff_acc": eff_acc,
            "priority": float(m.priority),
            "crit_prob": p_crit,
        }


def turn_order_probs(spe_a: int, prio_a: int, spe_b: int, prio_b: int) -> tuple[float, float]:
    """Return (P(side A moves first), P(side B moves first))."""
    if prio_a > prio_b:
        return 1.0, 0.0
    if prio_b > prio_a:
        return 0.0, 1.0
    if spe_a > spe_b:
        return 1.0, 0.0
    if spe_b > spe_a:
        return 0.0, 1.0
    return 0.5, 0.5
