"""Calibrated probabilistic opponent move-inclusion and action-choice model.

Uses only public static Gen 4 game knowledge (learnsets, stats, move data,
type chart) and permitted Battle.observation() fields (known_moves, HP, stages).
"""
from __future__ import annotations

import math
from typing import Any

from src.phase7_damage_model import ExactDamageModel

CANONICAL_POOL = (
    "garchomp",
    "spiritomb",
    "lucario",
    "milotic",
    "roserade",
    "gastrodon",
    "togekiss",
    "glaceon",
    "porygon-z",
)


class CalibratedOpponentModel:
    """Bayesian hypothesis-elimination moveset prior + mixture action model."""

    def __init__(self, dmg_model: ExactDamageModel, top_k_moves: int = 12, ensemble_size: int = 12):
        self.dm = dmg_model
        self.top_k_moves = top_k_moves
        self.ensemble_size = ensemble_size
        self._priors: dict[str, dict[str, Any]] = {}
        for sp in CANONICAL_POOL:
            self._priors[sp] = self._build_species_prior(sp)

    def _move_intrinsic_score(self, species: str, move_id: str) -> float:
        pk = self.dm.pokemon.get(species)
        m = self.dm.moves.get(move_id)
        if not pk or not m or m.category == "status" or m.power <= 0:
            return 0.0
        atk_stat = pk.stats["atk"] if m.category == "physical" else pk.stats["spa"]
        max_off = max(pk.stats["atk"], pk.stats["spa"], 1)
        stat_fit = (atk_stat / max_off) ** 1.6
        stab = 1.5 if m.move_type in pk.types else 1.0
        acc = (m.accuracy if m.accuracy is not None else 100) / 100.0
        eff_pwr = m.power * (3.0 if m.max_hits > 1 and m.min_hits != m.max_hits else float(m.min_hits))
        if move_id in ("sonic-boom", "dragon-rage", "seismic-toss", "night-shade"):
            eff_pwr = 40.0
        prio_bonus = 1.0 + 0.12 * max(0, m.priority)
        drain_bonus = 1.0 + (0.08 if m.drain > 0 else (-0.06 if m.drain < 0 else 0.0))
        pp_factor = 1.0 if m.pp >= 10 else (0.94 if m.pp >= 5 else 0.85)
        return (eff_pwr * acc * stab * stat_fit * prio_bonus * drain_bonus * pp_factor) / 100.0

    def _build_species_prior(self, species: str) -> dict[str, Any]:
        legal = [
            mid
            for mid in self.dm.learnsets.get(species, ())
            if mid in self.dm.moves and self.dm.moves[mid].category in ("physical", "special") and self.dm.moves[mid].power > 0
        ]
        scored = [(self._move_intrinsic_score(species, mid), mid) for mid in legal]
        scored.sort(key=lambda x: (-x[0], x[1]))
        pool = [mid for _, mid in scored[: self.top_k_moves]]
        score_map = {mid: sc for sc, mid in scored}

        # Build diverse ensemble of plausible 4-move sets (weights sum to 1.0)
        hypotheses: list[tuple[frozenset[str], float]] = []
        seen_sets: set[frozenset[str]] = set()

        def _add_set(mids: list[str], weight: float) -> None:
            if len(mids) < 4:
                return
            fs = frozenset(mids[:4])
            if fs not in seen_sets:
                seen_sets.add(fs)
                hypotheses.append((fs, weight))

        if len(pool) >= 4:
            # 1. Greedy STAB+coverage balanced set (diverse types)
            chosen: list[str] = []
            used_types: set[str] = set()
            rem = list(pool)
            while rem and len(chosen) < 4:
                best = max(rem, key=lambda x: score_map[x] + (0.35 if self.dm.moves[x].move_type not in used_types else 0.0))
                rem.remove(best)
                chosen.append(best)
                used_types.add(self.dm.moves[best].move_type)
            _add_set(chosen, 2.2)

            # 2. Pure top-4 highest intrinsic score
            _add_set(pool[:4], 1.8)

            # 3. High-accuracy reliable set (acc >= 95 preferred)
            acc_sorted = sorted(pool, key=lambda x: (score_map[x] * (1.15 if (self.dm.moves[x].accuracy or 100) >= 95 else 0.65), x), reverse=True)
            _add_set(acc_sorted[:4], 1.5)

            # 4. High-power aggressive set
            pwr_sorted = sorted(pool, key=lambda x: ((self.dm.moves[x].power or 0) * (1.5 if self.dm.moves[x].move_type in self.dm.pokemon[species].types else 1.0), score_map[x]), reverse=True)
            _add_set(pwr_sorted[:4], 1.4)

            # 5. Single-move substitutions around top balanced set to reflect move uncertainty
            for drop_idx in range(min(4, len(chosen))):
                for alt in pool[4 : min(len(pool), 10)]:
                    if alt not in chosen:
                        alt_set = list(chosen)
                        alt_set[drop_idx] = alt
                        _add_set(alt_set, 0.75 * (score_map[alt] / max(0.1, score_map[chosen[drop_idx]])))
                    if len(hypotheses) >= self.ensemble_size:
                        break
                if len(hypotheses) >= self.ensemble_size:
                    break

        total_w = sum(w for _, w in hypotheses) or 1.0
        norm_hyp = [(fs, w / total_w) for fs, w in hypotheses]

        # Marginal prior inclusion probabilities
        marginals: dict[str, float] = {}
        for mid in pool:
            p = sum(w for fs, w in norm_hyp if mid in fs)
            if p > 0:
                marginals[mid] = p
        if not marginals and pool:
            for mid in pool[:4]:
                marginals[mid] = 1.0

        return {"pool": pool, "scores": score_map, "hypotheses": norm_hyp, "marginals": marginals}

    def get_prior(self, species: str) -> dict[str, Any]:
        sp = species.strip().lower()
        if sp not in self._priors:
            self._priors[sp] = self._build_species_prior(sp)
        return self._priors[sp]

    def move_inclusion_probs(self, species: str, known_moves: list[str] | tuple[str, ...]) -> dict[str, float]:
        """Posterior probability P(m in opponent's 4-move set | known_moves)."""
        sp = species.strip().lower()
        prior = self.get_prior(sp)
        revealed = [str(m).strip().lower() for m in (known_moves or []) if m]
        revealed_set = set(revealed)

        # If all 4 moves are revealed, posterior is deterministic
        if len(revealed_set) >= 4:
            return {m: 1.0 for m in revealed_set}

        hyps = prior["hypotheses"]
        matching = [(fs, w) for fs, w in hyps if revealed_set.issubset(fs)]
        if matching:
            tot = sum(w for _, w in matching) or 1.0
            probs: dict[str, float] = {}
            for fs, w in matching:
                nw = w / tot
                for mid in fs:
                    probs[mid] = probs.get(mid, 0.0) + nw
            for m in revealed_set:
                probs[m] = 1.0
            return probs

        # Fallback if revealed set includes an unexpected legal move outside top-K hypotheses:
        # keep revealed = 1.0 and distribute residual (4 - |R|) slots proportionally over prior scores.
        probs = {m: 1.0 for m in revealed_set}
        rem_slots = max(0, 4 - len(revealed_set))
        if rem_slots > 0:
            unrev = [(mid, prior["scores"].get(mid, 0.1)) for mid in prior["pool"] if mid not in revealed_set]
            tot_sc = sum(sc for _, sc in unrev) or 1.0
            for mid, sc in unrev:
                probs[mid] = min(1.0, rem_slots * (sc / tot_sc))
        return probs

    def action_distribution(
        self,
        opp_species: str,
        opp_known_moves: list[str] | tuple[str, ...],
        opp_stages: dict[str, int] | None,
        opp_status: str | None,
        target_species: str,
        target_cur_hp: int,
        target_stages: dict[str, int] | None,
        agg_mix: float = 0.65,
        temp: float = 0.18,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Compute posterior move-choice probabilities and calibrated threat summary.

        Returns (move_entries, threat_summary) where each entry has:
          move_id, p_in_set, p_choose, exp_frac, ko_prob, metrics
        """
        sp = opp_species.strip().lower()
        tsp = target_species.strip().lower()
        inc_probs = self.move_inclusion_probs(sp, opp_known_moves)

        if not inc_probs:
            return [], {
                "mean_threat": 0.0,
                "risk_adjusted_threat": 0.0,
                "upper_q85_threat": 0.0,
                "worst_case_threat": 0.0,
                "expected_ko_prob": 0.0,
                "max_ko_prob": 0.0,
            }

        hp = max(1, int(target_cur_hp))
        opp_spe = self.dm.effective_speed(sp, opp_stages, opp_status)
        tgt_spe = self.dm.effective_speed(tsp, target_stages, None)
        opp_slower = opp_spe < tgt_spe

        entries: list[dict[str, Any]] = []
        for mid, p_inc in inc_probs.items():
            met = self.dm.move_metrics(
                atk_species=sp,
                move_id=mid,
                def_species=tsp,
                def_cur_hp=hp,
                own_cur_hp=100,
                atk_stages=opp_stages,
                def_stages=target_stages,
                attacker_burned=(opp_status == "burn"),
            )
            exp_frac = min(1.0, met["expected_capped_damage"] / hp)
            ko_p = met["ko_prob"]
            prio = met["priority"]
            acc = met["eff_acc"]

            # Aggressive / KO utility (mirrors Cynthia ai_core incentives)
            u_agg = exp_frac + 0.55 * ko_p + (0.25 if (opp_slower and prio > 0 and ko_p > 0.3) else 0.0)
            # Safe / accuracy-conscious utility
            u_safe = exp_frac * (1.0 if acc >= 0.90 else 0.80) + 0.35 * met["sure_ko"] - 0.08 * (met["expected_recoil"] / 100.0)
            entries.append({
                "move_id": mid,
                "p_in_set": p_inc,
                "exp_frac": exp_frac,
                "ko_prob": ko_p,
                "u_agg": u_agg,
                "u_safe": u_safe,
                "metrics": met,
            })

        # Compute softmax action choice weights weighted by P(m in M_opp)
        max_agg = max(e["u_agg"] for e in entries)
        max_safe = max(e["u_safe"] for e in entries)
        w_agg = [e["p_in_set"] * math.exp((e["u_agg"] - max_agg) / max(0.05, temp)) for e in entries]
        w_safe = [e["p_in_set"] * math.exp((e["u_safe"] - max_safe) / max(0.05, temp)) for e in entries]
        s_agg = sum(w_agg) or 1.0
        s_safe = sum(w_safe) or 1.0

        for e, wa, ws in zip(entries, w_agg, w_safe):
            e["p_choose"] = agg_mix * (wa / s_agg) + (1.0 - agg_mix) * (ws / s_safe)

        entries.sort(key=lambda e: (-e["p_choose"], e["move_id"]))

        mean_t = sum(e["p_choose"] * e["exp_frac"] for e in entries)
        var_t = sum(e["p_choose"] * ((e["exp_frac"] - mean_t) ** 2) for e in entries)
        std_t = math.sqrt(max(0.0, var_t))
        risk_adj = min(1.5, mean_t + 0.65 * std_t)
        worst_t = max((e["exp_frac"] for e in entries), default=0.0)
        exp_ko = sum(e["p_choose"] * e["ko_prob"] for e in entries)
        max_ko = max((e["ko_prob"] for e in entries), default=0.0)

        # Weighted 85th-percentile threat across plausible chosen moves
        by_dmg = sorted(entries, key=lambda e: e["exp_frac"])
        cum = 0.0
        q85 = worst_t
        for e in by_dmg:
            cum += e["p_choose"]
            if cum >= 0.85:
                q85 = e["exp_frac"]
                break

        return entries, {
            "mean_threat": mean_t,
            "risk_adjusted_threat": risk_adj,
            "upper_q85_threat": q85,
            "worst_case_threat": worst_t,
            "expected_ko_prob": exp_ko,
            "max_ko_prob": max_ko,
        }
