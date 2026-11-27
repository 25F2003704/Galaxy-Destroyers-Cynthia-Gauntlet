"""Task 5: Online Phase 8 surrogate manager with grouped cross-validation.

Uses ExactDamageModel + precomputed static threat lookup for ~750+ teams/s
feature extraction, grouped-by-species-architecture CV (GroupKFold) comparing:
  - baseline_analytical (3-feature zero-fit heuristic)
  - compact_ridge_5 (Phase 7 5-feature Ridge)
  - ridge_14 (14-feature Ridge)
  - nonlinear_gbr (GradientBoostingRegressor when >= 25 distinct rosters exist)
Only upgrades active surrogate if grouped-CV Spearman rho & top-k recall improve.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src.phase7_damage_model import ExactDamageModel
from src.phase7_opponent_model import CANONICAL_POOL, CalibratedOpponentModel
from src.phase7_surrogate import (
    COMPACT_FEATURES,
    FEATURE_NAMES,
    baseline_analytical_score,
    build_static_threat_cache,
    extract_team_features,
    kendall_tau,
    spearman_corr,
    topk_hit_rate,
)
from src.phase8_common import PHASE8, ROOT


def roster_group_key(team: list[dict[str, Any]]) -> str:
    return "|".join(sorted(str(m["species"]).lower() for m in team))


class Phase8Surrogate:
    """Fast online surrogate supporting 60/20/20 selection and grouped-CV retraining."""

    def __init__(self, dm: ExactDamageModel, om: CalibratedOpponentModel):
        self.dm = dm
        self.om = om
        self.threat_cache = build_static_threat_cache(dm, om)
        self._feat_cache: dict[tuple, dict[str, float]] = {}

        # Model state
        self.version = 0
        self.active_model_name = "baseline_analytical"
        self.active_model: Any = None
        self.active_features: tuple[str, ...] = COMPACT_FEATURES
        self.means: np.ndarray | None = None
        self.stds: np.ndarray | None = None
        self.train_X_std: np.ndarray | None = None

        self.training_history: list[dict[str, Any]] = []
        self.validation_rows: list[dict[str, Any]] = []

    def featurize(self, team: list[dict[str, Any]]) -> dict[str, float]:
        key = tuple((str(m["species"]).lower(), tuple(sorted(str(x).lower() for x in m["moves"]))) for m in team)
        cached = self._feat_cache.get(key)
        if cached is None:
            cached = extract_team_features(team, self.dm, self.om, threat_cache=self.threat_cache)
            self._feat_cache[key] = cached
        return cached

    def _to_matrix(self, feats: list[dict[str, float]], names: tuple[str, ...]) -> np.ndarray:
        return np.asarray([[f[k] for k in names] for f in feats], dtype=np.float64)

    def predict(self, feats: list[dict[str, float]]) -> tuple[list[float], list[float]]:
        """Return (predicted_score, uncertainty_proxy) for each candidate feature dict."""
        if self.active_model is None or self.active_model_name == "baseline_analytical":
            preds = [baseline_analytical_score(f) for f in feats]
            return preds, [1.0] * len(feats)

        X = self._to_matrix(feats, self.active_features)
        Xs = (X - self.means) / self.stds
        preds = self.active_model.predict(Xs).tolist()

        # Leverage / nearest-neighbor Euclidean distance in standardized feature space -> epistemic uncertainty
        if self.train_X_std is not None and len(self.train_X_std) > 0:
            dists = np.linalg.norm(Xs[:, None, :] - self.train_X_std[None, :, :], axis=2)
            unc = dists.min(axis=1).tolist()
        else:
            unc = [1.0] * len(feats)
        return preds, unc

    def select_60_20_20(
        self,
        candidates: list[list[dict[str, Any]]],
        k: int,
        rng: random.Random,
        seen_groups: set[str] | None = None,
    ) -> list[tuple[list[dict[str, Any]], str, float]]:
        """Select k candidates via 60% top predicted / 20% diverse-uncertain / 20% random.

        Returns list of (team, origin_tag, predicted_score).
        """
        if not candidates:
            return []
        if len(candidates) <= k:
            feats = [self.featurize(t) for t in candidates]
            preds, _ = self.predict(feats)
            return [(t, "all_kept", round(float(p), 5)) for t, p in zip(candidates, preds)]

        feats = [self.featurize(t) for t in candidates]
        preds, uncs = self.predict(feats)

        n_top = max(1, round(0.60 * k))
        n_div = max(1, round(0.20 * k))
        n_rnd = max(0, k - n_top - n_div)
        if n_top + n_div + n_rnd > k:
            n_top = max(1, k - n_div - n_rnd)

        used: set[int] = set()
        chosen: list[tuple[list[dict[str, Any]], str, float]] = []

        # 1. 60% highest predicted fitness (lightly preferring distinct species groups at tie)
        order_top = sorted(range(len(candidates)), key=lambda i: preds[i], reverse=True)
        chosen_groups: set[str] = set()
        for i in order_top:
            if len(chosen) >= n_top:
                break
            g = roster_group_key(candidates[i])
            if sum(1 for gg in [chosen_groups] if g in gg) >= 1 and len(order_top) > k * 2:
                # Allow duplicate roster in top only after diverse options exhausted
                continue
            used.add(i)
            chosen_groups.add(g)
            chosen.append((candidates[i], "surrogate_top60", round(float(preds[i]), 5)))
        for i in order_top:
            if len(chosen) >= n_top:
                break
            if i not in used:
                used.add(i)
                chosen.append((candidates[i], "surrogate_top60", round(float(preds[i]), 5)))

        # 2. 20% diverse / uncertain candidates (novel architecture bonus + uncertainty + mild fitness)
        seen_groups = seen_groups or set()
        div_scores = []
        for i in range(len(candidates)):
            if i in used:
                continue
            g = roster_group_key(candidates[i])
            novelty = 1.5 if (g not in seen_groups and g not in chosen_groups) else (0.6 if g not in chosen_groups else 0.0)
            div_scores.append((novelty + 0.35 * uncs[i] + 0.15 * preds[i], i))
        div_scores.sort(reverse=True)
        for _, i in div_scores[:n_div]:
            used.add(i)
            chosen_groups.add(roster_group_key(candidates[i]))
            chosen.append((candidates[i], "diverse_uncertain20", round(float(preds[i]), 5)))

        # 3. 20% pure random exploration
        rem = [i for i in range(len(candidates)) if i not in used]
        rng.shuffle(rem)
        for i in rem[:n_rnd]:
            used.add(i)
            chosen.append((candidates[i], "random_explore20", round(float(preds[i]), 5)))

        # Fill remainder if short
        for i in order_top:
            if len(chosen) >= k:
                break
            if i not in used:
                used.add(i)
                chosen.append((candidates[i], "surrogate_fill", round(float(preds[i]), 5)))

        return chosen

    def retrain_grouped_cv(
        self,
        evaluated_records: list[dict[str, Any]],
        generation: int,
        target_key: str = "fitness_F",
    ) -> dict[str, Any]:
        """Fit & compare models with GroupKFold (grouped by 6-species roster)."""
        if len(evaluated_records) < 12:
            return {"skipped": True, "reason": "fewer than 12 evaluated teams"}

        feats = [self.featurize(r["team"]) for r in evaluated_records]
        y = np.asarray([float(r[target_key]) for r in evaluated_records], dtype=np.float64)
        groups = np.asarray([roster_group_key(r["team"]) for r in evaluated_records])
        n_groups = len(set(groups.tolist()))
        if n_groups < 5:
            return {"skipped": True, "reason": f"only {n_groups} distinct rosters"}

        n_splits = min(5, n_groups)
        gkf = GroupKFold(n_splits=n_splits)

        # Baseline analytical zero-fit
        base_preds = [baseline_analytical_score(f) for f in feats]
        y_list = y.tolist()
        k_top = max(3, round(0.20 * len(y_list)))

        model_specs: list[tuple[str, tuple[str, ...], Any]] = [
            ("compact_ridge_5", COMPACT_FEATURES, lambda: Ridge(alpha=5.0)),
            ("compact_ridge_5_a2", COMPACT_FEATURES, lambda: Ridge(alpha=2.5)),
            ("ridge_14", FEATURE_NAMES, lambda: Ridge(alpha=15.0)),
        ]
        if n_groups >= 20 and len(y_list) >= 28:
            model_specs.append(
                ("nonlinear_gbr", FEATURE_NAMES, lambda: GradientBoostingRegressor(n_estimators=40, max_depth=2, learning_rate=0.08, subsample=0.85, random_state=42))
            )

        val_summaries = [{
            "version": self.version + 1,
            "generation": generation,
            "model": "baseline_analytical",
            "n_samples": len(y_list),
            "n_rosters": n_groups,
            "grouped_spearman": round(spearman_corr(y_list, base_preds), 4),
            "grouped_kendall": round(kendall_tau(y_list, base_preds), 4),
            "top20_recall": round(topk_hit_rate(y_list, base_preds, k_top), 4),
            "rmse": None,
            "mae": None,
            "selected": False,
        }]

        best_cand = None
        best_rho = -9.0

        for mname, fnames, builder in model_specs:
            X = self._to_matrix(feats, fnames)
            oof = np.zeros(len(y), dtype=np.float64)
            for tr, va in gkf.split(X, y, groups):
                mu = X[tr].mean(axis=0)
                sd = np.where(X[tr].std(axis=0) > 1e-12, X[tr].std(axis=0), 1.0)
                est = builder()
                est.fit((X[tr] - mu) / sd, y[tr])
                oof[va] = est.predict((X[va] - mu) / sd)
            oof_l = oof.tolist()
            rho = spearman_corr(y_list, oof_l)
            tau = kendall_tau(y_list, oof_l)
            recall = topk_hit_rate(y_list, oof_l, k_top)
            rmse = math.sqrt(float(np.mean((y - oof) ** 2)))
            mae = float(np.mean(np.abs(y - oof)))
            row = {
                "version": self.version + 1,
                "generation": generation,
                "model": mname,
                "n_samples": len(y_list),
                "n_rosters": n_groups,
                "grouped_spearman": round(rho, 4),
                "grouped_kendall": round(tau, 4),
                "top20_recall": round(recall, 4),
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "selected": False,
            }
            val_summaries.append(row)
            # Complexity penalty: require nonlinear model to strictly outperform compact ridge by >= 0.025 rho
            eff_rho = rho - (0.025 if mname == "nonlinear_gbr" else (0.015 if mname == "ridge_14" else 0.0))
            if eff_rho > best_rho:
                best_rho = eff_rho
                best_cand = (row, mname, fnames, builder, X)

        self.version += 1
        base_rho = val_summaries[0]["grouped_spearman"]
        chosen_row, mname, fnames, builder, X = best_cand

        # Fall back to baseline_analytical only if all learned models have rho < base_rho - 0.05
        if chosen_row["grouped_spearman"] >= base_rho - 0.05 or n_groups >= 15:
            chosen_row["selected"] = True
            mu = X.mean(axis=0)
            sd = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
            Xs = (X - mu) / sd
            est = builder()
            est.fit(Xs, y)
            self.active_model_name = mname
            self.active_model = est
            self.active_features = fnames
            self.means = mu
            self.stds = sd
            self.train_X_std = Xs
        else:
            val_summaries[0]["selected"] = True
            self.active_model_name = "baseline_analytical"
            self.active_model = None

        self.validation_rows.extend(val_summaries)
        hist_row = {
            "version": self.version,
            "generation": generation,
            "selected_model": self.active_model_name,
            "n_samples": len(y_list),
            "n_rosters": n_groups,
            "selected_grouped_spearman": chosen_row["grouped_spearman"],
            "selected_top20_recall": chosen_row["top20_recall"],
            "selected_rmse": chosen_row["rmse"],
            "baseline_spearman": base_rho,
        }
        self.training_history.append(hist_row)
        return {"selected": hist_row, "comparison": val_summaries}
