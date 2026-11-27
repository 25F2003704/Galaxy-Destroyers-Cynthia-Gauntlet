"""Task 9: Fast analytical pre-evaluation team surrogate for Phase 8 foundation.

Computes analytical combat/coverage/threat features for legal 6-Pokemon teams
against the 9-species canonical opponent pool using ExactDamageModel and
CalibratedOpponentModel, fits a lightweight Ridge regression surrogate via
strict cross-validation (LOOCV + 5-fold CV) against simulated win rates and J,
and compares ranking correlation and throughput against baseline heuristics.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

from src.phase7_canonical import ensure_phase7_banks
from src.phase7_common import (
    PHASE7,
    SEED_MANIFEST,
    Phase7Budget,
    json_atomic,
    load_player_archive,
)
from src.phase7_damage_model import ExactDamageModel
from src.phase7_experiment import compute_metrics
from src.phase7_opponent_model import CANONICAL_POOL, CalibratedOpponentModel
from src.phase7_runner import Phase7Evaluator
from src.updated_engine import UPDATED_ENGINE_HASH, UpdatedEngineAdapter


FEATURE_NAMES = (
    "lead_speed_win_frac",
    "mean_speed_win_frac",
    "off_max_dmg_mean",
    "off_max_dmg_min",
    "off_ko_frac",
    "def_best_threat_mean",
    "def_best_threat_worst",
    "safe_counter_frac",
    "coverage_type_frac",
    "stab_type_frac",
    "phys_spec_balance",
    "total_bulk_norm",
    "high_cost_share",
    "mean_move_acc",
)


COMPACT_FEATURES = (
    "mean_speed_win_frac",
    "off_max_dmg_mean",
    "off_ko_frac",
    "def_best_threat_mean",
    "total_bulk_norm",
)


def build_static_threat_cache(dm: ExactDamageModel, om: CalibratedOpponentModel) -> dict[tuple[str, str], float]:
    """Precompute canonical full-HP expected threat for (opp_species, player_species)."""
    cache: dict[tuple[str, str], float] = {}
    for osp in CANONICAL_POOL:
        for msp, mpk in dm.pokemon.items():
            own_hp = max(1, mpk.stats["hp"])
            _, t_sum = om.action_distribution(
                opp_species=osp,
                opp_known_moves=[],
                opp_stages=None,
                opp_status=None,
                target_species=msp,
                target_cur_hp=own_hp,
                target_stages=None,
                agg_mix=0.65,
            )
            cache[(osp, msp)] = t_sum["mean_threat"]
    return cache


def extract_team_features(
    team: list[dict[str, Any]],
    dm: ExactDamageModel,
    om: CalibratedOpponentModel,
    threat_cache: dict[tuple[str, str], float] | None = None,
) -> dict[str, float]:
    """Compute inexpensive zero-simulation analytical features for one 6-Pokemon team."""
    if not team:
        return {k: 0.0 for k in FEATURE_NAMES}

    opp_specs = CANONICAL_POOL
    lead_sp = str(team[0]["species"]).lower()
    lead_spe = dm.effective_speed(lead_sp)
    lead_speed_win_frac = sum(1.0 for osp in opp_specs if lead_spe > dm.effective_speed(osp)) / len(opp_specs)

    speed_wins = 0.0
    for mon in team:
        msp = str(mon["species"]).lower()
        mspe = dm.effective_speed(msp)
        speed_wins += sum(1.0 for osp in opp_specs if mspe > dm.effective_speed(osp))
    mean_speed_win_frac = speed_wins / (len(team) * len(opp_specs))

    off_best_list: list[float] = []
    off_ko_hits = 0
    def_best_list: list[float] = []
    safe_counters = 0

    for osp in opp_specs:
        opk = dm.pokemon.get(osp)
        opp_hp = opk.stats["hp"] if opk else 150
        best_dmg_to_opp = 0.0
        has_ko = False
        best_def_threat = 2.0
        has_safe_counter = False

        for mon in team:
            msp = str(mon["species"]).lower()
            mpk = dm.pokemon.get(msp)
            own_hp = mpk.stats["hp"] if mpk else 120

            mon_best_exp = 0.0
            for mid in mon.get("moves") or []:
                met = dm.move_metrics(msp, str(mid).lower(), osp, opp_hp, own_hp)
                frac = min(1.25, met["expected_damage"] / max(1, opp_hp))
                if frac > mon_best_exp:
                    mon_best_exp = frac
                if met["ko_prob"] >= 0.70:
                    has_ko = True
            if mon_best_exp > best_dmg_to_opp:
                best_dmg_to_opp = mon_best_exp

            if threat_cache is not None and (osp, msp) in threat_cache:
                thr = threat_cache[(osp, msp)]
            else:
                _, t_sum = om.action_distribution(
                    opp_species=osp,
                    opp_known_moves=[],
                    opp_stages=None,
                    opp_status=None,
                    target_species=msp,
                    target_cur_hp=own_hp,
                    target_stages=None,
                    agg_mix=0.65,
                )
                thr = t_sum["mean_threat"]
            if thr < best_def_threat:
                best_def_threat = thr
            if thr < 0.45 and mon_best_exp >= 0.50:
                has_safe_counter = True

        off_best_list.append(min(1.25, best_dmg_to_opp))
        if has_ko:
            off_ko_hits += 1
        def_best_list.append(min(1.25, best_def_threat))
        if has_safe_counter:
            safe_counters += 1

    cov_types: set[str] = set()
    stab_types: set[str] = set()
    phys_w = 0.0
    spec_w = 0.0
    bulk_sum = 0.0
    total_cost = 0
    high_cost = 0
    acc_vals: list[float] = []

    for mon in team:
        msp = str(mon["species"]).lower()
        mpk = dm.pokemon.get(msp)
        cost = mpk.cost if mpk else 5
        total_cost += cost
        if cost >= 7:
            high_cost += cost
        if mpk:
            for tp in mpk.types:
                if tp:
                    stab_types.add(tp)
            bulk_sum += mpk.stats["hp"] * (mpk.stats["def"] + mpk.stats["spd"]) * 0.5
        for mid in mon.get("moves") or []:
            mv = dm.moves.get(str(mid).lower())
            if mv and mv.category in ("physical", "special") and mv.power > 0:
                cov_types.add(mv.move_type)
                eff_acc = (mv.accuracy if mv.accuracy is not None else 100) / 100.0
                acc_vals.append(eff_acc)
                if mv.category == "physical":
                    phys_w += cost
                else:
                    spec_w += cost

    ps_tot = phys_w + spec_w
    phys_spec_balance = 1.0 - abs((phys_w / ps_tot) - 0.5) * 2.0 if ps_tot > 0 else 0.0

    return {
        "lead_speed_win_frac": lead_speed_win_frac,
        "mean_speed_win_frac": mean_speed_win_frac,
        "off_max_dmg_mean": sum(off_best_list) / len(off_best_list),
        "off_max_dmg_min": min(off_best_list),
        "off_ko_frac": off_ko_hits / len(opp_specs),
        "def_best_threat_mean": sum(def_best_list) / len(def_best_list),
        "def_best_threat_worst": max(def_best_list),
        "safe_counter_frac": safe_counters / len(opp_specs),
        "coverage_type_frac": len(cov_types) / 17.0,
        "stab_type_frac": len(stab_types) / 17.0,
        "phys_spec_balance": phys_spec_balance,
        "total_bulk_norm": bulk_sum / 100000.0,
        "high_cost_share": high_cost / max(1, total_cost),
        "mean_move_acc": sum(acc_vals) / max(1, len(acc_vals)),
    }


def baseline_analytical_score(feat: dict[str, float]) -> float:
    """Simple zero-fit analytical damage/threat baseline for surrogate comparison."""
    return feat["off_max_dmg_mean"] - 0.55 * feat["def_best_threat_mean"] + 0.25 * feat["off_ko_frac"]


def _average_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_r
        i = j
    return ranks


def spearman_corr(y_true: list[float], y_pred: list[float]) -> float:
    n = len(y_true)
    if n < 2:
        return 0.0
    rx = _average_ranks(y_true)
    ry = _average_ranks(y_pred)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def kendall_tau(y_true: list[float], y_pred: list[float]) -> float:
    n = len(y_true)
    if n < 2:
        return 0.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dt = y_true[i] - y_true[j]
            dp = y_pred[i] - y_pred[j]
            if dt == 0 or dp == 0:
                continue
            if dt * dp > 0:
                conc += 1
            else:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot > 0 else 0.0


def topk_hit_rate(y_true: list[float], y_pred: list[float], k: int) -> float:
    k = min(k, len(y_true))
    if k <= 0:
        return 0.0
    true_top = set(sorted(range(len(y_true)), key=lambda i: y_true[i], reverse=True)[:k])
    pred_top = set(sorted(range(len(y_pred)), key=lambda i: y_pred[i], reverse=True)[:k])
    return len(true_top & pred_top) / k


def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination with partial pivoting for small d x d systems."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        denom = M[col][col]
        if abs(denom) < 1e-12:
            denom = 1e-12
        for j in range(col, n + 1):
            M[col][j] /= denom
        for r in range(n):
            if r != col and abs(M[r][col]) > 1e-15:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_ridge(X: list[list[float]], y: list[float], alpha: float) -> tuple[list[float], float, list[float], list[float]]:
    """Fit standardized Ridge linear model (X_std * w + b) returning (weights, bias, means, stds)."""
    n = len(X)
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((X[i][j] - means[j]) ** 2 for i in range(n)) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    Xs = [[(X[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    y_mean = sum(y) / n

    # Normal equations: (Xs^T Xs + alpha I) w = Xs^T (y - y_mean)
    A = [[0.0] * d for _ in range(d)]
    rhs = [0.0] * d
    for j in range(d):
        A[j][j] = alpha
        for i in range(n):
            rhs[j] += Xs[i][j] * (y[i] - y_mean)
        for k in range(j, d):
            s = sum(Xs[i][j] * Xs[i][k] for i in range(n))
            A[j][k] += s
            if k != j:
                A[k][j] += s
    w = _solve_linear(A, rhs)
    return w, y_mean, means, stds


def predict_ridge(X: list[list[float]], model: tuple[list[float], float, list[float], list[float]]) -> list[float]:
    w, bias, means, stds = model
    d = len(w)
    return [bias + sum(w[j] * ((row[j] - means[j]) / stds[j]) for j in range(d)) for row in X]


def run_surrogate_analysis() -> dict[str, Any]:
    s6_path = PHASE7 / "checkpoints" / "stage6_surrogate_teams.json"
    params_path = PHASE7 / "policy_parameters.json"
    if not s6_path.is_file() or not params_path.is_file():
        raise FileNotFoundError("Phase 7 Stages 1-6 must complete before surrogate analysis.")

    s6 = json.loads(s6_path.read_text(encoding="utf-8"))
    params_doc = json.loads(params_path.read_text(encoding="utf-8"))
    fb = params_doc["frozen_best"]

    adapter = UpdatedEngineAdapter(cache_path=PHASE7 / "phase7_eval_cache.sqlite", verify=False)
    try:
        banks = ensure_phase7_banks(adapter)
        archive = load_player_archive(adapter)
    finally:
        adapter.close()

    train_84 = banks["training"]["configurations"][:84]
    train_seed_base = SEED_MANIFEST["phase7_disjoint_blocks"]["canonical_train_battle_seeds"]["start"]

    # Ensure exact apples-to-apples simulated win rates using frozen_best on archive teams too (672 battles)
    budget = Phase7Budget()
    ev = Phase7Evaluator(workers=10)
    try:
        arch_items = [
            ("canonical", t["team"], cfg, train_seed_base + ci, fb["policy"], fb["params"])
            for t in archive
            for ci, cfg in enumerate(train_84)
        ]
        arch_rows, arch_wall, arch_uncached = ev.evaluate_items(arch_items, budget, "stage6_surrogate_archive")
    finally:
        ev.close()

    all_teams: list[dict[str, Any]] = []
    for ti, t in enumerate(archive):
        sl = arch_rows[ti * 84 : (ti + 1) * 84]
        cm = compute_metrics(sl, train_84)
        all_teams.append({"name": t["name"], "source": "archive", "cost": t["cost"], "team": t["team"], "metrics": cm})

    for et, pt in zip(s6["extra_teams"], s6["eval"]["per_team"]):
        all_teams.append({"name": et["name"], "source": "stage6_extra", "cost": et["cost"], "team": et["team"], "metrics": pt["canonical"]})

    dm = ExactDamageModel.from_updated_data()
    om = CalibratedOpponentModel(dm)
    threat_cache = build_static_threat_cache(dm, om)

    t0 = time.perf_counter()
    feat_rows = [extract_team_features(t["team"], dm, om, threat_cache=threat_cache) for t in all_teams]
    feat_wall = time.perf_counter() - t0

    X = [[f[k] for k in FEATURE_NAMES] for f in feat_rows]
    Xc = [[f[k] for k in COMPACT_FEATURES] for f in feat_rows]
    y_wr = [float(t["metrics"]["win_rate"]) for t in all_teams]
    y_j = [float(t["metrics"]["robust_J"]) for t in all_teams]
    base_preds = [baseline_analytical_score(f) for f in feat_rows]

    def _eval_loocv(Xmat: list[list[float]], alpha_list: tuple[float, ...]) -> tuple[float, list[dict[str, Any]], list[float], list[float]]:
        m_n = len(Xmat)
        grid = []
        best_a = alpha_list[0]
        best_score = -9.0
        best_pw = []
        best_pj = []
        for alpha in alpha_list:
            pw = []
            pj = []
            for i in range(m_n):
                X_tr = [Xmat[k] for k in range(m_n) if k != i]
                y_wr_tr = [y_wr[k] for k in range(m_n) if k != i]
                y_j_tr = [y_j[k] for k in range(m_n) if k != i]
                pw.append(predict_ridge([Xmat[i]], fit_ridge(X_tr, y_wr_tr, alpha))[0])
                pj.append(predict_ridge([Xmat[i]], fit_ridge(X_tr, y_j_tr, alpha))[0])
            rho_wr = spearman_corr(y_wr, pw)
            tau_wr = kendall_tau(y_wr, pw)
            rmse_wr = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_wr, pw)) / m_n)
            mae_wr = sum(abs(a - b) for a, b in zip(y_wr, pw)) / m_n
            grid.append({
                "alpha": alpha,
                "loocv_wr_spearman": round(rho_wr, 4),
                "loocv_wr_kendall": round(tau_wr, 4),
                "loocv_wr_rmse": round(rmse_wr, 4),
                "loocv_wr_mae": round(mae_wr, 4),
                "loocv_wr_top3_hit": round(topk_hit_rate(y_wr, pw, 3), 4),
                "loocv_wr_top5_hit": round(topk_hit_rate(y_wr, pw, 5), 4),
                "loocv_j_spearman": round(spearman_corr(y_j, pj), 4),
            })
            if rho_wr > best_score:
                best_score = rho_wr
                best_a = alpha
                best_pw = pw
                best_pj = pj
        return best_a, grid, best_pw, best_pj

    best_alpha, cv_results, best_loocv_wr, best_loocv_j = _eval_loocv(X, (0.5, 1.0, 2.5, 5.0, 10.0, 20.0))
    best_c_alpha, cv_c_results, best_c_wr, best_c_j = _eval_loocv(Xc, (1.0, 2.5, 5.0, 10.0, 25.0, 50.0))
    n = len(X)

    # 5-fold deterministic CV at best_c_alpha on compact Ridge
    idx = list(range(n))
    random.Random(709001).shuffle(idx)
    folds = [idx[k::5] for k in range(5)]
    k5_preds = [0.0] * n
    for f_idx in folds:
        f_set = set(f_idx)
        X_tr = [Xc[k] for k in range(n) if k not in f_set]
        y_tr = [y_wr[k] for k in range(n) if k not in f_set]
        m = fit_ridge(X_tr, y_tr, best_c_alpha)
        for k in f_idx:
            k5_preds[k] = predict_ridge([Xc[k]], m)[0]

    # Species-deduplicated subset (1 representative per distinct 6-species set)
    seen_sp: set[frozenset[str]] = set()
    uniq_idx: list[int] = []
    for i, t in enumerate(all_teams):
        sp_set = frozenset(m["species"].lower() for m in t["team"])
        if sp_set not in seen_sp:
            seen_sp.add(sp_set)
            uniq_idx.append(i)
    y_u = [y_wr[i] for i in uniq_idx]
    b_u = [base_preds[i] for i in uniq_idx]
    c_u = [best_c_wr[i] for i in uniq_idx]

    # Full-fit feature weights (compact 5-feature Ridge)
    full_model_wr = fit_ridge(Xc, y_wr, best_c_alpha)
    w_full = full_model_wr[0]
    feature_weights = sorted(
        [{"feature": name, "std_weight": round(w, 5)} for name, w in zip(COMPACT_FEATURES, w_full)],
        key=lambda x: abs(x["std_weight"]),
        reverse=True,
    )

    # Benchmark inference latency across 20 teams x 50 repeats (cached static threat + feature + ridge)
    bench_t0 = time.perf_counter()
    for _ in range(50):
        for t in all_teams:
            f = extract_team_features(t["team"], dm, om, threat_cache=threat_cache)
            _ = predict_ridge([[f[k] for k in COMPACT_FEATURES]], full_model_wr)
    bench_wall = time.perf_counter() - bench_t0
    teams_per_sec = round((20 * 50) / max(1e-6, bench_wall), 1)
    ms_per_team = round(1000.0 / max(1.0, teams_per_sec), 3)

    team_rows = []
    for i, t in enumerate(all_teams):
        team_rows.append({
            "name": t["name"],
            "source": t["source"],
            "cost": t["cost"],
            "actual_win_rate": round(y_wr[i], 5),
            "actual_J": round(y_j[i], 5),
            "compact_loocv_pred_wr": round(best_c_wr[i], 5),
            "full14_loocv_pred_wr": round(best_loocv_wr[i], 5),
            "baseline_score": round(base_preds[i], 5),
        })
    team_rows.sort(key=lambda r: r["actual_win_rate"], reverse=True)

    out = {
        "engine_hash": UPDATED_ENGINE_HASH,
        "policy_used": fb,
        "teams_count": n,
        "unique_species_rosters_count": len(uniq_idx),
        "feature_names": list(FEATURE_NAMES),
        "compact_features": list(COMPACT_FEATURES),
        "baseline_analytical_metrics": {
            "wr_spearman": round(spearman_corr(y_wr, base_preds), 4),
            "wr_kendall": round(kendall_tau(y_wr, base_preds), 4),
            "wr_top3_hit": round(topk_hit_rate(y_wr, base_preds, 3), 4),
            "wr_top5_hit": round(topk_hit_rate(y_wr, base_preds, 5), 4),
            "j_spearman": round(spearman_corr(y_j, base_preds), 4),
            "dedup_wr_spearman": round(spearman_corr(y_u, b_u), 4),
        },
        "compact_ridge_best_alpha": best_c_alpha,
        "compact_ridge_loocv_metrics": next(r for r in cv_c_results if r["alpha"] == best_c_alpha),
        "compact_ridge_5fold_metrics": {
            "wr_spearman": round(spearman_corr(y_wr, k5_preds), 4),
            "wr_kendall": round(kendall_tau(y_wr, k5_preds), 4),
            "wr_top3_hit": round(topk_hit_rate(y_wr, k5_preds, 3), 4),
            "wr_top5_hit": round(topk_hit_rate(y_wr, k5_preds, 5), 4),
            "dedup_wr_spearman": round(spearman_corr(y_u, c_u), 4),
        },
        "full14_ridge_best_alpha": best_alpha,
        "full14_ridge_loocv_metrics": next(r for r in cv_results if r["alpha"] == best_alpha),
        "compact_alpha_grid": cv_c_results,
        "alpha_grid": cv_results,
        "standardized_feature_weights": feature_weights,
        "throughput": {
            "cold_20_teams_seconds": round(feat_wall, 4),
            "warm_teams_per_second": teams_per_sec,
            "warm_ms_per_team": ms_per_team,
            "archive_eval_uncached": arch_uncached,
            "archive_eval_wall_seconds": round(arch_wall, 3),
        },
        "teams": team_rows,
        "budget_used": budget.used,
    }
    json_atomic(PHASE7 / "surrogate_analysis.json", out)
    return out


if __name__ == "__main__":
    res = run_surrogate_analysis()
    print(json.dumps({
        "teams": res["teams_count"],
        "unique_rosters": res["unique_species_rosters_count"],
        "baseline": res["baseline_analytical_metrics"],
        "compact_ridge_loocv": res["compact_ridge_loocv_metrics"],
        "compact_ridge_5fold": res["compact_ridge_5fold_metrics"],
        "full14_ridge_loocv": res["full14_ridge_loocv_metrics"],
        "throughput": res["throughput"],
        "budget_used": res["budget_used"],
    }, indent=2))
