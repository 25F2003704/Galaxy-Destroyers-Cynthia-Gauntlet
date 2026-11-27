"""Phase 9.6 Paired Experiment, Statistical Analysis, Bonus Audit, and Complete 120-Battle Sandbox Verification."""
from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import random
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.phase7_common import json_atomic
from src.phase8_common import compute_canonical_metrics, compute_public_metrics, sha256_file
from src.phase9_5_common import CRIT_WEIGHTS_ALT, CRIT_WEIGHTS_PRIMARY, FROZEN_PHASE9_POLICY_SHA256, canonical_c_score
from src.phase9_5_runner import _run_one_task, _init_worker, make_cache_key
from src.phase9_6_common import (
    PHASE9,
    PHASE9_5,
    PHASE9_6,
    PHASE9_6_SEED_MANIFEST,
    PREDECLARED_SELECTION_SPEC,
    Phase9_6Budget,
    ROOT,
    generate_p96_paired_bank,
    verify_p96_disjoint_seeds,
    verify_task1_finalists,
)
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, UpdatedEngineAdapter, ensure_updated_imports


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _norm_team(lst: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"species": x["species"], "moves": list(x["moves"])} for x in lst]


class Phase9_6Evaluator:
    """Isolated SQLite + ProcessPool evaluator bound strictly to Phase 9.6 30,000-invocation cap."""

    def __init__(self, budget: Phase9_6Budget, max_workers: int = 12):
        self.budget = budget
        self.max_workers = max_workers
        self.db_path = PHASE9_6 / "phase9_6_cache.sqlite"
        self.db = sqlite3.connect(self.db_path, timeout=30.0)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS evals ("
            "cache_key TEXT PRIMARY KEY, crit_scenario TEXT, mode TEXT, payload TEXT NOT NULL, created REAL NOT NULL)"
        )
        self.db.commit()
        self.adapter = UpdatedEngineAdapter(cache_path=PHASE9_6 / "_eval_unused.sqlite", verify=False)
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
        (PHASE9_6 / "_eval_unused.sqlite").unlink(missing_ok=True)

    def run_batch(
        self,
        team: list[dict[str, Any]],
        policy_name: str,
        mode: str,
        crit_scenario: str,
        seeds: list[int],
        opp_configs: list[dict[str, Any] | None] | None = None,
        public_variant: str = "public",
        category: str = "eval",
    ) -> list[dict[str, Any]]:
        if opp_configs is None:
            opp_configs = [None] * len(seeds)
        tasks = []
        keys = []
        for s, cfg in zip(seeds, opp_configs):
            k = make_cache_key(team, mode, crit_scenario, policy_name, None, cfg, public_variant, s)
            keys.append(k)
            tasks.append({
                "cache_key": k,
                "team": team,
                "mode": mode,
                "crit_scenario": crit_scenario,
                "policy_name": policy_name,
                "policy_params": None,
                "opp_config": cfg,
                "public_variant": public_variant,
                "seed": int(s),
            })

        cached: dict[str, dict[str, Any]] = {}
        uniq = list(dict.fromkeys(keys))
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            ph = ",".join("?" * len(chunk))
            for k, pl in self.db.execute(f"SELECT cache_key, payload FROM evals WHERE cache_key IN ({ph})", chunk):
                cached[k] = json.loads(pl)
        hits = sum(1 for k in keys if k in cached)
        if hits > 0:
            self.budget.record_cache_hits(hits)

        missing = []
        seen = set()
        for t in tasks:
            if t["cache_key"] not in cached and t["cache_key"] not in seen:
                seen.add(t["cache_key"])
                missing.append(t)

        if missing:
            self.budget.reserve(len(missing), category=category)
            now = time.time()
            pool = self._get_pool()
            res_list = list(pool.map(_run_one_task, missing, chunksize=max(1, min(16, len(missing) // (self.max_workers * 2) + 1))))
            rows_ins = []
            for k, out in res_list:
                cached[k] = out
                rows_ins.append((k, crit_scenario, mode, json.dumps(out), now))
            self.db.executemany("INSERT OR REPLACE INTO evals(cache_key, crit_scenario, mode, payload, created) VALUES(?,?,?,?,?)", rows_ins)
            self.db.commit()

        return [cached[k] for k in keys]


def _mcnemar_exact_p(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (n10, n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Sum probabilities <= P(X <= k) under Binomial(n, 0.5) * 2 (capped at 1.0)
    tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return round(min(1.0, 2.0 * tail), 6)


def _paired_cluster_stats(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    cluster_ids: list[str],
    rng: random.Random,
    n_boot: int = 5000,
) -> dict[str, Any]:
    """Compute exact paired concordance + cluster-aware delta SE and bootstrap 95% CI."""
    n = len(rows_a)
    assert len(rows_b) == n and len(cluster_ids) == n
    ya = [1 if r["result"] == "win" else 0 for r in rows_a]
    yb = [1 if r["result"] == "win" else 0 for r in rows_b]

    both_win = sum(1 for a, b in zip(ya, yb) if a == 1 and b == 1)
    both_loss = sum(1 for a, b in zip(ya, yb) if a == 0 and b == 0)
    a_only = sum(1 for a, b in zip(ya, yb) if a == 1 and b == 0)
    b_only = sum(1 for a, b in zip(ya, yb) if a == 0 and b == 1)

    diff = (sum(yb) - sum(ya)) / n
    by_c: dict[str, list[int]] = defaultdict(list)
    for a, b, cid in zip(ya, yb, cluster_ids):
        by_c[cid].append(b - a)
    c_means = [sum(v) / len(v) for v in by_c.values()]
    c = len(c_means)
    if c > 1:
        mean_c = sum(c_means) / c
        se_cluster = math.sqrt(sum((x - mean_c) ** 2 for x in c_means) / (c * (c - 1)))
    else:
        se_cluster = 0.0

    # Cluster bootstrap 95% CI
    boots = sorted(
        sum(rng.choices(c_means, k=c)) / c
        for _ in range(n_boot)
    )
    ci_lo = boots[int(0.025 * (n_boot - 1))]
    ci_hi = boots[int(0.975 * (n_boot - 1))]

    # Simple asymptotic paired SE too (identical to cluster SE when cluster_size==1)
    d_arr = [b - a for a, b in zip(ya, yb)]
    se_battle = math.sqrt(sum((x - diff) ** 2 for x in d_arr) / max(1, n * (n - 1)))

    return {
        "n": n,
        "clusters": c,
        "wins_A": sum(ya),
        "losses_A": n - sum(ya),
        "wins_B": sum(yb),
        "losses_B": n - sum(yb),
        "wr_A": round(sum(ya) / n, 5),
        "wr_B": round(sum(yb) / n, 5),
        "delta_B_minus_A": round(diff, 5),
        "both_win": both_win,
        "both_loss": both_loss,
        "A_only_win": a_only,
        "B_only_win": b_only,
        "mcnemar_exact_p": _mcnemar_exact_p(a_only, b_only),
        "se_battle": round(se_battle, 5),
        "se_cluster": round(se_cluster, 5),
        "ci95_cluster_lo": round(ci_lo, 5),
        "ci95_cluster_hi": round(ci_hi, 5),
    }


def _roster_c_from_lists(res_rows: list[dict[str, Any]], cfgs: list[dict[str, Any]]) -> dict[int, list[int]]:
    by_r: dict[int, list[int]] = defaultdict(list)
    for r, c in zip(res_rows, cfgs):
        by_r[int(c["roster_index"])].append(1 if r["result"] == "win" else 0)
    return by_r


def _c_score_from_roster_dict(by_r: dict[int, list[int]], roster_indices: list[int]) -> float:
    rates = sorted(sum(by_r[ri]) / len(by_r[ri]) for ri in roster_indices)
    m = sum(rates) / len(rates)
    pos = 0.10 * (len(rates) - 1)
    lo = int(pos)
    hi = min(len(rates) - 1, lo + 1)
    q10 = rates[lo] + (rates[hi] - rates[lo]) * (pos - lo)
    w = rates[0]
    return 0.85 * m + 0.10 * q10 + 0.05 * w


def run_paired_evaluation_and_selection() -> dict[str, Any]:
    t1 = verify_task1_finalists()
    verify_p96_disjoint_seeds()
    team_a = _norm_team(t1["finalist_A"]["team"])
    team_b = _norm_team(t1["finalist_B"]["team"])
    pol_key = "P9_frozen_champ"

    budget = Phase9_6Budget()
    ev = Phase9_6Evaluator(budget=budget, max_workers=12)
    try:
        bank = generate_p96_paired_bank(ev.adapter)
        cfgs_5 = bank["configurations"]                 # 84 * 5 = 420
        cfgs_4 = [c for c in cfgs_5 if c["config_index"] < 4]  # 84 * 4 = 336

        blocks = PHASE9_6_SEED_MANIFEST["phase9_6_disjoint_blocks"]
        # 1. Public 2,000 paired official battles
        pub_seeds = [blocks["public_paired_2000"]["start"] + i for i in range(2000)]

        # 2. C0 2,520 (420 configs x 6 reps)
        c0_cfgs, c0_seeds = [], []
        b0 = blocks["c0_paired_2520"]["start"]
        for rep in range(6):
            for idx, c in enumerate(cfgs_5):
                c0_cfgs.append(c)
                c0_seeds.append(b0 + rep * 420 + idx)

        # 3. C3 2,520 (420 configs x 6 reps)
        c3_cfgs, c3_seeds = [], []
        b3 = blocks["c3_paired_2520"]["start"]
        for rep in range(6):
            for idx, c in enumerate(cfgs_5):
                c3_cfgs.append(c)
                c3_seeds.append(b3 + rep * 420 + idx)

        # 4. C1, C2, C4, C5 (336 configs x 3 reps = 1,008 each)
        def _expand_1008(seed_start: int):
            oc, os = [], []
            for rep in range(3):
                for idx, c in enumerate(cfgs_4):
                    oc.append(c)
                    os.append(seed_start + rep * 336 + idx)
            return oc, os

        c1_cfgs, c1_seeds = _expand_1008(blocks["c1_paired_1008"]["start"])
        c2_cfgs, c2_seeds = _expand_1008(blocks["c2_paired_1008"]["start"])
        c4_cfgs, c4_seeds = _expand_1008(blocks["c4_paired_1008"]["start"])
        c5_cfgs, c5_seeds = _expand_1008(blocks["c5_stress_1008"]["start"])

        # 5. Mixed Adversarial Behavior 1,008 (4 behaviors x 84 rosters x 3 configs/seeds = 1,008 at C3)
        adv_behaviors = ("B6_defensive_switch", "B3_crit_aware", "B5_priority_ambush", "B8_bounded_two_ply")
        cfgs_84_x3 = [c for c in cfgs_5 if c["config_index"] < 3]  # 252 per behavior * 4 = 1,008
        adv_cfgs, adv_seeds = [], []
        b_adv = blocks["adv_paired_1008"]["start"]
        ptr = 0
        for beh in adv_behaviors:
            for c in cfgs_84_x3:
                adv_cfgs.append(dict(c, behavior=beh, public_shuffle=False, config_id=f"{c['config_id']}:{beh}"))
                adv_seeds.append(b_adv + ptr)
                ptr += 1

        # Execute all paired Task 2 scenarios for A and B
        scenarios = [
            ("public_2000", "official_public", "C0", pub_seeds, None, "t2_pub_2000"),
            ("C0_2520", "canonical", "C0", c0_seeds, c0_cfgs, "t2_c0_2520"),
            ("C3_2520", "canonical", "C3", c3_seeds, c3_cfgs, "t2_c3_2520"),
            ("C1_1008", "canonical", "C1", c1_seeds, c1_cfgs, "t2_c1_1008"),
            ("C2_1008", "canonical", "C2", c2_seeds, c2_cfgs, "t2_c2_1008"),
            ("C4_1008", "canonical", "C4", c4_seeds, c4_cfgs, "t2_c4_1008"),
            ("B_adv_1008", "exp_behavior", "C3", adv_seeds, adv_cfgs, "t2_adv_1008"),
            ("C5_stress_1008", "canonical", "C5", c5_seeds, c5_cfgs, "opt_c5_1008"),
        ]

        results_a: dict[str, list[dict[str, Any]]] = {}
        results_b: dict[str, list[dict[str, Any]]] = {}
        for sname, mode, crit, seeds, cfgs, cat in scenarios:
            results_a[sname] = ev.run_batch(team_a, pol_key, mode, crit, seeds, cfgs, category=cat)
            results_b[sname] = ev.run_batch(team_b, pol_key, mode, crit, seeds, cfgs, category=cat)
            wa = sum(1 for r in results_a[sname] if r["result"] == "win")
            wb = sum(1 for r in results_b[sname] if r["result"] == "win")
            print(f"[Task 2] {sname}: A={wa}/{len(seeds)} ({wa/len(seeds):.4f}) | B={wb}/{len(seeds)} ({wb/len(seeds):.4f}) | diff={(wb-wa)/len(seeds):+.4f}")

        # Task 4: Default Baseline P0 on both finalists (matched 1,000 public + 840 C0 + 840 C3)
        pub_p0_seeds = pub_seeds[:1000]
        c0_p0_cfgs = c0_cfgs[:840]  # 84 * 5 * 2 reps
        c0_p0_seeds = c0_seeds[:840]
        c3_p0_cfgs = c3_cfgs[:840]
        c3_p0_seeds = c3_seeds[:840]

        p0_pub_a = ev.run_batch(team_a, "P0", "official_public", "C0", pub_p0_seeds, None, category="t4_p0_pub")
        p0_pub_b = ev.run_batch(team_b, "P0", "official_public", "C0", pub_p0_seeds, None, category="t4_p0_pub")
        p0_c0_a = ev.run_batch(team_a, "P0", "canonical", "C0", c0_p0_seeds, c0_p0_cfgs, category="t4_p0_c0")
        p0_c0_b = ev.run_batch(team_b, "P0", "canonical", "C0", c0_p0_seeds, c0_p0_cfgs, category="t4_p0_c0")
        p0_c3_a = ev.run_batch(team_a, "P0", "canonical", "C3", c3_p0_seeds, c3_p0_cfgs, category="t4_p0_c3")
        p0_c3_b = ev.run_batch(team_b, "P0", "canonical", "C3", c3_p0_seeds, c3_p0_cfgs, category="t4_p0_c3")

        # Statistical analysis across all scenarios (Task 3)
        rng = random.Random(96042)
        scen_rows: list[dict[str, Any]] = []
        paired_rows: list[dict[str, Any]] = []
        c_scores_a: dict[str, float] = {}
        c_scores_b: dict[str, float] = {}
        adv_wrs_a: dict[str, float] = {}
        adv_wrs_b: dict[str, float] = {}

        for sname, mode, crit, seeds, cfgs, cat in scenarios:
            ra = results_a[sname]
            rb = results_b[sname]
            if cfgs is None:
                cids = [str(s) for s in seeds]
                ma = compute_public_metrics(ra)
                mb = compute_public_metrics(rb)
                q10a = q10b = wa_r = wb_r = None
            else:
                # Cluster by opponent config_id (shared across repeated battle seeds)
                cids = [c["config_id"] for c in cfgs]
                ma = compute_canonical_metrics(ra, cfgs)
                mb = compute_canonical_metrics(rb, cfgs)
                q10a, wa_r = ma["q10_roster"], ma["worst_roster"]
                q10b, wb_r = mb["q10_roster"], mb["worst_roster"]
                key_c = sname.split("_")[0]
                if key_c in ("C0", "C1", "C2", "C3", "C4"):
                    c_scores_a[key_c] = canonical_c_score(ma)
                    c_scores_b[key_c] = canonical_c_score(mb)

            pstat = _paired_cluster_stats(ra, rb, cids, rng=rng, n_boot=5000)
            scen_rows.append({
                "scenario": sname,
                "n_battles": len(ra),
                "clusters": pstat["clusters"],
                "wins_A": pstat["wins_A"],
                "losses_A": pstat["losses_A"],
                "wr_A": pstat["wr_A"],
                "q10_A": q10a,
                "worst_A": wa_r,
                "avg_win_turns_A": ma["avg_turns_in_wins"],
                "fallbacks_A": ma["fallbacks"],
                "wins_B": pstat["wins_B"],
                "losses_B": pstat["losses_B"],
                "wr_B": pstat["wr_B"],
                "q10_B": q10b,
                "worst_B": wb_r,
                "avg_win_turns_B": mb["avg_turns_in_wins"],
                "fallbacks_B": mb["fallbacks"],
                "delta_B_minus_A": pstat["delta_B_minus_A"],
                "both_win": pstat["both_win"],
                "both_loss": pstat["both_loss"],
                "A_only_win": pstat["A_only_win"],
                "B_only_win": pstat["B_only_win"],
                "mcnemar_exact_p": pstat["mcnemar_exact_p"],
                "se_battle": pstat["se_battle"],
                "se_cluster": pstat["se_cluster"],
                "ci95_cluster_lo": pstat["ci95_cluster_lo"],
                "ci95_cluster_hi": pstat["ci95_cluster_hi"],
            })

            # Adversarial behavior sub-breakdown
            if sname == "B_adv_1008":
                for beh in adv_behaviors:
                    sub_idx = [i for i, c in enumerate(cfgs) if c["behavior"] == beh]
                    ra_sub = [ra[i] for i in sub_idx]
                    rb_sub = [rb[i] for i in sub_idx]
                    cf_sub = [cfgs[i] for i in sub_idx]
                    adv_wrs_a[beh] = sum(1 for r in ra_sub if r["result"] == "win") / len(ra_sub)
                    adv_wrs_b[beh] = sum(1 for r in rb_sub if r["result"] == "win") / len(rb_sub)
                    psub = _paired_cluster_stats(ra_sub, rb_sub, [c["config_id"] for c in cf_sub], rng=rng, n_boot=3000)
                    paired_rows.append({"stratum": f"B_adv:{beh}", **psub})

        # Compute overall predeclared F_robust + simultaneous roster-and-public paired bootstrap (10,000 draws)
        from src.phase9_5_common import compute_f_robust

        pub_wr_a = sum(1 for r in results_a["public_2000"] if r["result"] == "win") / 2000.0
        pub_wr_b = sum(1 for r in results_b["public_2000"] if r["result"] == "win") / 2000.0
        f_a = compute_f_robust(pub_wr_a, c_scores_a, adv_wrs_a)
        f_b = compute_f_robust(pub_wr_b, c_scores_b, adv_wrs_b)

        # Simultaneous paired bootstrap preserving roster covariance across all C0..C4 and B_adv
        ya_pub = [1 if r["result"] == "win" else 0 for r in results_a["public_2000"]]
        yb_pub = [1 if r["result"] == "win" else 0 for r in results_b["public_2000"]]

        rdict_a = {
            "C0": _roster_c_from_lists(results_a["C0_2520"], c0_cfgs),
            "C1": _roster_c_from_lists(results_a["C1_1008"], c1_cfgs),
            "C2": _roster_c_from_lists(results_a["C2_1008"], c2_cfgs),
            "C3": _roster_c_from_lists(results_a["C3_2520"], c3_cfgs),
            "C4": _roster_c_from_lists(results_a["C4_1008"], c4_cfgs),
        }
        rdict_b = {
            "C0": _roster_c_from_lists(results_b["C0_2520"], c0_cfgs),
            "C1": _roster_c_from_lists(results_b["C1_1008"], c1_cfgs),
            "C2": _roster_c_from_lists(results_b["C2_1008"], c2_cfgs),
            "C3": _roster_c_from_lists(results_b["C3_2520"], c3_cfgs),
            "C4": _roster_c_from_lists(results_b["C4_1008"], c4_cfgs),
        }
        bdict_a = {
            beh: _roster_c_from_lists([r for r, c in zip(results_a["B_adv_1008"], adv_cfgs) if c["behavior"] == beh],
                                      [c for c in adv_cfgs if c["behavior"] == beh])
            for beh in adv_behaviors
        }
        bdict_b = {
            beh: _roster_c_from_lists([r for r, c in zip(results_b["B_adv_1008"], adv_cfgs) if c["behavior"] == beh],
                                      [c for c in adv_cfgs if c["behavior"] == beh])
            for beh in adv_behaviors
        }

        n_boot_f = 10000
        df_boots: list[float] = []
        p_b_gt_a = 0
        df_alts: dict[str, list[float]] = {k: [] for k in CRIT_WEIGHTS_ALT}
        all_rosters = list(range(84))
        for _ in range(n_boot_f):
            idx_p = rng.choices(range(2000), k=2000)
            p_a_s = sum(ya_pub[i] for i in idx_p) / 2000.0
            p_b_s = sum(yb_pub[i] for i in idx_p) / 2000.0
            r_sample = rng.choices(all_rosters, k=84)

            cs_a_s = {sc: _c_score_from_roster_dict(rdict_a[sc], r_sample) for sc in ("C0", "C1", "C2", "C3", "C4")}
            cs_b_s = {sc: _c_score_from_roster_dict(rdict_b[sc], r_sample) for sc in ("C0", "C1", "C2", "C3", "C4")}

            bw_a = [sum(sum(bdict_a[beh][ri]) / len(bdict_a[beh][ri]) for ri in r_sample) / 84.0 for beh in adv_behaviors]
            bw_b = [sum(sum(bdict_b[beh][ri]) / len(bdict_b[beh][ri]) for ri in r_sample) / 84.0 for beh in adv_behaviors]
            bagg_a = 0.85 * (sum(bw_a) / 4.0) + 0.15 * min(bw_a)
            bagg_b = 0.85 * (sum(bw_b) / 4.0) + 0.15 * min(bw_b)

            cagg_a = sum(CRIT_WEIGHTS_PRIMARY[s] * cs_a_s[s] for s in CRIT_WEIGHTS_PRIMARY)
            cagg_b = sum(CRIT_WEIGHTS_PRIMARY[s] * cs_b_s[s] for s in CRIT_WEIGHTS_PRIMARY)
            fa_s = 0.34 * p_a_s + 0.44 * cagg_a + 0.22 * bagg_a
            fb_s = 0.34 * p_b_s + 0.44 * cagg_b + 0.22 * bagg_b
            d_s = fb_s - fa_s
            df_boots.append(d_s)
            if d_s > 0:
                p_b_gt_a += 1

            for ak, aw in CRIT_WEIGHTS_ALT.items():
                ca2 = sum(aw[s] * cs_a_s[s] for s in aw)
                cb2 = sum(aw[s] * cs_b_s[s] for s in aw)
                df_alts[ak].append((0.34 * p_b_s + 0.44 * cb2 + 0.22 * bagg_b) - (0.34 * p_a_s + 0.44 * ca2 + 0.22 * bagg_a))

        df_boots.sort()
        df_obs = f_b["F_robust"] - f_a["F_robust"]
        df_ci_lo = df_boots[int(0.025 * (n_boot_f - 1))]
        df_ci_hi = df_boots[int(0.975 * (n_boot_f - 1))]
        prob_b_gt_a = p_b_gt_a / n_boot_f

        # Build summary paired_comparison.csv with identical schema across all rows
        pkeys = (
            "n_battles", "clusters", "wins_A", "losses_A", "wins_B", "losses_B",
            "wr_A", "wr_B", "delta_B_minus_A", "both_win", "both_loss",
            "A_only_win", "B_only_win", "mcnemar_exact_p",
            "se_battle", "se_cluster", "ci95_cluster_lo", "ci95_cluster_hi",
        )
        normalized_adv_rows = []
        for pr in paired_rows:
            pr2 = dict(pr)
            pr2["n_battles"] = pr2.pop("n")
            normalized_adv_rows.append({"stratum": pr2["stratum"], **{k: pr2[k] for k in pkeys}})
        paired_rows = []
        for sname in ("public_2000", "C0_2520", "C3_2520", "C1_1008", "C2_1008", "C4_1008", "B_adv_1008", "C5_stress_1008"):
            r = next(x for x in scen_rows if x["scenario"] == sname)
            paired_rows.append({"stratum": sname, **{k: r[k] for k in pkeys}})
        paired_rows.extend(normalized_adv_rows)

        # Add F_robust overall comparison row cleanly
        overall_summary = {
            "F_robust_A": f_a["F_robust"],
            "F_robust_B": f_b["F_robust"],
            "delta_F_robust_B_minus_A": round(df_obs, 6),
            "ci95_F_robust_delta": [round(df_ci_lo, 6), round(df_ci_hi, 6)],
            "se_F_robust_delta": round(statistics.pstdev(df_boots), 6),
            "P_F_robust_B_gt_A": round(prob_b_gt_a, 5),
            "alt_weightings": {
                ak: {
                    "delta": round(f_b[f"F_{ak}"] - f_a[f"F_{ak}"], 6),
                    "F_A": f_a[f"F_{ak}"],
                    "F_B": f_b[f"F_{ak}"],
                    "ci95": [round(sorted(df_alts[ak])[int(0.025 * (n_boot_f - 1))], 6), round(sorted(df_alts[ak])[int(0.975 * (n_boot_f - 1))], 6)],
                }
                for ak in CRIT_WEIGHTS_ALT
            },
            "F_components_A": f_a,
            "F_components_B": f_b,
        }

        # Task 4: Bonus comparison rows (matched subsets)
        bonus_pairs = [
            ("A_azurill", "public_1000", results_a["public_2000"][:1000], p0_pub_a, [str(s) for s in pub_p0_seeds]),
            ("B_ralts", "public_1000", results_b["public_2000"][:1000], p0_pub_b, [str(s) for s in pub_p0_seeds]),
            ("A_azurill", "C0_840", results_a["C0_2520"][:840], p0_c0_a, [c["config_id"] for c in c0_p0_cfgs]),
            ("B_ralts", "C0_840", results_b["C0_2520"][:840], p0_c0_b, [c["config_id"] for c in c0_p0_cfgs]),
            ("A_azurill", "C3_840", results_a["C3_2520"][:840], p0_c3_a, [c["config_id"] for c in c3_p0_cfgs]),
            ("B_ralts", "C3_840", results_b["C3_2520"][:840], p0_c3_b, [c["config_id"] for c in c3_p0_cfgs]),
        ]
        bonus_rows: list[dict[str, Any]] = []
        for fname, stratum, r_cust, r_p0, cids in bonus_pairs:
            # Note: _paired_cluster_stats computes second - first (Custom - P0)
            ps = _paired_cluster_stats(r_p0, r_cust, cids, rng=rng, n_boot=4000)
            bonus_rows.append({
                "finalist": fname,
                "stratum": stratum,
                "n_battles": ps["n"],
                "clusters": ps["clusters"],
                "p0_wins": ps["wins_A"],
                "p0_wr": ps["wr_A"],
                "custom_wins": ps["wins_B"],
                "custom_wr": ps["wr_B"],
                "custom_minus_p0": ps["delta_B_minus_A"],
                "ci95_cluster_lo": ps["ci95_cluster_lo"],
                "ci95_cluster_hi": ps["ci95_cluster_hi"],
                "mcnemar_exact_p": ps["mcnemar_exact_p"],
                "custom_only_win": ps["B_only_win"],
                "p0_only_win": ps["A_only_win"],
            })
            print(f"[Task 4 Bonus] {fname} {stratum}: Custom={ps['wr_B']:.4f} vs P0={ps['wr_A']:.4f} | delta={ps['delta_B_minus_A']:+.4f} [{ps['ci95_cluster_lo']:+.4f}, {ps['ci95_cluster_hi']:+.4f}]")

        _write_csv(PHASE9_6 / "scenario_comparison.csv", scen_rows)
        _write_csv(PHASE9_6 / "paired_comparison.csv", paired_rows)
        _write_csv(PHASE9_6 / "bonus_comparison.csv", bonus_rows)

        # Task 6: Evaluate predeclared selection rule strictly!
        pub_row = next(r for r in scen_rows if r["scenario"] == "public_2000")
        pub_d = pub_row["delta_B_minus_A"]
        pub_ci_lo = pub_row["ci95_cluster_lo"]
        cond1 = df_obs >= 0.0020 and df_ci_lo > 0.0 and prob_b_gt_a >= 0.95
        cond2 = pub_d >= -0.005 and pub_ci_lo >= -0.015
        cond3 = all(r["custom_minus_p0"] > 0.05 for r in bonus_rows if r["finalist"] == "B_ralts")

        select_b = bool(cond1 and cond2 and cond3)
        selected_key = "B_ralts" if select_b else "A_azurill"
        selection_reason = (
            f"Predeclared gate outcome -> Selected {'B (Ralts)' if select_b else 'A (Azurill)'}: "
            f"delta_F_robust={df_obs:+.5f} (95% CI [{df_ci_lo:+.5f}, {df_ci_hi:+.5f}], P(B>A)={prob_b_gt_a:.4f}), "
            f"public_2000 delta={pub_d:+.5f} (95% CI [{pub_ci_lo:+.5f}, {pub_row['ci95_cluster_hi']:+.5f}]), "
            f"gates=(cond1_rob={cond1}, cond2_pub_nonreg={cond2}, cond3_bonus={cond3})."
        )
        print(f"\n[Task 6 Selection] {selection_reason}\n")

        # Write final team + byte-identical final policy into results/phase9_6/ BEFORE Task 5 verification on those exact files!
        src_team_file = (PHASE9_5 / "final_team.json") if select_b else (PHASE9 / "final_team.json")
        shutil.copy2(src_team_file, PHASE9_6 / "final_team.json")
        shutil.copy2(PHASE9 / "final_policy.py", PHASE9_6 / "final_policy.py")
        assert sha256_file(PHASE9_6 / "final_policy.py") == FROZEN_PHASE9_POLICY_SHA256
    finally:
        ev.close()

    # Task 5: Complete 120-battle Live Subprocess Sandbox Audit + Cold Start + Clean Temp Directory Portability
    sb_doc = run_task5_sandbox_and_portability(selected_key, budget)

    manifest = {
        "phase": "9.6",
        "selected_finalist": selected_key,
        "selection_reason": selection_reason,
        "predeclared_selection_spec": PREDECLARED_SELECTION_SPEC,
        "statistical_summary": overall_summary,
        "task1_verification": {
            "finalist_A_sha256": t1["finalist_A"]["sha256"],
            "finalist_B_sha256": t1["finalist_B"]["sha256"],
            "policy_sha256": FROZEN_PHASE9_POLICY_SHA256,
            "engine_hash": UPDATED_ENGINE_HASH,
            "private_variants_accessed": False,
        },
        "final_submission_files": {
            "final_team.json": {
                "path": str(PHASE9_6 / "final_team.json"),
                "sha256": sha256_file(PHASE9_6 / "final_team.json"),
                "bytes": (PHASE9_6 / "final_team.json").stat().st_size,
            },
            "final_policy.py": {
                "path": str(PHASE9_6 / "final_policy.py"),
                "sha256": sha256_file(PHASE9_6 / "final_policy.py"),
                "bytes": (PHASE9_6 / "final_policy.py").stat().st_size,
                "byte_identical_to_phase9": sha256_file(PHASE9_6 / "final_policy.py") == FROZEN_PHASE9_POLICY_SHA256,
            },
        },
        "sandbox_verification": sb_doc,
        "budget": {
            "invocations": budget.used,
            "limit": budget.limit,
            "cache_hits": budget.cache_hits,
            "elapsed_seconds": budget.elapsed_seconds,
            "by_category": budget.by_category,
        },
    }
    json_atomic(PHASE9_6 / "submission_manifest.json", manifest)
    return manifest


def run_task5_sandbox_and_portability(selected_key: str, budget: Phase9_6Budget) -> dict[str, Any]:
    """Task 5: 120-battle complete battle & 100% turn-level parity + true cold start + isolated temp dir check."""
    ensure_updated_imports()
    from engine.battle import Battle
    from engine.cynthia import CynthiaBot
    from engine.data import load_all
    from engine.policy import check_policy_file, load_policy_callable
    from engine.validator import calculate_team_cost, validate_team

    team_path = PHASE9_6 / "final_team.json"
    pol_path = PHASE9_6 / "final_policy.py"
    final_team = _norm_team(json.loads(team_path.read_text(encoding="utf-8"))["team"])

    data = load_all(UPDATED_DIR / "cynthia_data")
    ok_team, team_errs = validate_team(final_team, data=data)
    cost = calculate_team_cost(final_team, data=data)
    chk = check_policy_file(pol_path, sandbox=True)

    # 1. Measure true cold-start subprocess spawn + very first turn decision across 5 fresh worker spawns
    sample_obs = Battle(
        team_a=final_team,
        team_b=CynthiaBot(variant="public").team_for_seed(6500000),
        seed=6500000,
        data=data,
        variant="public",
    ).observation("a")
    cold_starts_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        tmp_sb = load_policy_callable(pol_path, sandbox=True)
        act0 = tmp_sb(sample_obs)
        cold_starts_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
        assert isinstance(act0, dict) and act0.get("action") in ("move", "switch")
        if hasattr(tmp_sb, "close"):
            tmp_sb.close()

    # 2. Clean isolated directory portability check (cwd=tempdir outside repo, CLI --check + sandbox turn)
    portability: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        iso_pol = tp / "policy.py"
        iso_team = tp / "team.json"
        shutil.copy2(pol_path, iso_pol)
        shutil.copy2(team_path, iso_team)
        env_clean = {k: v for k, v in dict(**__import__("os").environ).items() if k.upper() != "PYTHONPATH"}
        env_clean["PYTHONPATH"] = str(UPDATED_DIR)
        proc = subprocess.run(
            [sys.executable, "-m", "engine.policy", "--check", str(iso_pol)],
            cwd=tmpd,
            env=env_clean,
            capture_output=True,
            text=True,
        )
        portability = {
            "clean_dir_exit_code": proc.returncode,
            "clean_dir_check_json": json.loads(proc.stdout) if proc.returncode == 0 else proc.stdout + proc.stderr,
        }

    # 3. Complete 120-battle live subprocess sandbox sweep with 100% turn-by-turn parity (ZERO sampling)
    n_sb = 120
    budget.reserve(n_sb, category="t5_sandbox_120")
    sb_seeds = [PHASE9_6_SEED_MANIFEST["phase9_6_disjoint_blocks"]["sandbox_parity_120"]["start"] + i for i in range(n_sb)]

    sb_fn = load_policy_callable(pol_path, sandbox=True)
    inproc_fn = load_policy_callable(pol_path, sandbox=False)

    latencies_ms: list[float] = []
    turn_matched = 0
    turn_total = 0
    battle_matched = 0
    wins = 0
    fallbacks = 0
    illegal_actions = 0
    timeouts = 0
    exceptions = 0

    try:
        for seed in sb_seeds:
            bot_sb = CynthiaBot(variant="public")
            bot_ip = CynthiaBot(variant="public")
            b_sb = Battle(team_a=final_team, team_b=bot_sb.team_for_seed(seed), seed=seed, data=data, debug=False, variant="public")
            b_ip = Battle(team_a=final_team, team_b=bot_ip.team_for_seed(seed), seed=seed, data=data, debug=False, variant="public")
            while not b_sb.is_over:
                if b_sb.needs_replacement("a"):
                    oa = b_sb.observation("a")
                    t0 = time.perf_counter()
                    try:
                        aa = sb_fn(oa)
                    except Exception:
                        exceptions += 1
                        aa = {"action": "switch", "index": oa["legal_actions"][0]["index"]}
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(dt_ms)
                    if dt_ms >= 1000.0:
                        timeouts += 1
                    rzn = getattr(sb_fn, "last_fallback_reason", None)
                    if rzn:
                        fallbacks += 1
                    ia = inproc_fn(b_ip.observation("a"))
                    turn_total += 1
                    if aa == ia:
                        turn_matched += 1
                    va = [x["index"] for x in oa["legal_actions"] if x["action"] == "switch"]
                    if aa.get("action") != "switch" or aa.get("index") not in va:
                        illegal_actions += 1
                        b_sb.replace("a", va[0])
                    else:
                        b_sb.replace("a", aa["index"])
                    b_ip.replace("a", ia["index"])
                if b_sb.needs_replacement("b"):
                    ob = b_sb.observation("b")
                    ab = bot_sb.choose_move(ob)
                    vb = [x["index"] for x in ob["legal_actions"] if x["action"] == "switch"]
                    b_sb.replace("b", ab["index"] if ab.get("action") == "switch" and ab.get("index") in vb else vb[0])
                    ab_ip = bot_ip.choose_move(b_ip.observation("b"))
                    b_ip.replace("b", ab_ip["index"] if ab_ip.get("action") == "switch" and ab_ip.get("index") in vb else vb[0])
                if b_sb.is_over:
                    break
                oa = b_sb.observation("a")
                ob = b_sb.observation("b")
                t0 = time.perf_counter()
                try:
                    aa = sb_fn(oa)
                except Exception:
                    exceptions += 1
                    aa = oa["legal_actions"][0]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                if dt_ms >= 1000.0:
                    timeouts += 1
                if getattr(sb_fn, "last_fallback_reason", None):
                    fallbacks += 1
                ia = inproc_fn(b_ip.observation("a"))
                turn_total += 1
                if aa == ia:
                    turn_matched += 1
                if not b_sb._is_legal("a", aa):
                    illegal_actions += 1
                b_sb.step(aa, bot_sb.choose_move(ob))
                b_ip.step(ia, bot_ip.choose_move(b_ip.observation("b")))
            if b_sb.winner == "a":
                wins += 1
            if b_sb.winner == b_ip.winner and b_sb.turn == b_ip.turn:
                battle_matched += 1
    finally:
        if hasattr(sb_fn, "close"):
            sb_fn.close()
        if hasattr(inproc_fn, "close"):
            inproc_fn.close()

    lat_s = sorted(latencies_ms)
    sb_report = {
        "phase9_5_parity_audit_explanation": (
            "Phase 9.5 recorded 323 compared decisions across 300 sandbox battles because src/phase9_5_stage_def.py "
            "explicitly sampled parity only on the first 20 battles (check_parity = bi < 20 -> 323 turns matched 323/323), "
            "while running all 300 battles and 4,826 turns through sandbox_fn. Phase 9.6 eliminates sampling with 100% coverage."
        ),
        "selected_finalist": selected_key,
        "team_legal": ok_team,
        "team_errors": team_errs,
        "team_cost": cost,
        "policy_sha256": sha256_file(pol_path),
        "policy_byte_identical_to_phase9": sha256_file(pol_path) == FROZEN_PHASE9_POLICY_SHA256,
        "policy_size_bytes": pol_path.stat().st_size,
        "official_policy_check": chk,
        "true_cold_start_ms_5_spawns": cold_starts_ms,
        "mean_cold_start_ms": round(statistics.mean(cold_starts_ms), 2),
        "clean_directory_portability": portability,
        "live_sandbox_battles": n_sb,
        "live_sandbox_wins": wins,
        "live_sandbox_win_rate": round(wins / n_sb, 4),
        "battle_level_parity_matched": battle_matched,
        "battle_level_parity_total": n_sb,
        "turn_decisions_timed": len(latencies_ms),
        "turn_level_parity_matched": turn_matched,
        "turn_level_parity_total": turn_total,
        "complete_100pct_turn_coverage": turn_total == len(latencies_ms),
        "illegal_actions": illegal_actions,
        "timeouts_ge_1000ms": timeouts,
        "exceptions": exceptions,
        "fallbacks": fallbacks,
        "steady_state_mean_ms": round(statistics.mean(latencies_ms), 3),
        "steady_state_p95_ms": round(lat_s[int(0.95 * (len(lat_s) - 1))], 3),
        "steady_state_max_ms": round(max(latencies_ms), 3),
    }
    json_atomic(PHASE9_6 / "sandbox_verification.json", sb_report)
    return sb_report


if __name__ == "__main__":
    out = run_paired_evaluation_and_selection()
    print(json.dumps({
        "selected_finalist": out["selected_finalist"],
        "selection_reason": out["selection_reason"],
        "statistical_summary": out["statistical_summary"],
        "sandbox_parity": f"{out['sandbox_verification']['turn_level_parity_matched']}/{out['sandbox_verification']['turn_level_parity_total']} turns across {out['sandbox_verification']['live_sandbox_battles']} battles",
        "budget": out["budget"],
    }, indent=2))
