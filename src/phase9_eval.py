"""Phase 9 Tasks 3-8: Independent evaluation, adversarial stress, causal diagnostics,
optional bounded challenger check, same-team paired baseline comparison, and boss redirect check.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.phase7_common import json_atomic
from src.phase8_common import compute_canonical_metrics, compute_fitness_F, compute_public_metrics
from src.phase9_common import PHASE9, PHASE9_SEED_MANIFEST, Phase9Budget, audit_phase8
from src.phase9_runner import Phase9Evaluator, build_adversarial_stress_suite, build_independent_canonical_bank
from src.updated_engine import UPDATED_ENGINE_HASH, UpdatedEngineAdapter, ensure_updated_imports


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _wilson(wins: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) / n + z * z / (4.0 * n * n))) / d
    return [round(c - h, 5), round(c + h, 5)]


def _rich_dist(rows: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [float(r["turns"]) for r in rows]
    kos = [float(r.get("enemy_kos", 0)) for r in rows]
    hp = [float(r.get("own_remaining_hp", 0)) for r in rows]
    alive = [float(r.get("own_alive_count", 0)) for r in rows]
    return {
        "turns_dist": {
            "min": int(min(turns)) if turns else 0,
            "p10": round(_pct(turns, 0.10), 2),
            "median": round(_pct(turns, 0.50), 2),
            "mean": round(sum(turns) / max(1, len(turns)), 3),
            "p90": round(_pct(turns, 0.90), 2),
            "max": int(max(turns)) if turns else 0,
        },
        "enemy_kos": {
            "mean": round(sum(kos) / max(1, len(kos)), 3),
            "p10": round(_pct(kos, 0.10), 2),
            "min": int(min(kos)) if kos else 0,
        },
        "own_remaining_hp": {
            "mean_hp": round(sum(hp) / max(1, len(hp)), 2),
            "mean_alive_mons": round(sum(alive) / max(1, len(alive)), 3),
        },
    }


def _strat_se(rows: list[dict[str, Any]], configs: list[dict[str, Any]]) -> dict[str, Any]:
    by_r: dict[int, list[float]] = defaultdict(list)
    for r, c in zip(rows, configs):
        by_r[int(c["roster_index"])].append(1.0 if r["result"] == "win" else 0.0)
    r_means = [sum(v) / len(v) for v in by_r.values()]
    n_r = len(r_means)
    var = sum((p * (1.0 - p) / max(1, len(v))) for p, v in zip(r_means, by_r.values())) / (n_r ** 2)
    se = math.sqrt(var)
    mean_p = sum(r_means) / n_r
    return {
        "fixed_rosters": n_r,
        "evals_per_roster": len(rows) // max(1, n_r),
        "stratified_macro_se": round(se, 5),
        "stratified_macro_ci95_approx": [round(max(0.0, mean_p - 1.96 * se), 5), round(min(1.0, mean_p + 1.96 * se), 5)],
    }


def run_phase9_evaluations() -> dict[str, Any]:
    audit = audit_phase8()
    frozen_doc = json.loads((PHASE9 / "frozen_phase8_manifest.json").read_text(encoding="utf-8"))
    champ_team = frozen_doc["frozen_team"]
    champ_params = frozen_doc["frozen_policy_params"]

    adapter = UpdatedEngineAdapter(cache_path=PHASE9 / "_p9_init.sqlite", verify=False)
    try:
        can_bank = build_independent_canonical_bank(adapter, configs_per_roster=10)
        adv_suites = build_adversarial_stress_suite(adapter, champ_team)
    finally:
        adapter.close()

    blocks = PHASE9_SEED_MANIFEST["phase9_disjoint_blocks"]
    budget = Phase9Budget()
    ev = Phase9Evaluator(workers=10)

    try:
        # ==================================================================
        # TASK 3: 8,400 Canonical + 2,000 Public + 1,500 Personalities (11,900)
        # ==================================================================
        t3_ckpt = PHASE9 / "checkpoints" / "task3_results.json"
        if t3_ckpt.is_file():
            t3_doc = json.loads(t3_ckpt.read_text(encoding="utf-8"))
        else:
            can_cfgs = []
            can_seeds = []
            b_start = blocks["canonical_eval_battle_seeds"]["start"]
            # 840 configs x 10 reps = 8,400 independent canonical battles
            idx = 0
            for rep in range(10):
                for cfg in can_bank["configurations"]:
                    can_cfgs.append(cfg)
                    can_seeds.append(b_start + idx)
                    idx += 1

            c_items = [("canonical", champ_team, cfg, s, "P9_frozen_champ", None, False) for cfg, s in zip(can_cfgs, can_seeds)]
            c_rows, c_wall, _, _ = ev.evaluate_items(c_items, budget, "task3_canonical_8400")
            cm = compute_canonical_metrics(c_rows, can_cfgs)
            cm.update(_rich_dist(c_rows))
            cm["uncertainty"] = _strat_se(c_rows, can_cfgs)
            cm["wall_seconds"] = round(c_wall, 2)

            # Per-roster table across all 84 rosters (100 battles per roster!)
            by_r: dict[int, dict[str, Any]] = {}
            for r, cfg in zip(c_rows, can_cfgs):
                ri = int(cfg["roster_index"])
                if ri not in by_r:
                    by_r[ri] = {"roster_index": ri, "roster": "|".join(cfg["roster"]), "battles": 0, "wins": 0, "turns_wins": []}
                by_r[ri]["battles"] += 1
                if r["result"] == "win":
                    by_r[ri]["wins"] += 1
                    by_r[ri]["turns_wins"].append(r["turns"])
            roster_rows = []
            for ri in sorted(by_r.keys()):
                rec = by_r[ri]
                roster_rows.append({
                    "roster_index": ri,
                    "roster": rec["roster"],
                    "battles": rec["battles"],
                    "wins": rec["wins"],
                    "losses": rec["battles"] - rec["wins"],
                    "win_rate": round(rec["wins"] / rec["battles"], 4),
                    "avg_win_turns": round(sum(rec["turns_wins"]) / len(rec["turns_wins"]), 2) if rec["turns_wins"] else None,
                })

            # 2,000 Fresh Controlled Public Battles
            pub_start = blocks["public_eval_seeds"]["start"]
            p_items = [("fair_public", champ_team, "public", pub_start + i, "P9_frozen_champ", None, False) for i in range(2000)]
            p_rows, p_wall, _, _ = ev.evaluate_items(p_items, budget, "task3_public_2000")
            pm = compute_public_metrics(p_rows)
            pm.update(_rich_dist(p_rows))
            pm["wilson_ci95"] = _wilson(pm["wins"], pm["battles"])
            pm["wall_seconds"] = round(p_wall, 2)

            # 300 seeds per 5 public practice personalities (1,500)
            pers_start = blocks["personality_eval_seeds"]["start"]
            pers_summary = {}
            for vi, var in enumerate(("public", "offensive", "defensive", "speed", "status")):
                v_items = [("fair_public", champ_team, var, pers_start + vi * 500 + i, "P9_frozen_champ", None, False) for i in range(300)]
                v_rows, _, _, _ = ev.evaluate_items(v_items, budget, f"task3_pers_{var}")
                vm = compute_public_metrics(v_rows)
                vm.update(_rich_dist(v_rows))
                vm["wilson_ci95"] = _wilson(vm["wins"], vm["battles"])
                pers_summary[var] = vm

            t3_doc = {
                "engine_hash": UPDATED_ENGINE_HASH,
                "canonical_8400": cm,
                "public_2000": pm,
                "personalities_300x5": pers_summary,
                "roster_rows": roster_rows,
            }
            json_atomic(t3_ckpt, t3_doc)

        json_atomic(PHASE9 / "independent_canonical_results.json", t3_doc["canonical_8400"])
        json_atomic(PHASE9 / "independent_public_results.json", {
            "engine_hash": UPDATED_ENGINE_HASH,
            "fair_public_2000": t3_doc["public_2000"],
            "practice_personalities_300_each": t3_doc["personalities_300x5"],
        })
        _write_csv(PHASE9 / "roster_performance.csv", t3_doc["roster_rows"])

        # ==================================================================
        # TASK 4: Adversarial Stress Testing (2,400 battles)
        # ==================================================================
        t4_ckpt = PHASE9 / "checkpoints" / "task4_adversarial.json"
        if t4_ckpt.is_file():
            adv_rows = json.loads(t4_ckpt.read_text(encoding="utf-8"))
        else:
            adv_start = blocks["adversarial_stress_seeds"]["start"]
            adv_rows = []
            offset = 0
            for suite_name, cfg_list in adv_suites.items():
                items = [("canonical", champ_team, cfg, adv_start + offset + i, "P9_frozen_champ", None, False) for i, cfg in enumerate(cfg_list)]
                offset += len(cfg_list) + 50
                res_list, wall_s, _, _ = ev.evaluate_items(items, budget, f"task4_{suite_name}")
                wins = sum(1 for r in res_list if r["result"] == "win")
                n = len(res_list)
                wt = [r["turns"] for r in res_list if r["result"] == "win"]
                adv_rows.append({
                    "stress_category": suite_name,
                    "battles": n,
                    "wins": wins,
                    "losses": n - wins,
                    "win_rate": round(wins / n, 5),
                    "wilson_lo": _wilson(wins, n)[0],
                    "wilson_hi": _wilson(wins, n)[1],
                    "avg_win_turns": round(sum(wt) / len(wt), 2) if wt else None,
                    "mean_enemy_kos": round(sum(r.get("enemy_kos", 0) for r in res_list) / n, 3),
                    "fallbacks": sum(r.get("fallback_count", 0) for r in res_list),
                })
            json_atomic(t4_ckpt, adv_rows)
        _write_csv(PHASE9 / "adversarial_stress_results.csv", adv_rows)

        # ==================================================================
        # TASK 5: Separate Diagnostic Bank + Log Parsing + Causal Counterfactuals
        # ==================================================================
        t5_ckpt = PHASE9 / "checkpoints" / "task5_diagnostics.json"
        if t5_ckpt.is_file():
            t5_doc = json.loads(t5_ckpt.read_text(encoding="utf-8"))
        else:
            diag_start = blocks["diagnostic_loss_seeds"]["start"]
            # Use 1,680 diagnostic battles (2 configs/roster x 10 reps on validation-independent diagnostic seeds)
            diag_cfgs = [c for c in can_bank["configurations"] if c["config_index"] < 2]  # 168 configs
            diag_items = []
            diag_meta = []
            for rep in range(10):
                for ci, cfg in enumerate(diag_cfgs):
                    s = diag_start + rep * 200 + ci
                    diag_items.append(("canonical", champ_team, cfg, s, "P9_frozen_champ", None, True))
                    diag_meta.append((cfg, s))
            diag_res, _, _, _ = ev.evaluate_items(diag_items, budget, "task5_loss_diagnostics_1680")

            # Parse battle logs across all 1,680 battles (exact Battle log event types: move_used, miss, damage, faint)
            move_uses_a: Counter = Counter()
            move_misses_a: Counter = Counter()
            dmg_by_species_a: Counter = Counter()
            crit_against_win = 0
            crit_against_loss = 0
            opp_species_losses: Counter = Counter()
            opp_closer_losses: Counter = Counter()
            mon_faints_win: Counter = Counter()
            mon_faints_loss: Counter = Counter()
            early_slaking_faints_loss = 0
            early_slaking_faints_win = 0
            endgame_losses = 0
            lost_seed_indices: list[int] = []

            for bi, (bres, (cfg, _s)) in enumerate(zip(diag_res, diag_meta)):
                is_win = bres["result"] == "win"
                if not is_win:
                    lost_seed_indices.append(bi)
                    if bres["turns"] >= 14:
                        endgame_losses += 1
                    if bres.get("opp_active_end"):
                        opp_closer_losses[bres["opp_active_end"]] += 1

                for ev_log in bres.get("log") or []:
                    et = ev_log.get("type")
                    side = ev_log.get("side")
                    if et == "move_used" and side == "a":
                        move_uses_a[f"{ev_log.get('pokemon')}:{ev_log.get('move')}"] += 1
                    elif et == "miss" and side == "a":
                        move_misses_a[f"{ev_log.get('pokemon')}:{ev_log.get('move')}"] += 1
                    elif et == "damage":
                        if side == "a" and ev_log.get("crit"):
                            if is_win:
                                crit_against_win += 1
                            else:
                                crit_against_loss += 1
                        elif side == "b":
                            atk_sp = ev_log.get("attacker_species")
                            if atk_sp:
                                dmg_by_species_a[atk_sp] += int(ev_log.get("amount") or 0)
                    elif et == "faint":
                        pk = ev_log.get("pokemon")
                        if side == "a":
                            if is_win:
                                mon_faints_win[pk] += 1
                            else:
                                mon_faints_loss[pk] += 1

                if bres.get("first_faint_a") == "slaking" and not is_win:
                    early_slaking_faints_loss += 1
                elif bres.get("first_faint_a") == "slaking" and is_win:
                    early_slaking_faints_win += 1

                fainted_b = set(bres.get("enemy_fainted") or [])
                if not is_win:
                    for sp in cfg["roster"]:
                        if sp not in fainted_b:
                            opp_species_losses[sp] += 1

            n_diag = len(diag_res)
            n_loss = len(lost_seed_indices)
            n_win = n_diag - n_loss

            # Causal Counterfactual Tests on ALL lost diagnostic seeds + 200 won seeds (paired + IPW full-1680 projection!)
            sample_idx = lost_seed_indices + [i for i in range(n_diag) if i not in set(lost_seed_indices)][:200]
            alt_iron_weavile = [dict(species=m["species"], moves=(["ice-punch", "brick-break", "night-slash", "aerial-ace"] if m["species"] == "weavile" else list(m["moves"]))) for m in champ_team]
            alt_slaking_lead = [champ_team[1], champ_team[0], champ_team[2], champ_team[3], champ_team[4], champ_team[5]]
            alt_weavile_lead = [champ_team[2], champ_team[1], champ_team[0], champ_team[3], champ_team[4], champ_team[5]]

            cf_results = {}
            for cname, cteam, cpol, cpar in [
                ("cf_weavile_aerial_ace_no_irontail", alt_iron_weavile, "P9_frozen_champ", None),
                ("cf_slaking_lead", alt_slaking_lead, "P9_frozen_champ", None),
                ("cf_weavile_lead", alt_weavile_lead, "P9_frozen_champ", None),
                ("cf_p3_tactical", champ_team, "P3", {"threat_mode": "mean", "ko_opp_reward": 1.80, "risk_aversion": 0.10, "agg_mix": 0.70}),
            ]:
                cf_items = [("canonical", cteam, diag_meta[i][0], diag_meta[i][1], cpol, cpar, False) for i in sample_idx]
                cf_res, _, _, _ = ev.evaluate_items(cf_items, budget, f"task5_{cname}")
                base_w = sum(1 for i in sample_idx if diag_res[i]["result"] == "win")
                cf_w = sum(1 for r in cf_res if r["result"] == "win")
                flipped_win = sum(1 for i, r in zip(sample_idx, cf_res) if diag_res[i]["result"] != "win" and r["result"] == "win")
                flipped_loss = sum(1 for i, r in zip(sample_idx, cf_res) if diag_res[i]["result"] == "win" and r["result"] != "win")
                # Inverse-probability-weighted projection onto all 1,680 battles (weights: losses=1.0, won_sample=n_win/200)
                ipw_delta = flipped_win - flipped_loss * (n_win / 200.0)
                cf_results[cname] = {
                    "paired_battles": len(sample_idx),
                    "baseline_wins": base_w,
                    "counterfactual_wins": cf_w,
                    "sample_delta_wins": cf_w - base_w,
                    "losses_recovered": flipped_win,
                    "wins_broken_in_200": flipped_loss,
                    "ipw_full1680_net_delta_wins": round(ipw_delta, 1),
                }

            all_24_moves = [f"{m['species']}:{mv}" for m in champ_team for mv in m["moves"]]
            zero_used = [k for k in all_24_moves if move_uses_a.get(k, 0) == 0]

            diag_rows = [
                {"metric": "diagnostic_total", "value": n_diag, "detail": f"wins={n_win}, losses={n_loss}, win_rate={n_win/n_diag:.4f}"},
                {"metric": "crit_against_rate_in_losses_vs_wins", "value": round(crit_against_loss / max(1, n_loss), 4), "detail": f"loss_crit_per_battle={crit_against_loss/max(1,n_loss):.3f} vs win={crit_against_win/max(1,n_win):.3f}"},
                {"metric": "early_slaking_first_faint", "value": early_slaking_faints_loss, "detail": f"losses_first_faint_slaking={early_slaking_faints_loss}/{n_loss} vs wins={early_slaking_faints_win}/{n_win}"},
                {"metric": "endgame_losses_turn_ge_14", "value": endgame_losses, "detail": f"{endgame_losses}/{n_loss} losses occurred at turn >= 14"},
                {"metric": "mean_damage_dealt_per_battle_by_species", "value": round(sum(dmg_by_species_a.values()) / n_diag, 1), "detail": "; ".join(f"{k}:{v/n_diag:.1f}" for k, v in dmg_by_species_a.most_common(6))},
                {"metric": "opp_surviving_in_losses", "value": opp_species_losses.most_common(1)[0][1] if opp_species_losses else 0, "detail": "; ".join(f"{k}:{v}" for k, v in opp_species_losses.most_common(9))},
                {"metric": "opp_closer_in_losses", "value": opp_closer_losses.most_common(1)[0][1] if opp_closer_losses else 0, "detail": "; ".join(f"{k}:{v}" for k, v in opp_closer_losses.most_common(9))},
                {"metric": "own_faints_by_species_in_losses", "value": sum(mon_faints_loss.values()), "detail": "; ".join(f"{k}:{v}" for k, v in mon_faints_loss.most_common(6))},
                {"metric": "own_faints_by_species_in_wins", "value": sum(mon_faints_win.values()), "detail": "; ".join(f"{k}:{v}" for k, v in mon_faints_win.most_common(6))},
                {"metric": "move_usage_counts_top12", "value": sum(move_uses_a.values()), "detail": "; ".join(f"{k}:{v}" for k, v in move_uses_a.most_common(12))},
                {"metric": "move_usage_counts_bottom12", "value": len(zero_used), "detail": "; ".join(f"{k}:{move_uses_a.get(k,0)}" for k in sorted(all_24_moves, key=lambda x: move_uses_a.get(x, 0))[:12])},
                {"metric": "accuracy_misses_player", "value": sum(move_misses_a.values()), "detail": "; ".join(f"{k}:{v}/{move_uses_a[k]}" for k, v in move_misses_a.most_common(10))},
            ]
            for cf_k, cf_v in cf_results.items():
                diag_rows.append({
                    "metric": cf_k,
                    "value": cf_v["ipw_full1680_net_delta_wins"],
                    "detail": f"paired={cf_v['paired_battles']}, recovered={cf_v['losses_recovered']}/{n_loss}, broken_in_200={cf_v['wins_broken_in_200']}/200, ipw_1680_net={cf_v['ipw_full1680_net_delta_wins']:+.1f}",
                })

            t5_doc = {"rows": diag_rows, "counterfactuals": cf_results, "n_diag": n_diag, "n_loss": n_loss}
            json_atomic(t5_ckpt, t5_doc)
        _write_csv(PHASE9 / "loss_diagnostics.csv", t5_doc["rows"])

        # ==================================================================
        # TASK 6: Optional Bounded Local Challenger Evaluation (Dev Bank)
        # ==================================================================
        t6_ckpt = PHASE9 / "checkpoints" / "task6_challenger.json"
        if t6_ckpt.is_file():
            t6_doc = json.loads(t6_ckpt.read_text(encoding="utf-8"))
        else:
            dev_start = blocks["challenger_dev_seeds"]["start"]
            # Use 840 canonical dev configs (all 84 rosters x 10) + 200 public dev seeds = 1,040 per candidate
            dev_cfgs = can_bank["configurations"]
            dev_seeds = [dev_start + i for i in range(len(dev_cfgs))]
            dev_pub = [dev_start + 5000 + i for i in range(200)]

            # Construct small set of 4 plausible challengers motivated by Azurill/Marill/Weavile & KO weight
            ch_alt_azurill = [dict(species=("ralts" if m["species"] == "azurill" else m["species"]), moves=(["shadow-sneak", "magical-leaf", "thunderbolt", "psychic"] if m["species"] == "azurill" else list(m["moves"]))) for m in champ_team]
            ch_alt_iron_w = [dict(species=m["species"], moves=(["ice-punch", "brick-break", "night-slash", "aerial-ace"] if m["species"] == "weavile" else list(m["moves"]))) for m in champ_team]
            ch_alt_heracross_gallade = [dict(species=("gallade" if m["species"] == "heracross" else m["species"]), moves=(["leaf-blade", "psycho-cut", "brick-break", "ice-punch"] if m["species"] == "heracross" else list(m["moves"]))) for m in champ_team]
            p2_ko_20 = dict(champ_params, ko_opp_reward=2.0, risk_aversion=0.05)

            dev_cands = [
                ("frozen_phase8_champion", champ_team, "P9_frozen_champ", None),
                ("challenger_weavile_aerial_ace", ch_alt_iron_w, "P9_frozen_champ", None),
                ("challenger_ralts_lead", ch_alt_azurill, "P9_frozen_champ", None),
                ("challenger_gallade_closer", ch_alt_heracross_gallade, "P9_frozen_champ", None),
                ("challenger_p2_ko20", champ_team, "P2", p2_ko_20),
            ]
            dev_rows = []
            for label, tm, pname, pdict in dev_cands:
                ci = [("canonical", tm, cfg, s, pname, pdict, False) for cfg, s in zip(dev_cfgs, dev_seeds)]
                pi = [("fair_public", tm, "public", s, pname, pdict, False) for s in dev_pub]
                cr, _, _, _ = ev.evaluate_items(ci, budget, "task6_challenger_dev")
                pr, _, _, _ = ev.evaluate_items(pi, budget, "task6_challenger_dev")
                cm_d = compute_canonical_metrics(cr, dev_cfgs)
                pm_d = compute_public_metrics(pr)
                f_d = compute_fitness_F(pm_d, cm_d)
                dev_rows.append({
                    "candidate": label,
                    "split": "dev_1040",
                    "fitness_F": f_d,
                    "canonical_macro": cm_d["macro_mean"],
                    "q10_roster": cm_d["q10_roster"],
                    "worst_roster": cm_d["worst_roster"],
                    "public_win_rate": pm_d["win_rate"],
                    "avg_win_turns": cm_d["avg_turns_in_wins"],
                    "fallbacks": cm_d["fallbacks"] + pm_d["fallbacks"],
                })

            base_dev = dev_rows[0]
            best_chal = max(dev_rows[1:], key=lambda r: r["fitness_F"])
            # Require meaningful gain (+0.005 F) and no >3pp worst-roster regression before final head-to-head
            promote = (best_chal["fitness_F"] >= base_dev["fitness_F"] + 0.005) and (best_chal["worst_roster"] >= base_dev["worst_roster"] - 0.03)
            final_rows = []
            decision = "retained_phase8_champion"
            if promote:
                # Fresh final challenger comparison bank (4600000+): 1,680 canonical + 400 public
                fin_start = blocks["challenger_final_seeds"]["start"]
                f_cfgs = can_bank["configurations"] + can_bank["configurations"]
                f_seeds = [fin_start + i for i in range(len(f_cfgs))]
                f_pub = [fin_start + 5000 + i for i in range(400)]
                for spec in (dev_cands[0], next(c for c in dev_cands if c[0] == best_chal["candidate"])):
                    label, tm, pname, pdict = spec
                    cr, _, _, _ = ev.evaluate_items([("canonical", tm, cfg, s, pname, pdict, False) for cfg, s in zip(f_cfgs, f_seeds)], budget, "task6_challenger_final")
                    pr, _, _, _ = ev.evaluate_items([("fair_public", tm, "public", s, pname, pdict, False) for s in f_pub], budget, "task6_challenger_final")
                    cm_f = compute_canonical_metrics(cr, f_cfgs)
                    pm_f = compute_public_metrics(pr)
                    final_rows.append({
                        "candidate": label,
                        "split": "final_paired_2080",
                        "fitness_F": compute_fitness_F(pm_f, cm_f),
                        "canonical_macro": cm_f["macro_mean"],
                        "q10_roster": cm_f["q10_roster"],
                        "worst_roster": cm_f["worst_roster"],
                        "public_win_rate": pm_f["win_rate"],
                        "avg_win_turns": cm_f["avg_turns_in_wins"],
                        "fallbacks": cm_f["fallbacks"] + pm_f["fallbacks"],
                    })
                if final_rows[1]["fitness_F"] > final_rows[0]["fitness_F"] + 0.005 and final_rows[1]["worst_roster"] >= final_rows[0]["worst_roster"]:
                    decision = f"promoted_{best_chal['candidate']}"

            t6_doc = {"dev_rows": dev_rows, "final_rows": final_rows, "promoted_to_final": promote, "decision": decision}
            json_atomic(t6_ckpt, t6_doc)
        _write_csv(PHASE9 / "challenger_comparison.csv", t6_doc["dev_rows"] + t6_doc["final_rows"])

        # ==================================================================
        # TASK 7: Same-Team Baseline Comparison (Paired Common Seeds)
        # ==================================================================
        t7_ckpt = PHASE9 / "checkpoints" / "task7_same_team.json"
        if t7_ckpt.is_file():
            t7_rows = json.loads(t7_ckpt.read_text(encoding="utf-8"))
        else:
            st_start = blocks["same_team_baseline_seeds"]["start"]
            st_cfgs = can_bank["configurations"]  # 840 canonical configs
            st_cseeds = [st_start + i for i in range(len(st_cfgs))]
            st_pseeds = [st_start + 5000 + i for i in range(400)]

            p7_mean_params = {"threat_mode": "mean", "agg_mix": 0.65, "risk_aversion": 0.15, "ko_opp_reward": 1.55}
            pols = [
                ("A_updated_default_P0", "P0", None),
                ("B_phase7_P2_mean_threat", "P2", p7_mean_params),
                ("C_phase8_coadapt_P2_high_ko", "P9_frozen_champ", None),
                ("D_official_best_ref", "org_best", None),
            ]
            raw_by_pol: dict[str, tuple[list, list]] = {}
            for plabel, pname, pdict in pols:
                cr, _, _, _ = ev.evaluate_items([("canonical", champ_team, cfg, s, pname, pdict, False) for cfg, s in zip(st_cfgs, st_cseeds)], budget, f"task7_{plabel}_can")
                pr, _, _, _ = ev.evaluate_items([("fair_public", champ_team, "public", s, pname, pdict, False) for s in st_pseeds], budget, f"task7_{plabel}_pub")
                raw_by_pol[plabel] = (cr, pr)

            ref_c, ref_p = raw_by_pol["C_phase8_coadapt_P2_high_ko"]
            t7_rows = []
            for plabel, pname, _ in pols:
                cr, pr = raw_by_pol[plabel]
                cm_s = compute_canonical_metrics(cr, st_cfgs)
                pm_s = compute_public_metrics(pr)
                # Exact paired win-rate difference vs C_phase8_coadapt_P2_high_ko
                diffs_c = [(1.0 if a["result"] == "win" else 0.0) - (1.0 if b["result"] == "win" else 0.0) for a, b in zip(ref_c, cr)]
                diffs_p = [(1.0 if a["result"] == "win" else 0.0) - (1.0 if b["result"] == "win" else 0.0) for a, b in zip(ref_p, pr)]
                mc = sum(diffs_c) / len(diffs_c)
                sec = math.sqrt(sum((d - mc) ** 2 for d in diffs_c) / (len(diffs_c) * (len(diffs_c) - 1)))
                mp_d = sum(diffs_p) / len(diffs_p)
                sep = math.sqrt(sum((d - mp_d) ** 2 for d in diffs_p) / (len(diffs_p) * (len(diffs_p) - 1)))
                ref_wt_c = cm_s["avg_turns_in_wins"]
                t7_rows.append({
                    "policy_arm": plabel,
                    "policy_id": pname,
                    "canonical_battles": len(cr),
                    "canonical_wins": cm_s["wins"],
                    "canonical_macro": cm_s["macro_mean"],
                    "canonical_q10": cm_s["q10_roster"],
                    "canonical_worst": cm_s["worst_roster"],
                    "paired_delta_vs_p8_can": round(mc, 5),
                    "paired_se_can": round(sec, 5),
                    "public_battles": len(pr),
                    "public_wins": pm_s["wins"],
                    "public_win_rate": pm_s["win_rate"],
                    "paired_delta_vs_p8_pub": round(mp_d, 5),
                    "paired_se_pub": round(sep, 5),
                    "avg_win_turns_can": ref_wt_c,
                    "avg_win_turns_pub": pm_s["avg_turns_in_wins"],
                    "fallbacks": cm_s["fallbacks"] + pm_s["fallbacks"],
                })
            json_atomic(t7_ckpt, t7_rows)
        _write_csv(PHASE9 / "same_team_baseline_comparison.csv", t7_rows)

        # ==================================================================
        # TASK 8: Separate Official Runner -> Policy Giratina Stress Test (200)
        # ==================================================================
        t8_ckpt = PHASE9 / "checkpoints" / "task8_boss.json"
        if t8_ckpt.is_file():
            t8_doc = json.loads(t8_ckpt.read_text(encoding="utf-8"))
        else:
            b_start = blocks["boss_redirect_seeds"]["start"]
            b_items = [("runner_policy_redirect", champ_team, "public", b_start + i, "P9_frozen_champ", None, False) for i in range(200)]
            b_rows, _, _, _ = ev.evaluate_items(b_items, budget, "task8_boss_redirect_200")
            bm = compute_public_metrics(b_rows)
            bm.update(_rich_dist(b_rows))
            bm["wilson_ci95"] = _wilson(bm["wins"], bm["battles"])
            t8_doc = {"mode": "runner_policy_redirect (Giratina boss)", "summary": bm}
            json_atomic(t8_ckpt, t8_doc)

        return {
            "audit_verified": audit["champion_policy_sha256_verified"],
            "task3_can_8400": t3_doc["canonical_8400"]["macro_mean"],
            "task3_pub_2000": t3_doc["public_2000"]["win_rate"],
            "task4_worst_stress": min(adv_rows, key=lambda r: r["win_rate"]),
            "task6_decision": t6_doc["decision"],
            "task8_boss_200": t8_doc["summary"]["win_rate"],
            "budget_used": budget.used,
        }
    finally:
        ev.close()


if __name__ == "__main__":
    print(json.dumps(run_phase9_evaluations(), indent=2))
