"""Phase 9.5 Stage C (Tasks 7, 8, 9):
  - Policy robustness comparison P_A..P_H on canonical crit + adversarial behavior training screen
  - Targeted high-crit, accuracy, order, and legal species challengers around frozen champion & archive variants
  - Conditional surrogate check on top learnsets so no promising legal team/moveset upgrade is missed.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.phase7_common import json_atomic
from src.phase7_damage_model import ExactDamageModel
from src.phase7_policies import Phase7Params
from src.phase8_common import compute_canonical_metrics, compute_public_metrics
from src.phase9_5_common import (
    CRIT_WEIGHTS_PRIMARY,
    PHASE9_5,
    PHASE9_5_SEED_MANIFEST,
    ROOT,
    Phase9_5Budget,
    canonical_c_score,
)
from src.phase9_5_crit_engine import BASE_CRIT_PROBS, CRIT_SCENARIOS
from src.phase9_5_opponents import ensure_p95_banks
from src.phase9_5_policies import MIXTURE_CRIT_PROBS, Phase9_5Params, build_policy_candidates
from src.phase9_5_runner import Phase9_5Evaluator


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _norm_team(raw_obj: Any) -> list[dict[str, Any]]:
    lst = raw_obj["team"] if isinstance(raw_obj, dict) and "team" in raw_obj else raw_obj
    return [{"species": x["species"], "moves": list(x["moves"])} for x in lst]


def screen_policies_stage_c(ev: Phase9_5Evaluator, banks: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], str, Phase9_5Params]:
    """Task 7: Evaluate P_A..P_H on multi-scenario training screen."""
    blocks = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    t_seed = blocks["canonical_train_battle_seeds"]["start"]
    p_seed = blocks["public_valid_seeds"]["start"]
    p9_team = _norm_team(json.loads((PHASE9_5 / "frozen" / "final_team.json").read_text(encoding="utf-8")))

    all_cfgs = banks["training"]["configurations"]  # 336
    cfgs_168 = [c for c in all_cfgs if c["config_index"] < 2]
    s_can_168 = [t_seed + i for i in range(168)]
    s_b3_168 = [t_seed + 5000 + 2 * 250 + i for i in range(168)]
    s_b6_168 = [t_seed + 5000 + 5 * 250 + i for i in range(168)]
    s_b4_168 = [t_seed + 5000 + 3 * 250 + i for i in range(168)]
    s_pub_200 = [p_seed + i for i in range(200)]

    cfgs_b3 = [dict(c, behavior="B3_crit_aware", public_shuffle=False, config_id=f"{c['config_id']}:B3_crit_aware") for c in cfgs_168]
    cfgs_b6 = [dict(c, behavior="B6_defensive_switch", public_shuffle=False, config_id=f"{c['config_id']}:B6_defensive_switch") for c in cfgs_168]
    cfgs_b4 = [dict(c, behavior="B4_ko_aggressive", public_shuffle=False, config_id=f"{c['config_id']}:B4_ko_aggressive") for c in cfgs_168]

    cands = build_policy_candidates()
    rows: list[dict[str, Any]] = []
    best_name = "P_A_frozen_p9"
    best_score = -1.0
    best_params = cands["P_A_frozen_p9"]

    for pname, par in cands.items():
        pdict = None if pname == "P_A_frozen_p9" else par.to_dict()
        pol_key = "P9_frozen_champ" if pname == "P_A_frozen_p9" else pname

        r_c0 = ev.run_batch(p9_team, pol_key, pdict, "canonical", "C0", s_can_168, cfgs_168, category="stage_c_pol")
        r_c3 = ev.run_batch(p9_team, pol_key, pdict, "canonical", "C3", s_can_168, cfgs_168, category="stage_c_pol")
        r_b3 = ev.run_batch(p9_team, pol_key, pdict, "exp_behavior", "C3", s_b3_168, cfgs_b3, category="stage_c_pol")
        r_b6 = ev.run_batch(p9_team, pol_key, pdict, "exp_behavior", "C3", s_b6_168, cfgs_b6, category="stage_c_pol")
        r_b4 = ev.run_batch(p9_team, pol_key, pdict, "exp_behavior", "C2", s_b4_168, cfgs_b4, category="stage_c_pol")
        r_pub = ev.run_batch(p9_team, pol_key, pdict, "exp_public", "C3", s_pub_200, public_variant="public", category="stage_c_pol")

        m_c0 = compute_canonical_metrics(r_c0, cfgs_168)
        m_c3 = compute_canonical_metrics(r_c3, cfgs_168)
        m_b3 = compute_canonical_metrics(r_b3, cfgs_b3)
        m_b6 = compute_canonical_metrics(r_b6, cfgs_b6)
        m_b4 = compute_canonical_metrics(r_b4, cfgs_b4)
        m_pub = compute_public_metrics(r_pub)

        # Predeclared multi-shift training screen index
        f_screen = (
            0.34 * m_pub["win_rate"]
            + 0.16 * canonical_c_score(m_c0)
            + 0.20 * canonical_c_score(m_c3)
            + 0.10 * canonical_c_score(m_b3)
            + 0.10 * canonical_c_score(m_b6)
            + 0.10 * canonical_c_score(m_b4)
        )
        fb = m_c0["fallbacks"] + m_c3["fallbacks"] + m_b3["fallbacks"] + m_b6["fallbacks"] + m_b4["fallbacks"] + m_pub["fallbacks"]
        row = {
            "policy": pname,
            "pub_c3_wr": m_pub["win_rate"],
            "c0_macro": m_c0["macro_mean"],
            "c3_macro": m_c3["macro_mean"],
            "c3_q10": m_c3["q10_roster"],
            "c3_worst": m_c3["worst_roster"],
            "b3_c3_macro": m_b3["macro_mean"],
            "b6_c3_macro": m_b6["macro_mean"],
            "b4_c2_macro": m_b4["macro_mean"],
            "f_screen": round(f_screen, 6),
            "fallbacks": fb,
        }
        rows.append(row)
        print(
            f"[Stage C Policy] {pname}: F_scr={f_screen:.4f} | pubC3={m_pub['win_rate']:.3f} "
            f"C0={m_c0['macro_mean']:.3f} C3={m_c3['macro_mean']:.3f} B3@C3={m_b3['macro_mean']:.3f} "
            f"B6@C3={m_b6['macro_mean']:.3f} B4@C2={m_b4['macro_mean']:.3f}"
        )
        if pname != "P_A_frozen_p9" and f_screen > best_score:
            best_score = f_screen
            best_name = pname
            best_params = par

    rows.sort(key=lambda x: -x["f_screen"])
    _write_csv(PHASE9_5 / "policy_comparison.csv", rows)
    return rows, best_name, best_params


def build_targeted_team_challengers(adapter: Any) -> list[dict[str, Any]]:
    """Construct legal (<=40 cost, Gen4 learnset-validated) high-crit, accuracy, order, and species challengers."""
    p9 = _norm_team(json.loads((PHASE9_5 / "frozen" / "final_team.json").read_text(encoding="utf-8")))
    p8_r2 = _norm_team(json.loads((ROOT / "results" / "phase8" / "top_20_teams.json").read_text(encoding="utf-8"))[1])
    dm = ExactDamageModel.from_updated_data(adapter.data)

    def _clone(t):
        return [{"species": m["species"], "moves": list(m["moves"])} for m in t]

    def _legal_set(sp: str) -> set[str]:
        return set(dm.learnsets.get(sp, ()))

    raw_cands: list[tuple[str, str, list[dict[str, Any]]]] = [("T0_frozen_p9", "baseline", _clone(p9))]

    # Helper to propose move replacements only if legal in updated_simulator
    def _try_move(name: str, cat: str, base_team: list[dict[str, Any]], slot: int, old_m: str, new_m: str) -> None:
        t = _clone(base_team)
        sp = t[slot]["species"]
        if new_m in _legal_set(sp) and old_m in t[slot]["moves"] and new_m not in t[slot]["moves"]:
            idx = t[slot]["moves"].index(old_m)
            t[slot]["moves"][idx] = new_m
            raw_cands.append((name, cat, t))

    # 1. Accuracy & High-Crit improvements on Frozen P9
    _try_move("T01_weavile_aerial_ace", "accuracy", p9, 2, "iron-tail", "aerial-ace")
    _try_move("T02_weavile_shadow_claw", "high_crit_acc", p9, 2, "iron-tail", "shadow-claw")
    _try_move("T03_weavile_slash", "high_crit_acc", p9, 2, "iron-tail", "slash")
    _try_move("T04_heracross_rock_slide", "accuracy", p9, 5, "stone-edge", "rock-slide")
    _try_move("T05_heracross_night_slash", "high_crit_acc", p9, 5, "stone-edge", "night-slash")
    _try_move("T06_heracross_aerial_ace", "accuracy", p9, 5, "megahorn", "aerial-ace")
    _try_move("T07_slaking_shadow_claw", "high_crit", p9, 1, "strength", "shadow-claw")
    _try_move("T08_slaking_night_slash", "high_crit", p9, 1, "strength", "night-slash")
    _try_move("T09_slaking_fire_punch", "coverage", p9, 1, "strength", "fire-punch")
    _try_move("T10_slaking_thunderpunch", "coverage", p9, 1, "strength", "thunder-punch")
    _try_move("T11_azurill_waterfall", "accuracy", p9, 0, "iron-tail", "waterfall")
    _try_move("T12_azurill_double_edge", "accuracy", p9, 0, "iron-tail", "double-edge")
    _try_move("T13_marill_waterfall", "coverage", p9, 3, "surf", "waterfall")
    _try_move("T14_kadabra_shock_wave", "coverage", p9, 4, "signal-beam", "shock-wave")

    # Combined clean-accuracy / high-crit bundle
    t_bundle1 = _clone(p9)
    if "shadow-claw" in _legal_set("weavile"):
        t_bundle1[2]["moves"] = ["ice-punch", "brick-break", "night-slash", "shadow-claw"]
    if "night-slash" in _legal_set("heracross"):
        t_bundle1[5]["moves"] = ["megahorn", "brick-break", "night-slash", "earthquake"]
    t_bundle1[0]["moves"] = [m if m != "iron-tail" else ("waterfall" if "waterfall" in _legal_set("azurill") else m) for m in t_bundle1[0]["moves"]]
    raw_cands.append(("T15_crit_acc_bundle", "bundle", t_bundle1))

    t_bundle2 = _clone(p9)
    if "aerial-ace" in _legal_set("weavile"):
        t_bundle2[2]["moves"] = ["ice-punch", "brick-break", "night-slash", "aerial-ace"]
    if "rock-slide" in _legal_set("heracross"):
        t_bundle2[5]["moves"] = ["megahorn", "brick-break", "rock-slide", "earthquake"]
    raw_cands.append(("T16_high_acc_bundle", "bundle", t_bundle2))

    # 2. Lead / Ordering swaps (testing Azurill lead vs Slaking lead vs Weavile lead vs Marill lead)
    raw_cands.append(("T17_order_slaking_lead", "order", [_clone(p9)[i] for i in (1, 2, 5, 4, 3, 0)]))
    raw_cands.append(("T18_order_weavile_lead", "order", [_clone(p9)[i] for i in (2, 1, 5, 4, 3, 0)]))
    raw_cands.append(("T19_order_marill_lead", "order", [_clone(p9)[i] for i in (3, 1, 2, 5, 4, 0)]))

    # 3. Low-cost / high-crit species replacements (<=40 cost) + Phase 8 Rank #2
    raw_cands.append(("T20_p8_rank2_gallade", "archive_r2", _clone(p8_r2)))

    # Swap Marill (cost 2) -> Swinub (cost 2, ice-shard priority + eq/ice/rock) or Remoraid/Shellos/Buizel
    t_swin = _clone(p9)
    t_swin[3] = {"species": "swinub", "moves": ["ice-shard", "earthquake", "rock-slide", "ice-beam"]}
    raw_cands.append(("T21_marill_to_swinub", "species_swap", t_swin))

    # Swap Heracross (9) -> Gallade (9, leaf-blade + psycho-cut high-crit!)
    t_gal = _clone(p9)
    t_gal[5] = {"species": "gallade", "moves": ["brick-break", "earthquake", "leaf-blade", "psycho-cut"]}
    raw_cands.append(("T22_hera_to_gallade_crit", "species_swap", t_gal))

    # Swap Azurill (1) -> Ralts (1, thunderbolt/psychic/fire-punch/ice-punch) or Pichu (1)
    t_ral = _clone(p9)
    t_ral[0] = {"species": "ralts", "moves": ["psychic", "thunderbolt", "ice-punch", "fire-punch"]}
    raw_cands.append(("T23_azurill_to_ralts", "species_swap", t_ral))

    # Swap Azurill (1) + Marill (2) (3 pts) -> Starly (2) / Togepi / Gastly (4, if paired with cost-1 lead)?
    t_ab = _clone(p9)
    t_ab[3] = {"species": "machop", "moves": ["brick-break", "ice-punch", "earthquake", "rock-slide"]}
    raw_cands.append(("T24_marill_to_machop", "species_swap", t_ab))

    # Filter strictly legal teams (<=40 cost) and deduplicate signatures
    valid: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for name, cat, t in raw_cands:
        ok, errs = adapter.validate_team(t)
        if not ok:
            print(f"[Skip illegal candidate] {name}: {errs}")
            continue
        sig = "|".join(f"{m['species']}:{','.join(m['moves'])}" for m in t)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        valid.append({"name": name, "category": cat, "cost": adapter.team_cost(t), "team": t})
    return valid


def screen_team_challengers_stage_c(
    ev: Phase9_5Evaluator,
    banks: dict[str, dict[str, Any]],
    top_pol_name: str,
    top_pol_params: Phase9_5Params,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tasks 8 & 9: Screen all legal team challengers on training panel under P_A_frozen_p9 (and best policy challenger)."""
    blocks = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    t_seed = blocks["canonical_train_battle_seeds"]["start"]
    p_seed = blocks["public_valid_seeds"]["start"]

    cfgs_84 = [c for c in banks["training"]["configurations"] if c["config_index"] == 0]
    s_can_84 = [t_seed + c["roster_index"] * 4 for c in cfgs_84]
    s_b3_84 = [t_seed + 5000 + 2 * 250 + c["roster_index"] * 2 for c in cfgs_84]
    s_b6_84 = [t_seed + 5000 + 5 * 250 + c["roster_index"] * 2 for c in cfgs_84]
    s_pub_100 = [p_seed + i for i in range(100)]

    cfgs_b3 = [dict(c, behavior="B3_crit_aware", public_shuffle=False, config_id=f"{c['config_id']}:B3_crit_aware") for c in cfgs_84]
    cfgs_b6 = [dict(c, behavior="B6_defensive_switch", public_shuffle=False, config_id=f"{c['config_id']}:B6_defensive_switch") for c in cfgs_84]

    cands = build_targeted_team_challengers(ev.adapter)
    rows: list[dict[str, Any]] = []

    pol_specs = [("P9_frozen_champ", None)]
    if top_pol_name != "P_A_frozen_p9":
        pol_specs.append((top_pol_name, top_pol_params.to_dict()))

    for cand in cands:
        for pol_key, pdict in pol_specs:
            r_c0 = ev.run_batch(cand["team"], pol_key, pdict, "canonical", "C0", s_can_84, cfgs_84, category="stage_c_team")
            r_c3 = ev.run_batch(cand["team"], pol_key, pdict, "canonical", "C3", s_can_84, cfgs_84, category="stage_c_team")
            r_b3 = ev.run_batch(cand["team"], pol_key, pdict, "exp_behavior", "C3", s_b3_84, cfgs_b3, category="stage_c_team")
            r_b6 = ev.run_batch(cand["team"], pol_key, pdict, "exp_behavior", "C3", s_b6_84, cfgs_b6, category="stage_c_team")
            r_pub = ev.run_batch(cand["team"], pol_key, pdict, "exp_public", "C0", s_pub_100, public_variant="public", category="stage_c_team")

            m_c0 = compute_canonical_metrics(r_c0, cfgs_84, smooth_small_panel=True)
            m_c3 = compute_canonical_metrics(r_c3, cfgs_84, smooth_small_panel=True)
            m_b3 = compute_canonical_metrics(r_b3, cfgs_b3, smooth_small_panel=True)
            m_b6 = compute_canonical_metrics(r_b6, cfgs_b6, smooth_small_panel=True)
            m_pub = compute_public_metrics(r_pub)

            f_scr = (
                0.34 * m_pub["win_rate"]
                + 0.18 * m_c0["macro_mean"]
                + 0.24 * m_c3["macro_mean"]
                + 0.12 * m_b3["macro_mean"]
                + 0.12 * m_b6["macro_mean"]
            )
            rows.append({
                "candidate": cand["name"],
                "category": cand["category"],
                "cost": cand["cost"],
                "policy": pol_key,
                "species": "|".join(m["species"] for m in cand["team"]),
                "pub_c0_wr": m_pub["win_rate"],
                "c0_macro": m_c0["macro_mean"],
                "c3_macro": m_c3["macro_mean"],
                "b3_c3_macro": m_b3["macro_mean"],
                "b6_c3_macro": m_b6["macro_mean"],
                "f_screen": round(f_scr, 6),
                "fallbacks": m_c0["fallbacks"] + m_c3["fallbacks"] + m_b3["fallbacks"] + m_b6["fallbacks"] + m_pub["fallbacks"],
            })
            print(
                f"[Stage C Team] {cand['name']} ({pol_key}): F={f_scr:.4f} | "
                f"pub={m_pub['win_rate']:.2f} C0={m_c0['macro_mean']:.3f} C3={m_c3['macro_mean']:.3f} "
                f"B3@C3={m_b3['macro_mean']:.3f} B6@C3={m_b6['macro_mean']:.3f}"
            )

    rows.sort(key=lambda r: -r["f_screen"])
    _write_csv(PHASE9_5 / "team_challenger_comparison.csv", rows)
    json_atomic(PHASE9_5 / "checkpoints" / "stage_c_team_catalog.json", cands)
    return rows, cands


def main() -> None:
    budget = Phase9_5Budget()
    ev = Phase9_5Evaluator(budget=budget, max_workers=12)
    try:
        banks = ensure_p95_banks(ev.adapter)
        pol_rows, top_pol_name, top_pol_params = screen_policies_stage_c(ev, banks)
        team_rows, cands = screen_team_challengers_stage_c(ev, banks, top_pol_name, top_pol_params)
        json_atomic(PHASE9_5 / "checkpoints" / "stage_c_summary.json", {
            "top_policy_challenger": top_pol_name,
            "top_policy_params": top_pol_params.to_dict(),
            "top_5_policies": pol_rows[:5],
            "top_8_teams": team_rows[:8],
            "budget_used": budget.used,
            "budget_remaining": budget.remaining_total(),
        })
        print(json.dumps({
            "top_policy_challenger": top_pol_name,
            "top_5_policies": pol_rows[:5],
            "top_6_teams": team_rows[:6],
            "budget_used": budget.used,
            "budget_remaining": budget.remaining_total(),
        }, indent=2))
    finally:
        ev.close()


if __name__ == "__main__":
    main()
