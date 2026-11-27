"""Generate clean publication plots under plots/ directly from retained results/ summaries."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)

    # 1. Historical Progression (clearly separated across official_simulator vs updated_simulator)
    fig, ax = plt.subplots(figsize=(9.8, 5.0), dpi=170)
    # Historical milestones verified from phase reports & retained JSON/CSVs
    old_x = [0, 1]
    old_labels = ["Phase 2\n(GA Base, Public)", "Phase 3\n(P0 Champ, Public)"]
    old_pub = [72.80, 91.47]

    new_x = [2.4, 3.4, 4.4, 5.4]
    new_labels = ["Phase 7\n(P2 Policy Only)", "Phase 8\n(Co-opt Holdout)", "Phase 9\n(Large Val)", "Phase 9.6\n(Final Paired)"]
    new_pub = [59.50, 96.50, 96.20, 96.20]
    new_can = [73.59, 96.03, 96.68, 96.59]

    ax.plot(old_x, old_pub, marker="o", lw=2.3, color="#6c757d", label="Fair Public % (official_simulator f9153bec)")
    ax.axvline(1.7, color="#333333", ls="--", lw=1.4)
    ax.text(1.75, 62.5, "Simulator Engine Update\n(official -> updated 5ac5d8e1)\nNot directly cross-comparable", fontsize=8.3, color="#333333")
    ax.plot(new_x, new_pub, marker="s", lw=2.4, color="#1f77b4", label="Fair Public % (updated_simulator 5ac5d8e1)")
    ax.plot(new_x, new_can, marker="^", lw=2.4, color="#2ca02c", label="Canonical 84-Roster Macro % (updated_simulator)")
    ax.set_xticks(old_x + new_x)
    ax.set_xticklabels(old_labels + new_labels, fontsize=8.5)
    ax.set_ylim(50, 102)
    ax.set_ylabel("Win Rate (%)")
    ax.set_title("Historical Project Progression Across Simulator Regimes")
    for x, y in zip(old_x, old_pub):
        ax.text(x, y + 1.2, f"{y:.1f}%", ha="center", fontsize=8.3, color="#555555")
    for x, yp, yc in zip(new_x, new_pub, new_can):
        ax.text(x, yp - 2.6, f"{yp:.1f}%", ha="center", fontsize=8.3, color="#1f77b4")
        ax.text(x, yc + 1.2, f"{yc:.1f}%", ha="center", fontsize=8.3, color="#2ca02c")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "historical_progression.png")
    plt.close(fig)

    # 2. Evolutionary Fitness & Surrogate Grouped-CV Ranking Performance (Phase 8)
    gen_rows = _read_csv(RESULTS / "phase8" / "generation_history.csv")
    sur_rows = _read_csv(RESULTS / "phase8" / "surrogate_validation.csv")
    fig, (axG, axS) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=170)

    gx = [int(r["generation"]) for r in gen_rows]
    axG.plot(gx, [float(r["best_stage_c_F"]) * 100 for r in gen_rows], marker="o", lw=2.2, color="#1f77b4", label="Best Elite Fitness F (x100)")
    axG.plot(gx, [float(r["top10_mean_F"]) * 100 for r in gen_rows], marker="s", lw=2.0, ls="--", color="#ff7f0e", label="Top-10 Mean Fitness F (x100)")
    axG.set_xlabel("Evolutionary Generation")
    axG.set_ylabel("Objective F (x100)")
    axG.set_title("Phase 8 Surrogate-Assisted GA Progression")
    axG.grid(True, alpha=0.25)
    axG.legend(loc="lower right", fontsize=8.5)

    for model_name, col, mk in (
        ("baseline_analytical", "#7f7f7f", "x"),
        ("compact_ridge_5", "#ff7f0e", "^"),
        ("ridge_14", "#1f77b4", "o"),
        ("nonlinear_gbr", "#2ca02c", "s"),
    ):
        pts = [(int(r["n_samples"]), float(r["grouped_spearman"])) for r in sur_rows if r["model"] == model_name]
        if pts:
            axS.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, lw=2.0, color=col, label=model_name)
    axS.set_xlabel("Distinct Stage-C Teams (N)")
    axS.set_ylabel("GroupKFold Spearman Correlation (rho)")
    axS.set_title("Online Surrogate Ranking Quality (Grouped by Roster)")
    axS.set_ylim(0.45, 0.95)
    axS.grid(True, alpha=0.25)
    axS.legend(loc="lower right", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "evolution_and_surrogate.png")
    plt.close(fig)

    # 3. Critical-Hit Sensitivity & Adversarial Robustness (Phase 9 + Phase 9.6)
    sc_rows = _read_csv(RESULTS / "phase9_6" / "scenario_comparison.csv")
    adv9_rows = _read_csv(RESULTS / "phase9" / "adversarial_stress_results.csv")
    fig, (axC, axA) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=170)

    crit_order = ["C0_2520", "C1_1008", "C2_1008", "C4_1008", "C3_2520", "C5_stress_1008"]
    crit_labels = ["C0\nNominal", "C1\n1.2x", "C2\nFloor 0.20", "C4\nFlat 0.20", "C3\n+0.20", "C5*\n+0.2875"]
    sc_map = {r["scenario"]: r for r in sc_rows}
    cx = np.arange(len(crit_order))
    axC.bar(cx - 0.18, [float(sc_map[k]["wr_A"]) * 100 for k in crit_order], width=0.36, color="#1f77b4", label="Azurill (Selected A)")
    axC.bar(cx + 0.18, [float(sc_map[k]["wr_B"]) * 100 for k in crit_order], width=0.36, color="#ff7f0e", label="Ralts (Finalist B)")
    axC.set_xticks(cx)
    axC.set_xticklabels(crit_labels, fontsize=8.5)
    axC.set_ylim(88, 100)
    axC.set_ylabel("Canonical Win Rate (%)")
    axC.set_title("Phase 9.6 Paired Crit-Shift Sensitivity (*C5 Stress)")
    axC.legend(loc="lower left", fontsize=8.5)
    axC.grid(True, axis="y", alpha=0.25)

    adv_sorted = sorted(adv9_rows, key=lambda r: float(r["win_rate"]))
    ay = np.arange(len(adv_sorted))
    axA.barh(ay, [float(r["win_rate"]) * 100 for r in adv_sorted], color="#4c72b0")
    axA.set_yticks(ay)
    axA.set_yticklabels([r["stress_category"].replace("adv_", "") for r in adv_sorted], fontsize=8.5)
    axA.set_xlim(80, 100)
    axA.set_xlabel("Win Rate (%) across 300 Stress Battles")
    axA.set_title("Phase 9 Adversarial Stress Suites (Finalist A)")
    for yi, r in enumerate(adv_sorted):
        axA.text(float(r["win_rate"]) * 100 + 0.3, yi, f"{float(r['win_rate'])*100:.1f}%", va="center", fontsize=8.2)
    axA.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "crit_and_adversarial.png")
    plt.close(fig)

    # 4. Final Azurill vs Ralts Comparison + Custom vs P0 Default Policy Gain (Phase 9.6)
    p96_pair = _read_csv(RESULTS / "phase9_6" / "paired_comparison.csv")
    bon_rows = _read_csv(RESULTS / "phase9_6" / "bonus_comparison.csv")
    fig, (axP, axB) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=170)

    strata = ["public_2000", "C0_2520", "C3_2520", "C2_1008", "C4_1008", "B_adv_1008", "B_adv:B6_defensive_switch", "B_adv:B8_bounded_two_ply"]
    s_lbl = ["Public (2k)", "C0 (2.5k)", "C3 (2.5k)", "C2 (1k)", "C4 (1k)", "B_adv (1k)", "B6 Switch", "B8 2-Ply"]
    pmap = {r["stratum"]: r for r in p96_pair}
    py = np.arange(len(strata))
    deltas = [float(pmap[k]["delta_B_minus_A"]) * 100 for k in strata]
    err_lo = [deltas[i] - float(pmap[k]["ci95_cluster_lo"]) * 100 for i, k in enumerate(strata)]
    err_hi = [float(pmap[k]["ci95_cluster_hi"]) * 100 - deltas[i] for i, k in enumerate(strata)]
    colors = ["#2ca02c" if d > 0 else "#d62728" for d in deltas]
    axP.barh(py, deltas, xerr=[err_lo, err_hi], color=colors, alpha=0.85, capsize=3)
    axP.axvline(0.0, color="black", lw=1.0)
    axP.set_yticks(py)
    axP.set_yticklabels(s_lbl, fontsize=8.5)
    axP.set_xlabel("Paired Difference (Ralts - Azurill, percentage points, 95% CI)")
    axP.set_title("Phase 9.6 Head-to-Head Difference (Right=Ralts, Left=Azurill)")
    axP.grid(True, axis="x", alpha=0.25)

    bx = np.arange(3)
    b_strata = ["public_1000", "C0_840", "C3_840"]
    b_lbl = ["Official Public\n(n=1,000)", "Canonical C0\n(n=840)", "Canonical C3\n(n=840)"]
    bmap = {(r["finalist"], r["stratum"]): r for r in bon_rows}
    w = 0.25
    axB.bar(bx - w, [float(bmap[("A_azurill", s)]["p0_wr"]) * 100 for s in b_strata], width=w, color="#8c8c8c", label="Azurill + P0 Default")
    axB.bar(bx, [float(bmap[("A_azurill", s)]["custom_wr"]) * 100 for s in b_strata], width=w, color="#1f77b4", label="Azurill + Final Custom Policy")
    axB.bar(bx + w, [float(bmap[("B_ralts", s)]["custom_wr"]) * 100 for s in b_strata], width=w, color="#ff7f0e", alpha=0.8, label="Ralts + Final Custom Policy")
    axB.set_xticks(bx)
    axB.set_xticklabels(b_lbl, fontsize=8.5)
    axB.set_ylim(75, 101)
    axB.set_ylabel("Win Rate (%)")
    axB.set_title("Custom Policy Gain Over Same-Team Default P0")
    for xi, s in enumerate(b_strata):
        d = float(bmap[("A_azurill", s)]["custom_minus_p0"]) * 100
        axB.text(xi, float(bmap[("A_azurill", s)]["custom_wr"]) * 100 + 0.5, f"+{d:.1f} pp\nvs P0", ha="center", fontsize=7.8, color="#1f77b4", fontweight="bold")
    axB.legend(loc="lower right", fontsize=8.0)
    axB.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "azurill_vs_ralts_and_bonus.png")
    plt.close(fig)

    # 5. Canonical 84-Roster Performance Distribution (Phase 9 100 battles/roster)
    r9_rows = _read_csv(RESULTS / "phase9" / "roster_performance.csv")
    wrs = [float(r["win_rate"]) * 100 for r in r9_rows]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=170)
    bins = np.arange(82.5, 102.5, 2.5)
    ax.hist(wrs, bins=bins, color="#1f77b4", edgecolor="white", alpha=0.88)
    ax.axvline(float(np.mean(wrs)), color="#d62728", ls="--", lw=1.8, label=f"Mean = {np.mean(wrs):.2f}%")
    ax.axvline(min(wrs), color="#ff7f0e", ls=":", lw=1.8, label=f"Worst Roster = {min(wrs):.1f}%")
    ax.set_xlabel("Roster Win Rate (%, n=100 battles per roster)")
    ax.set_ylabel("Count of Canonical 6-of-9 Rosters (total=84)")
    ax.set_title("Phase 9 Final Champion Across All 84 Canonical Rosters (8,400 Battles)")
    ax.legend(loc="upper left", fontsize=9.0)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "canonical_roster_dist.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
