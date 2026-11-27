"""Phase 9.6 infrastructure: Task 1 finalist verification, disjoint seed manifest,
budget ledger (<=30,000 invocations, <=1,800s), and predeclared cluster-aware selection rules.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.phase7_canonical import ORDERS, STRONG_FAMILIES, _axis_rng, _choose_moves, _order_team, enumerate_rosters
from src.phase7_common import json_atomic
from src.phase8_canonical import P8_BEHAVIORS
from src.phase8_common import PHASE8_SEED_MANIFEST, sha256_file
from src.phase9_5_common import CRIT_WEIGHTS_ALT, CRIT_WEIGHTS_PRIMARY, FROZEN_PHASE9_POLICY_SHA256, PHASE9_5_SEED_MANIFEST
from src.phase9_common import PHASE9_SEED_MANIFEST
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, UpdatedEngineAdapter, digest, ensure_updated_imports, verify_updated_integrity

ROOT = Path(__file__).resolve().parents[1]
PHASE9 = ROOT / "results" / "phase9"
PHASE9_5 = ROOT / "results" / "phase9_5"
PHASE9_6 = ROOT / "results" / "phase9_6"

MAX_PHASE9_6_INVOCATIONS = 30_000
MAX_PHASE9_6_SECONDS = 1_800  # 30 minutes hard cap

FINALIST_A_EXPECTED_TEAM_SHA256 = "83e2c172f130ad37d6c7bad0c9618d4a4c8a40ad22a68e2fdd76dcd2c5cf197c"
FINALIST_B_EXPECTED_TEAM_SHA256 = "a14b9bc6ef9c282971a065bded1cb24ef2a260749d74e3635a9f491ba1d53c87"

PHASE9_6_SEED_MANIFEST: dict[str, Any] = {
    "schema_version": 1,
    "phase": "9.6",
    "engine_hash": UPDATED_ENGINE_HASH,
    "sealed_excluded_ranges": {
        "phase3_to_6": "80000..1801175",
        "phase7": "2000000..2720999",
        "phase8": "3000000..3729999",
        "phase9": "4000000..4999999",
        "phase9_5": "5000000..5609999",
    },
    "phase9_6_disjoint_blocks": {
        "public_paired_2000": {"start": 6000000, "end": 6001999},
        "canonical_bank_gen_seed": 6100001,
        "c0_paired_2520": {"start": 6110000, "end": 6112519},
        "c3_paired_2520": {"start": 6120000, "end": 6122519},
        "c1_paired_1008": {"start": 6130000, "end": 6131007},
        "c2_paired_1008": {"start": 6140000, "end": 6141007},
        "c4_paired_1008": {"start": 6150000, "end": 6151007},
        "adv_paired_1008": {"start": 6160000, "end": 6161007},
        "c5_stress_1008": {"start": 6170000, "end": 6171007},
        "sandbox_parity_120": {"start": 6500000, "end": 6500119},
    },
}

PREDECLARED_SELECTION_SPEC: dict[str, Any] = {
    "primary_objective": "F_robust = 0.34*P_pub + 0.44*sum(w_s * C_s for s in C0..C4) + 0.22*(0.85*B_mean + 0.15*B_worst)",
    "canonical_c_formula": "C_s = 0.85*macro_mean + 0.10*q10_roster + 0.05*worst_roster",
    "primary_crit_weights": CRIT_WEIGHTS_PRIMARY,
    "alt_crit_weights": CRIT_WEIGHTS_ALT,
    "adversarial_behaviors_in_B": ["B6_defensive_switch", "B3_crit_aware", "B5_priority_ambush", "B8_bounded_two_ply"],
    "selection_rule": (
        "Select B (Ralts) iff: (1) delta_F_robust = F_robust(B) - F_robust(A) >= +0.0020 AND "
        "P_roster_pub_boot(F_robust(B) > F_robust(A)) >= 0.95 (paired 95% CI lower bound > 0); "
        "(2) no material official public regression: delta_P_pub >= -0.005 AND paired 95% CI lower bound >= -0.015; "
        "(3) bonus eligibility verified vs P0. Otherwise retain safer historical champion A (Azurill)."
    ),
}


def verify_p96_disjoint_seeds() -> dict[str, Any]:
    from src.phase7_common import SEED_MANIFEST as P7

    p96 = PHASE9_6_SEED_MANIFEST["phase9_6_disjoint_blocks"]
    prior = [
        ("phase7", P7.get("phase7_disjoint_blocks", {})),
        ("phase8", PHASE8_SEED_MANIFEST.get("phase8_disjoint_blocks", {})),
        ("phase9", PHASE9_SEED_MANIFEST.get("phase9_disjoint_blocks", {})),
        ("phase9_5", PHASE9_5_SEED_MANIFEST.get("phase9_5_disjoint_blocks", {})),
    ]
    overlaps = []
    for k96, v96 in p96.items():
        if not isinstance(v96, dict) or "start" not in v96:
            continue
        for pname, blocks in prior:
            for kp, vp in blocks.items():
                if not isinstance(vp, dict) or "start" not in vp:
                    continue
                if max(v96["start"], vp["start"]) <= min(v96["end"], vp["end"]):
                    overlaps.append({"p96": k96, "prior_phase": pname, "prior_key": kp})
    out = {**PHASE9_6_SEED_MANIFEST, "verification": {"disjoint_verified": len(overlaps) == 0, "overlaps": overlaps}}
    PHASE9_6.mkdir(parents=True, exist_ok=True)
    json_atomic(PHASE9_6 / "seed_manifest.json", out)
    return out["verification"]


def verify_task1_finalists() -> dict[str, Any]:
    """Task 1: Verify both finalists' hashes, exact 1-slot diff, legality, policy byte identity, and engine integrity."""
    eng = verify_updated_integrity()
    private_present = (UPDATED_DIR / "variants_private").exists()

    team_a_path = PHASE9 / "final_team.json"
    team_b_path = PHASE9_5 / "final_team.json"
    pol_a_path = PHASE9 / "final_policy.py"
    pol_b_path = PHASE9_5 / "final_policy.py"

    ha = sha256_file(team_a_path)
    hb = sha256_file(team_b_path)
    pa_h = sha256_file(pol_a_path)
    pb_h = sha256_file(pol_b_path)
    assert ha == FINALIST_A_EXPECTED_TEAM_SHA256, f"A hash mismatch: {ha}"
    assert hb == FINALIST_B_EXPECTED_TEAM_SHA256, f"B hash mismatch: {hb}"
    assert pa_h == FROZEN_PHASE9_POLICY_SHA256 and pb_h == FROZEN_PHASE9_POLICY_SHA256, "Policy SHA mismatch"

    team_a = json.loads(team_a_path.read_text(encoding="utf-8"))["team"]
    team_b = json.loads(team_b_path.read_text(encoding="utf-8"))["team"]

    diffs = []
    for idx, (ma, mb) in enumerate(zip(team_a, team_b)):
        if ma != mb:
            diffs.append({"slot": idx, "A": ma, "B": mb})
    assert len(diffs) == 1 and diffs[0]["slot"] == 0, f"Unexpected team diff: {diffs}"

    ensure_updated_imports()
    from engine.policy import check_policy_file

    adapter = UpdatedEngineAdapter(cache_path=PHASE9_6 / "_init_unused.sqlite", verify=False)
    try:
        ok_a, errs_a = adapter.validate_team(team_a)
        ok_b, errs_b = adapter.validate_team(team_b)
        cost_a = adapter.team_cost(team_a)
        cost_b = adapter.team_cost(team_b)
    finally:
        adapter.close()
    (PHASE9_6 / "_init_unused.sqlite").unlink(missing_ok=True)

    assert ok_a and ok_b and cost_a == 40 and cost_b == 40
    chk = check_policy_file(pol_a_path, sandbox=True)
    assert chk["valid"], f"Policy check failed: {chk}"

    res = {
        "engine_integrity": eng,
        "private_variants_present": private_present,
        "private_variants_accessed": False,
        "policy_sha256": pa_h,
        "policy_bytes": pol_a_path.stat().st_size,
        "policy_byte_identical_A_and_B": pa_h == pb_h,
        "policy_check": chk,
        "finalist_A": {"name": "A_azurill", "sha256": ha, "legal": ok_a, "errors": errs_a, "cost": cost_a, "team": team_a},
        "finalist_B": {"name": "B_ralts", "sha256": hb, "legal": ok_b, "errors": errs_b, "cost": cost_b, "team": team_b},
        "exact_team_diffs": diffs,
    }
    json_atomic(PHASE9_6 / "checkpoints" / "task1_verification.json", res)
    return res


def generate_p96_paired_bank(adapter: UpdatedEngineAdapter) -> dict[str, Any]:
    """Generate fresh disjoint 84-roster x 5-config (=420 configs) paired bank for Phase 9.6."""
    path = PHASE9_6 / "canonical_banks" / "paired_bank_manifest.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    ensure_updated_imports()
    from engine.cynthia import CYNTHIA_PUBLIC_TEAM

    gen_seed = PHASE9_6_SEED_MANIFEST["phase9_6_disjoint_blocks"]["canonical_bank_gen_seed"]
    intel_path = ROOT / "results" / "phase4" / "canonical_movesets.json"
    intelligence = json.loads(intel_path.read_text(encoding="utf-8")) if intel_path.is_file() else None

    cpr = 5
    configs = []
    for ri, roster in enumerate(enumerate_rosters()):
        picks = []
        for axis, values in (
            ("moveset_family", STRONG_FAMILIES),
            ("behavior", P8_BEHAVIORS),
            ("team_order", ORDERS),
        ):
            vals = list(values)
            rng = _axis_rng(gen_seed + ri * 4099, roster, f"p96-{axis}")
            rng.shuffle(vals)
            picks.append([vals[i % len(vals)] for i in range(cpr)])

        for ci, (family, behavior, order) in enumerate(zip(*picks)):
            move_rng = _axis_rng(gen_seed + ri * 4099 + ci * 31, roster, "p96-moves")
            team = [{"species": s, "moves": _choose_moves(adapter.data, s, family, move_rng, intelligence)} for s in roster]
            order_rng = _axis_rng(gen_seed + ri * 4099 + ci * 31, roster, "p96-order")
            team = _order_team(adapter.data, CYNTHIA_PUBLIC_TEAM, team, order, order_rng)
            param_rng = _axis_rng(gen_seed + ri * 4099 + ci * 31, roster, "p96-params")
            params = {
                "accuracy_weight": round(param_rng.uniform(0.80, 1.45), 4),
                "ko_bonus": round(param_rng.uniform(45.0, 110.0), 3),
                "mixed_accuracy_weight": round(param_rng.uniform(0.65, 1.15), 4),
            }
            cid = digest({"phase": "9.6", "seed": gen_seed, "roster": roster, "cell": (family, behavior, order), "index": ci})[:10]
            configs.append({
                "config_id": f"p96-r{ri:02d}-c{ci:02d}-{cid}",
                "roster_index": ri,
                "config_index": ci,
                "roster": list(roster),
                "team": team,
                "moveset_family": family,
                "behavior": behavior,
                "behavior_params": params,
                "order_family": order,
                "generator_seed": gen_seed,
                "synthetic": True,
                "public_shuffle": behavior.endswith("_l6"),
                "engine_hash": UPDATED_ENGINE_HASH,
            })

    manifest = {
        "bank": "phase9_6_paired",
        "generator_seed": gen_seed,
        "roster_count": 84,
        "configurations_per_roster": cpr,
        "configuration_count": len(configs),
        "engine_hash": UPDATED_ENGINE_HASH,
        "configurations": configs,
    }
    manifest["hash"] = digest({k: v for k, v in manifest.items() if k != "hash"})
    json_atomic(path, manifest)
    return manifest


class Phase9_6Budget:
    """Persistent ledger enforcing <=30,000 invocations and <=1,800s wall clock."""

    def __init__(self, limit: int = MAX_PHASE9_6_INVOCATIONS, seconds_limit: int = MAX_PHASE9_6_SECONDS, path: Path | None = None):
        self.limit = int(limit)
        self.seconds_limit = int(seconds_limit)
        self.path = path or (PHASE9_6 / "simulation_ledger.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        if self.path.is_file():
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            self.used = int(doc.get("invocations", 0))
            self.cache_hits = int(doc.get("cache_hits", 0))
            self.started_unix = float(doc.get("started_unix", now))
            self.elapsed_seconds = float(doc.get("elapsed_seconds", 0.0))
            self.by_category: dict[str, int] = dict(doc.get("by_category", {}))
            self.stopped_reason: str | None = doc.get("stopped_reason")
        else:
            self.used = 0
            self.cache_hits = 0
            self.started_unix = now
            self.elapsed_seconds = 0.0
            self.by_category = {}
            self.stopped_reason = None
            self._save()

    def _save(self) -> None:
        self.elapsed_seconds = max(self.elapsed_seconds, time.time() - self.started_unix)
        json_atomic(self.path, {
            "engine_hash": UPDATED_ENGINE_HASH,
            "invocations": self.used,
            "limit": self.limit,
            "remaining": max(0, self.limit - self.used),
            "cache_hits": self.cache_hits,
            "started_unix": self.started_unix,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "seconds_limit": self.seconds_limit,
            "remaining_seconds": round(max(0.0, self.seconds_limit - self.elapsed_seconds), 2),
            "stopped_reason": self.stopped_reason,
            "by_category": self.by_category,
            "updated_unix": time.time(),
        })

    def record_cache_hits(self, count: int) -> None:
        if count > 0:
            self.cache_hits += int(count)
            self._save()

    def reserve(self, count: int, category: str = "eval") -> None:
        self.elapsed_seconds = max(self.elapsed_seconds, time.time() - self.started_unix)
        if self.elapsed_seconds > self.seconds_limit:
            self.stopped_reason = f"wall_clock_limit_reached ({self.elapsed_seconds:.1f}s)"
            self._save()
            raise RuntimeError(self.stopped_reason)
        if self.used + count > self.limit:
            self.stopped_reason = f"invocation_limit_reached ({self.used} + {count} > {self.limit})"
            self._save()
            raise RuntimeError(self.stopped_reason)
        self.used += int(count)
        self.by_category[category] = self.by_category.get(category, 0) + int(count)
        self._save()
