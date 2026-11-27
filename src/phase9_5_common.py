"""Phase 9.5 shared infrastructure: frozen baseline verification, disjoint seed manifest,
budget accounting (<=80,000 invocations, >=25% reserve), and predeclared robust objectives.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.phase7_common import SEED_MANIFEST as PHASE7_SEEDS, json_atomic
from src.phase8_common import PHASE8_SEED_MANIFEST, compute_canonical_metrics, compute_public_metrics, sha256_file
from src.phase9_common import PHASE9_SEED_MANIFEST
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, digest, ensure_updated_imports

ROOT = Path(__file__).resolve().parents[1]
PHASE9 = ROOT / "results" / "phase9"
PHASE9_5 = ROOT / "results" / "phase9_5"

MAX_PHASE9_5_INVOCATIONS = 80_000
MAX_PHASE9_5_SECONDS = 5_400  # 90 minutes hard cap
RESERVE_FRACTION = 0.25       # >= 20,000 invocations reserved for Stage D/E/F final validation & reliability

FROZEN_PHASE9_TEAM_SHA256 = "83e2c172f130ad37d6c7bad0c9618d4a4c8a40ad22a68e2fdd76dcd2c5cf197c"
FROZEN_PHASE9_POLICY_SHA256 = "ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea"

# Predeclared robust objective scenario weightings over plausible crit shifts (C5 excluded from primary as extreme stress)
CRIT_WEIGHTS_PRIMARY: dict[str, float] = {
    "C0": 0.15,
    "C1": 0.20,
    "C2": 0.20,
    "C3": 0.30,
    "C4": 0.15,
}
CRIT_WEIGHTS_ALT: dict[str, dict[str, float]] = {
    "uniform_plausible": {"C1": 0.25, "C2": 0.25, "C3": 0.25, "C4": 0.25},
    "nominal_only": {"C0": 1.0},
    "additive_heavy": {"C2": 0.20, "C3": 0.50, "C4": 0.30},
}

PHASE9_5_SEED_MANIFEST: dict[str, Any] = {
    "schema_version": 1,
    "phase": "9.5",
    "engine_hash": UPDATED_ENGINE_HASH,
    "sealed_excluded_ranges": {
        "phase3": "80000..135999",
        "phase4": "410001..1801175",
        "phase6": "600101..1000199",
        "phase7": "2000000..2720999",
        "phase8": "3000000..3729999",
        "phase9": "4000000..4999999",
    },
    "phase9_5_disjoint_blocks": {
        "crit_verification": {"start": 5000000, "end": 5009999},
        "reproduction_canonical": {"start": 5100000, "end": 5109999},
        "reproduction_public": {"start": 5110000, "end": 5119999},
        "canonical_train_bank_gen_seed": 5200001,
        "canonical_train_battle_seeds": {"start": 5210000, "end": 5299999},
        "canonical_valid_bank_gen_seed": 5300003,
        "canonical_valid_battle_seeds": {"start": 5310000, "end": 5399999},
        "canonical_holdout_bank_gen_seed": 5400007,
        "canonical_holdout_battle_seeds": {"start": 5410000, "end": 5499999, "sealed_until_final": True},
        "public_valid_seeds": {"start": 5500000, "end": 5509999},
        "public_holdout_seeds": {"start": 5510000, "end": 5519999, "sealed_until_final": True},
        "sandbox_reliability_seeds": {"start": 5600000, "end": 5609999},
    },
}


def verify_disjoint_seeds() -> dict[str, Any]:
    """Verify Phase 9.5 seed blocks have zero overlap with Phases 7, 8, and 9."""
    p95 = PHASE9_5_SEED_MANIFEST["phase9_5_disjoint_blocks"]
    prior_sources = [
        ("phase7", PHASE7_SEEDS.get("phase7_disjoint_blocks", {})),
        ("phase8", PHASE8_SEED_MANIFEST.get("phase8_disjoint_blocks", {})),
        ("phase9", PHASE9_SEED_MANIFEST.get("phase9_disjoint_blocks", {})),
    ]
    overlaps: list[dict[str, Any]] = []
    for k95, v95 in p95.items():
        if not isinstance(v95, dict) or "start" not in v95:
            continue
        for pname, blocks in prior_sources:
            for kp, vp in blocks.items():
                if not isinstance(vp, dict) or "start" not in vp:
                    continue
                if max(v95["start"], vp["start"]) <= min(v95["end"], vp["end"]):
                    overlaps.append({"p95": k95, "prior_phase": pname, "prior_key": kp})
    res = {
        "disjoint_verified": len(overlaps) == 0,
        "overlaps": overlaps,
        "phase9_5_range": "5000000..5609999",
    }
    PHASE9_5.mkdir(parents=True, exist_ok=True)
    json_atomic(PHASE9_5 / "seed_manifest.json", {**PHASE9_5_SEED_MANIFEST, "verification": res})
    return res


def freeze_phase9_baseline() -> dict[str, Any]:
    """Verify and snapshot immutable copies of the frozen Phase 9 champion into results/phase9_5/frozen/."""
    PHASE9_5.mkdir(parents=True, exist_ok=True)
    frozen_dir = PHASE9_5 / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)

    team_src = PHASE9 / "final_team.json"
    pol_src = PHASE9 / "final_policy.py"
    def_src = PHASE9 / "final_default_team.json"

    team_hash = sha256_file(team_src)
    pol_hash = sha256_file(pol_src)
    def_hash = sha256_file(def_src)

    if team_hash != FROZEN_PHASE9_TEAM_SHA256:
        raise RuntimeError(f"Phase 9 team hash mismatch: {team_hash} != {FROZEN_PHASE9_TEAM_SHA256}")
    if pol_hash != FROZEN_PHASE9_POLICY_SHA256:
        raise RuntimeError(f"Phase 9 policy hash mismatch: {pol_hash} != {FROZEN_PHASE9_POLICY_SHA256}")

    for src_file in (team_src, pol_src, def_src):
        shutil.copy2(src_file, frozen_dir / src_file.name)

    manifest = {
        "engine_hash_expected": UPDATED_ENGINE_HASH,
        "private_variants_inspected": False,
        "frozen_files": {
            "final_team.json": {"sha256": team_hash, "bytes": team_src.stat().st_size},
            "final_policy.py": {"sha256": pol_hash, "bytes": pol_src.stat().st_size},
            "final_default_team.json": {"sha256": def_hash, "bytes": def_src.stat().st_size},
        },
        "predeclared_primary_crit_weights": CRIT_WEIGHTS_PRIMARY,
        "predeclared_alt_crit_weights": CRIT_WEIGHTS_ALT,
        "predeclared_f_robust_formula": (
            "F_robust = 0.34*P_pub + 0.44*sum(w_s * C_s for s in C0..C4) + 0.22*(0.85*B_mean + 0.15*B_worst), "
            "where C_s = 0.85*macro_mean + 0.10*q10_roster + 0.05*worst_roster"
        ),
    }
    json_atomic(PHASE9_5 / "frozen_champion_manifest.json", manifest)
    return manifest


class Phase9_5Budget:
    """Persistent atomic budget ledger enforcing <=80,000 invocations and <=5,400s wall clock."""

    def __init__(
        self,
        limit: int = MAX_PHASE9_5_INVOCATIONS,
        seconds_limit: int = MAX_PHASE9_5_SECONDS,
        path: Path | None = None,
    ):
        self.limit = int(limit)
        self.seconds_limit = int(seconds_limit)
        self.path = path or (PHASE9_5 / "simulation_ledger.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        if self.path.is_file():
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            self.used = int(doc.get("invocations", 0))
            self.cache_hits = int(doc.get("cache_hits", 0))
            self.surrogate_screens = int(doc.get("surrogate_screens", 0))
            self.started_unix = float(doc.get("started_unix", now))
            self.elapsed_seconds = float(doc.get("elapsed_seconds", 0.0))
            self.by_category: dict[str, int] = dict(doc.get("by_category", {}))
            self.stopped_reason: str | None = doc.get("stopped_reason")
        else:
            self.used = 0
            self.cache_hits = 0
            self.surrogate_screens = 0
            self.started_unix = now
            self.elapsed_seconds = 0.0
            self.by_category = {}
            self.stopped_reason = None
            self._save()

    def _save(self) -> None:
        self.elapsed_seconds = max(self.elapsed_seconds, time.time() - self.started_unix)
        json_atomic(
            self.path,
            {
                "engine_hash": UPDATED_ENGINE_HASH,
                "invocations": self.used,
                "limit": self.limit,
                "remaining": max(0, self.limit - self.used),
                "reserve_target": int(self.limit * RESERVE_FRACTION),
                "cache_hits": self.cache_hits,
                "surrogate_screens": self.surrogate_screens,
                "started_unix": self.started_unix,
                "elapsed_seconds": round(self.elapsed_seconds, 2),
                "seconds_limit": self.seconds_limit,
                "remaining_seconds": round(max(0.0, self.seconds_limit - self.elapsed_seconds), 2),
                "stopped_reason": self.stopped_reason,
                "by_category": self.by_category,
                "updated_unix": time.time(),
            },
        )

    def remaining_for_search(self, reserve: int = int(MAX_PHASE9_5_INVOCATIONS * RESERVE_FRACTION)) -> int:
        return max(0, (self.limit - reserve) - self.used)

    def remaining_total(self) -> int:
        return max(0, self.limit - self.used)

    def record_cache_hits(self, count: int) -> None:
        if count > 0:
            self.cache_hits += int(count)
            self._save()

    def record_surrogate_screens(self, count: int) -> None:
        if count > 0:
            self.surrogate_screens += int(count)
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


def canonical_c_score(canon_metrics: dict[str, Any]) -> float:
    m = float(canon_metrics.get("macro_mean", 0.0))
    q10 = float(canon_metrics.get("q10_roster", 0.0))
    w = float(canon_metrics.get("worst_roster", 0.0))
    return 0.85 * m + 0.10 * q10 + 0.05 * w


def compute_f_robust(
    public_wr: float,
    scenario_c_scores: dict[str, float],
    behavior_wrs: dict[str, float] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute predeclared F_robust and sensitivity under alternative weightings."""
    w_primary = weights or CRIT_WEIGHTS_PRIMARY
    denom = sum(w_primary[k] for k in w_primary if k in scenario_c_scores) or 1.0
    crit_agg = sum(w_primary[k] * scenario_c_scores[k] for k in w_primary if k in scenario_c_scores) / denom

    if behavior_wrs:
        b_vals = list(behavior_wrs.values())
        b_mean = sum(b_vals) / len(b_vals)
        b_worst = min(b_vals)
        b_agg = 0.85 * b_mean + 0.15 * b_worst
        f_full = 0.34 * public_wr + 0.44 * crit_agg + 0.22 * b_agg
    else:
        b_mean = crit_agg
        b_worst = crit_agg
        b_agg = crit_agg
        f_full = 0.34 * public_wr + 0.66 * crit_agg

    out: dict[str, float] = {
        "F_robust": round(f_full, 6),
        "public_wr": round(public_wr, 6),
        "crit_agg": round(crit_agg, 6),
        "behavior_mean": round(b_mean, 6),
        "behavior_worst": round(b_worst, 6),
        "behavior_agg": round(b_agg, 6),
    }
    for alt_name, alt_w in CRIT_WEIGHTS_ALT.items():
        d2 = sum(alt_w[k] for k in alt_w if k in scenario_c_scores)
        if d2 > 0:
            ca2 = sum(alt_w[k] * scenario_c_scores[k] for k in alt_w if k in scenario_c_scores) / d2
            out[f"F_{alt_name}"] = round(0.34 * public_wr + (0.44 * ca2 + 0.22 * b_agg if behavior_wrs else 0.66 * ca2), 6)
    return out
