"""Phase 8 shared infrastructure: Task 1 audit, budget ledger, seed manifest, objective F."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.phase7_common import SEED_MANIFEST as PHASE7_SEEDS, json_atomic
from src.updated_engine import UPDATED_DIR, UPDATED_ENGINE_HASH, EngineIsolationError, ensure_updated_imports

ROOT = Path(__file__).resolve().parents[1]
PHASE8 = ROOT / "results" / "phase8"

MAX_PHASE8_INVOCATIONS = 150_000
MAX_PHASE8_SECONDS = 7_200  # 120 minutes
RESERVE_FRACTION = 0.20     # 30,000 invocations reserved for validation/holdout/reliability

PHASE8_SEED_MANIFEST = {
    "schema_version": 2,
    "engine_hash": UPDATED_ENGINE_HASH,
    "sealed_excluded_ranges": {
        "phase3": "80000..135999 (holdout 100000..109999)",
        "phase4": "410001, 520003, 630007, 740000..1801175",
        "phase6": "600101, 610000..610083, 1000000..1000199",
        "phase7": "2000000..2720999",
    },
    "phase8_disjoint_blocks": {
        "diagnostic_smoke": {"start": 3000000, "end": 3009999},
        "canonical_train_bank_gen_seed": 3100001,
        "canonical_train_battle_seeds": {"start": 3200000, "end": 3299999},
        "canonical_valid_bank_gen_seed": 3300003,
        "canonical_valid_battle_seeds": {"start": 3400000, "end": 3499999},
        "canonical_holdout_bank_gen_seed": 3500007,
        "canonical_holdout_battle_seeds": {"start": 3600000, "end": 3699999, "sealed_until_final": True},
        "public_train_seeds": {"start": 3700000, "end": 3709999},
        "public_valid_seeds": {"start": 3710000, "end": 3719999},
        "public_holdout_seeds": {"start": 3720000, "end": 3729999, "sealed_until_final": True},
    },
}


def write_phase8_seed_manifest() -> Path:
    PHASE8.mkdir(parents=True, exist_ok=True)
    path = PHASE8 / "seed_manifest.json"
    json_atomic(path, PHASE8_SEED_MANIFEST)
    return path


class Phase8Budget:
    """Persistent atomic budget & cache-hit / surrogate-screen accounting for Phase 8."""

    def __init__(
        self,
        limit: int = MAX_PHASE8_INVOCATIONS,
        seconds_limit: int = MAX_PHASE8_SECONDS,
        path: Path | None = None,
    ):
        self.limit = int(limit)
        self.seconds_limit = int(seconds_limit)
        self.path = path or (PHASE8 / "simulation_ledger.json")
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

    def remaining_for_search(self, reserve: int = int(MAX_PHASE8_INVOCATIONS * RESERVE_FRACTION)) -> int:
        return max(0, (self.limit - reserve) - self.used)

    def time_remaining(self) -> float:
        self.elapsed_seconds = time.time() - self.started_unix
        return max(0.0, self.seconds_limit - self.elapsed_seconds)

    def record_cache_hits(self, count: int) -> None:
        if count > 0:
            self.cache_hits += int(count)
            self._save()

    def record_surrogate_screens(self, count: int) -> None:
        if count > 0:
            self.surrogate_screens += int(count)
            self._save()

    def reserve(self, count: int, category: str = "eval") -> None:
        self.elapsed_seconds = time.time() - self.started_unix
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


def compute_canonical_metrics(
    rows: list[dict[str, Any]],
    configs: list[dict[str, Any]],
    smooth_small_panel: bool = False,
) -> dict[str, Any]:
    """Compute canonical macro, Q10, worst roster, avg winning turns, and fallbacks."""
    n = len(rows)
    if n == 0:
        return {"battles": 0, "wins": 0, "win_rate": 0.0, "macro_mean": 0.0, "q10_roster": 0.0, "worst_roster": 0.0}

    wins = sum(1 for r in rows if r["result"] == "win")
    win_turns = [r["turns"] for r in rows if r["result"] == "win"]
    fallbacks = sum(int(r.get("fallback_count", 0)) for r in rows)

    by_roster: dict[str, list[float]] = defaultdict(list)
    by_behavior: dict[str, list[float]] = defaultdict(list)
    by_family: dict[str, list[float]] = defaultdict(list)
    for r, c in zip(rows, configs):
        w = 1.0 if r["result"] == "win" else 0.0
        by_roster["|".join(sorted(c["roster"]))].append(w)
        by_behavior[c["behavior"]].append(w)
        by_family[c["moveset_family"]].append(w)

    raw_rates = sorted(sum(v) / len(v) for v in by_roster.values())
    if smooth_small_panel and all(len(v) <= 2 for v in by_roster.values()):
        # Laplace smoothing avoids noisy binary 0/1 jumps on 1-battle/roster quick screens
        tail_rates = sorted((sum(v) + 0.25) / (len(v) + 0.5) for v in by_roster.values())
    else:
        tail_rates = raw_rates

    macro = sum(raw_rates) / len(raw_rates) if raw_rates else 0.0
    pos = 0.10 * (len(tail_rates) - 1)
    lo = int(pos)
    hi = min(len(tail_rates) - 1, lo + 1)
    q10 = tail_rates[lo] + (tail_rates[hi] - tail_rates[lo]) * (pos - lo) if tail_rates else 0.0
    worst = tail_rates[0] if tail_rates else 0.0

    # Also compute unsmoothed q10/worst for full reporting transparency
    pos_r = 0.10 * (len(raw_rates) - 1)
    lo_r = int(pos_r)
    hi_r = min(len(raw_rates) - 1, lo_r + 1)
    raw_q10 = raw_rates[lo_r] + (raw_rates[hi_r] - raw_rates[lo_r]) * (pos_r - lo_r) if raw_rates else 0.0
    raw_worst = raw_rates[0] if raw_rates else 0.0

    return {
        "battles": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate": round(wins / n, 5),
        "macro_mean": round(macro, 5),
        "q10_roster": round(q10, 5),
        "worst_roster": round(worst, 5),
        "raw_q10_roster": round(raw_q10, 5),
        "raw_worst_roster": round(raw_worst, 5),
        "avg_turns_in_wins": round(sum(win_turns) / len(win_turns), 3) if win_turns else None,
        "mean_enemy_kos": round(sum(r.get("enemy_kos", 0) for r in rows) / n, 3),
        "fallbacks": fallbacks,
        "rosters_covered": len(by_roster),
        "by_behavior": {k: round(sum(v) / len(v), 5) for k, v in sorted(by_behavior.items())},
        "by_family": {k: round(sum(v) / len(v), 5) for k, v in sorted(by_family.items())},
    }


def compute_public_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"battles": 0, "wins": 0, "win_rate": 0.0, "avg_turns_in_wins": None, "fallbacks": 0}
    wins = sum(1 for r in rows if r["result"] == "win")
    win_turns = [r["turns"] for r in rows if r["result"] == "win"]
    return {
        "battles": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate": round(wins / n, 5),
        "avg_turns_in_wins": round(sum(win_turns) / len(win_turns), 3) if win_turns else None,
        "mean_enemy_kos": round(sum(r.get("enemy_kos", 0) for r in rows) / n, 3),
        "fallbacks": sum(int(r.get("fallback_count", 0)) for r in rows),
    }


def compute_fitness_F(public_metrics: dict[str, Any], canon_metrics: dict[str, Any]) -> float:
    """Predeclared Phase 8 fitness objective: F = 0.34*P + 0.66*(0.85*M + 0.10*Q10 + 0.05*W)."""
    p = float(public_metrics.get("win_rate", 0.0))
    m = float(canon_metrics.get("macro_mean", 0.0))
    q10 = float(canon_metrics.get("q10_roster", 0.0))
    w = float(canon_metrics.get("worst_roster", 0.0))
    canon_term = 0.85 * m + 0.10 * q10 + 0.05 * w
    return round(0.34 * p + 0.66 * canon_term, 6)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_phase7_audit() -> dict[str, Any]:
    """Execute Task 1 audit checks covering Phase 7 integrity and Phase 8 readiness."""
    ensure_updated_imports()
    from engine.data import is_move_supported, load_all

    from src.phase4_common import ENGINE_HASH as OFFICIAL_HASH

    data = load_all(UPDATED_DIR / "cynthia_data")
    sup_all = [m for m in data.moves.values() if is_move_supported(m)]
    sup_dmg = [m for m in sup_all if m.category in ("physical", "special")]
    player_legal = [m for m in sup_all if m.learnable_in_gen4]

    policy_hashes = {
        fname: {
            "size_bytes": (ROOT / "results/phase7" / fname).stat().st_size,
            "sha256": sha256_file(ROOT / "results/phase7" / fname),
        }
        for fname in ("best_policy.py", "fast_policy.py", "robust_policy.py")
    }

    p7_ledger = json.loads((ROOT / "results/phase7/simulation_ledger.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(ROOT / "results/phase7/phase7_eval_cache.sqlite")
    p7_cache_rows = db.execute("SELECT COUNT(*) FROM evals").fetchone()[0]
    db.close()

    # Check Phase 7 holdout ranges are disjoint from Phase 8
    p8_blocks = PHASE8_SEED_MANIFEST["phase8_disjoint_blocks"]
    p7_blocks = PHASE7_SEEDS["phase7_disjoint_blocks"]
    disjoint_ok = True
    for k7, v7 in p7_blocks.items():
        if not isinstance(v7, dict) or "start" not in v7:
            continue
        for k8, v8 in p8_blocks.items():
            if not isinstance(v8, dict) or "start" not in v8:
                continue
            if max(v7["start"], v8["start"]) <= min(v7["end"], v8["end"]):
                disjoint_ok = False

    audit = {
        "official_engine_hash": OFFICIAL_HASH,
        "updated_engine_hash": UPDATED_ENGINE_HASH,
        "private_variants_present": (UPDATED_DIR / "variants_private").exists(),
        "phase7_policies": policy_hashes,
        "phase7_objective_formula": "0.70*macro_mean + 0.20*q10_roster + 0.10*worst_roster",
        "phase8_objective_formula": "0.34*P + 0.66*(0.85*M + 0.10*Q10 + 0.05*W)",
        "phase7_ledger_invocations": p7_ledger["invocations"],
        "phase7_sqlite_rows": p7_cache_rows,
        "phase7_non_sqlite_invocations": p7_ledger["invocations"] - p7_cache_rows,  # 10 profile + 30 sandbox
        "phase7_stage1_to_6_wall_s": json.loads((ROOT / "results/phase7/phase7_summary.json").read_text())["elapsed_seconds"],
        "supported_moves_audit": {
            "total_moves": len(data.moves),
            "supported_all": len(sup_all),
            "supported_damaging": len(sup_dmg),
            "supported_status": len(sup_all) - len(sup_dmg),
            "player_legal_gen4": len(player_legal),
            "shadow_force_supported": is_move_supported(data.moves["shadow-force"]),
            "phase7_export_table_rows": len(sup_dmg) + 1,  # 201 legal player moves + shadow-force opponent boss move
            "explanation": "updated_simulator supports exactly 201 Gen 4 damaging moves (0 status). Phase 7 export added 1 unsupported opponent boss move (shadow-force) for Giratina defense threat modeling, yielding 202 table entries.",
        },
        "phase7_vs_phase8_disjoint": disjoint_ok,
        "sealed_phase7_holdout_preserved": (ROOT / "results/phase7/checkpoints/stage5_holdout.json").is_file(),
    }
    json_atomic(PHASE8 / "checkpoints" / "task1_audit.json", audit)
    write_phase8_seed_manifest()
    return audit


if __name__ == "__main__":
    print(json.dumps(run_phase7_audit(), indent=2))
