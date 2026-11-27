"""Shared budget, seed manifest, integrity, and archive utilities for Phase 7.

Strictly enforces the 40,000-invocation and 60-minute wall-clock caps,
keeps all Phase 7 caches/checkpoints under results/phase7/, and preserves
sealed Phase 2-6 holdouts and private variants untouched.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from src.updated_engine import (
    ROOT,
    UPDATED_DIR,
    UPDATED_ENGINE_HASH,
    UpdatedEngineAdapter,
    digest,
    ensure_updated_imports,
)

PHASE7 = ROOT / "results" / "phase7"
MAX_PHASE7_INVOCATIONS = 40000
MAX_PHASE7_SECONDS = 3600

SEED_MANIFEST: dict[str, Any] = {
    "schema_version": 1,
    "engine_hash": UPDATED_ENGINE_HASH,
    "sealed_excluded_ranges": {
        "phase3": "80000..135999 (holdout 100000..109999)",
        "phase4": "410001, 520003, 630007, 740000..1801175",
        "phase6": "600101, 610000..610083, 1000000..1000199",
    },
    "phase7_disjoint_blocks": {
        "diagnostic_smoke": {"start": 2000000, "end": 2000999},
        "canonical_train_bank_gen_seed": 2100001,
        "canonical_train_battle_seeds": {"start": 2200000, "end": 2299999},
        "canonical_valid_bank_gen_seed": 2300003,
        "canonical_valid_battle_seeds": {"start": 2400000, "end": 2499999},
        "canonical_holdout_bank_gen_seed": 2500007,
        "canonical_holdout_battle_seeds": {"start": 2600000, "end": 2699999, "sealed_until_final": True},
        "public_train_seeds": {"start": 2700000, "end": 2700999},
        "public_valid_seeds": {"start": 2710000, "end": 2710999},
        "public_holdout_seeds": {"start": 2720000, "end": 2720999, "sealed_until_final": True},
    },
}

RUN_1000_EVAL_TEAM = [
    {"species": "weavile", "moves": ["ice-punch", "night-slash", "brick-break", "aerial-ace"]},
    {"species": "starmie", "moves": ["surf", "thunderbolt", "ice-beam", "psychic"]},
    {"species": "gengar", "moves": ["shadow-ball", "thunderbolt", "energy-ball", "focus-blast"]},
    {"species": "gyarados", "moves": ["waterfall", "ice-fang", "earthquake", "bite"]},
    {"species": "swinub", "moves": ["ice-shard", "earthquake", "ice-beam", "take-down"]},
    {"species": "pichu", "moves": ["thunderbolt", "iron-tail", "shock-wave", "charge-beam"]},
]


def json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    for attempt in range(6):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.02 * (attempt + 1))


def write_seed_manifest() -> Path:
    PHASE7.mkdir(parents=True, exist_ok=True)
    out = PHASE7 / "seed_manifest.json"
    json_atomic(out, SEED_MANIFEST)
    return out


class Phase7Budget:
    """Persistent atomic budget enforcing 40,000 invocations and 60 min wall-clock."""

    def __init__(
        self,
        limit: int = MAX_PHASE7_INVOCATIONS,
        seconds_limit: int = MAX_PHASE7_SECONDS,
        path: Path | None = None,
    ):
        self.limit = int(limit)
        self.seconds_limit = int(seconds_limit)
        self.path = path or (PHASE7 / "simulation_ledger.json")
        self.used = 0
        self.started_unix = time.time()
        self.by_category: dict[str, int] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("engine_hash") != UPDATED_ENGINE_HASH:
                raise RuntimeError("Phase 7 ledger engine hash mismatch")
            self.used = int(data.get("invocations", 0))
            self.started_unix = float(data.get("started_unix", self.started_unix))
            self.by_category = dict(data.get("by_category", {}))
        self._save()

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.time() - self.started_unix)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        elapsed = self.elapsed_seconds
        payload = {
            "engine_hash": UPDATED_ENGINE_HASH,
            "invocations": self.used,
            "limit": self.limit,
            "remaining": max(0, self.limit - self.used),
            "started_unix": self.started_unix,
            "elapsed_seconds": round(elapsed, 2),
            "seconds_limit": self.seconds_limit,
            "remaining_seconds": round(max(0.0, self.seconds_limit - elapsed), 2),
            "by_category": self.by_category,
            "updated_unix": time.time(),
        }
        json_atomic(self.path, payload)

    def reserve(self, count: int = 1, category: str = "general") -> None:
        count = int(count)
        if count < 0:
            raise ValueError("count must be non-negative")
        if self.used + count > self.limit:
            raise RuntimeError(
                f"Phase 7 invocation cap reached: used={self.used}, requested={count}, limit={self.limit}"
            )
        if self.elapsed_seconds >= self.seconds_limit:
            raise RuntimeError(
                f"Phase 7 wall-clock cap reached: elapsed={self.elapsed_seconds:.1f}s >= {self.seconds_limit}s"
            )
        self.used += count
        self.by_category[category] = self.by_category.get(category, 0) + count
        self._save()


def _load_team(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "team" in raw:
            return raw["team"]
        if "pokemon" in raw:
            return raw["pokemon"]
    return raw


def load_player_archive(adapter: UpdatedEngineAdapter | None = None) -> list[dict[str, Any]]:
    """Return the fixed 8-team diverse archive validated on updated_simulator."""
    ensure_updated_imports()
    own_adapter = adapter is None
    if own_adapter:
        adapter = UpdatedEngineAdapter(cache_path=PHASE7 / "phase7_eval_cache.sqlite")
    try:
        top20 = json.loads((ROOT / "results" / "phase3" / "top_20_teams.json").read_text(encoding="utf-8"))
        by_rank = {int(x["rank"]): x["team"] for x in top20}
        entries = [
            ("phase2_champion", "slaking_lead_mixed", _load_team(ROOT / "results/best_teams/team_01.json")),
            ("phase3_champion", "ralts_lead_slaking_carries", _load_team(ROOT / "results/phase3/champion.json")),
            ("run_1000_eval_team", "fast_sweepers_fillers", RUN_1000_EVAL_TEAM),
            ("phase3_rank_04", "ralts_lead_weavile_slaking", by_rank[4]),
            ("phase3_rank_05", "tangrowth_bulky_lead", by_rank[5]),
            ("phase2_fast_offense_04", "no_slaking_fast_offense", _load_team(ROOT / "results/best_teams/team_04.json")),
            ("phase2_coverage_05", "no_slaking_mixed_offense", _load_team(ROOT / "results/best_teams/team_05.json")),
            ("org_best_team", "roserade_lead_mixed", _load_team(UPDATED_DIR / "examples/best_team.json")),
        ]
        archive = []
        for name, arch, team in entries:
            parsed = adapter._runner.parse_team(team)
            ok, errs = adapter.validate_team(parsed)
            if not ok:
                raise ValueError(f"Archive team {name} invalid: {errs}")
            archive.append({
                "name": name,
                "architecture": arch,
                "cost": adapter.team_cost(parsed),
                "team": parsed,
                "team_hash": digest(parsed),
            })
        return archive
    finally:
        if own_adapter and adapter is not None:
            adapter.close()
