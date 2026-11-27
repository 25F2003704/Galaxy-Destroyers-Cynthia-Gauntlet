"""Isolated adapter, cache, and strict 5,000-invocation budget for updated_simulator.

Never mixes Python imports between official_simulator/ and updated_simulator/ in
the same process, never touches variants_private/, and keeps all Phase 6 caches
and ledgers isolated under results/phase6/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = ROOT / "official_simulator"
UPDATED_DIR = Path(os.environ["CYNTHIA_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_SIMULATOR_DIR") else (ROOT / "updated_simulator")
PHASE6 = ROOT / "results" / "phase6"
UPDATED_ENGINE_HASH = "5ac5d8e1887017843328ffee7049bb85a62a0c1642088bcc6ad110438da9bbe7"
MAX_PHASE6_INVOCATIONS = 5000


class EngineIsolationError(RuntimeError):
    """Raised when old and new engine modules would mix in one Python process."""


def digest(value: Any) -> str:
    b = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def ensure_updated_imports() -> Path:
    """Import updated_simulator/engine cleanly and fail if official_simulator is already loaded."""
    existing = sys.modules.get("engine")
    if existing is not None:
        mod_file = getattr(existing, "__file__", "") or ""
        resolved = Path(mod_file).resolve() if mod_file else None
        if resolved is None or not resolved.is_relative_to(UPDATED_DIR.resolve()):
            raise EngineIsolationError(
                f"Cannot load updated_simulator: 'engine' already imported from {mod_file!r}"
            )
    else:
        official_str = str(OFFICIAL_DIR.resolve())
        updated_str = str(UPDATED_DIR.resolve())
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != OFFICIAL_DIR.resolve()]
        if updated_str not in sys.path:
            sys.path.insert(0, updated_str)
    return UPDATED_DIR


def verify_updated_integrity() -> dict[str, Any]:
    """Verify updated_simulator public files match the registered version manifest."""
    version_file = ROOT / "engine_versions" / UPDATED_ENGINE_HASH / "version.json"
    if not version_file.is_file():
        raise RuntimeError(f"Missing registered updated engine manifest: {version_file}")
    doc = json.loads(version_file.read_text(encoding="utf-8"))
    expected: dict[str, str] = doc["files"]
    mismatches = []
    for rel, exp_hash in expected.items():
        if rel.startswith("variants_private/"):
            raise EngineIsolationError(f"Private variant leaked into manifest: {rel}")
        p = UPDATED_DIR / rel
        if not p.is_file():
            mismatches.append((rel, "missing"))
            continue
        actual = hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
        if actual != exp_hash:
            mismatches.append((rel, f"{actual[:12]}!={exp_hash[:12]}"))
    if mismatches:
        raise RuntimeError(f"updated_simulator integrity mismatch: {mismatches}")
    return {"engine_hash": UPDATED_ENGINE_HASH, "verified_files": len(expected), "ok": True}


class Phase6Budget:
    """Persistent atomic invocation counter capped at 5,000 battles for Phase 6."""

    def __init__(self, limit: int = MAX_PHASE6_INVOCATIONS, path: Path | None = None):
        self.limit = int(limit)
        self.path = path or (PHASE6 / "simulation_ledger.json")
        self.used = 0
        self.by_category: dict[str, int] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("engine_hash") != UPDATED_ENGINE_HASH:
                raise RuntimeError("Phase 6 ledger engine hash mismatch")
            self.used = int(data.get("invocations", 0))
            self.by_category = dict(data.get("by_category", {}))
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        payload = {
            "engine_hash": UPDATED_ENGINE_HASH,
            "invocations": self.used,
            "limit": self.limit,
            "remaining": max(0, self.limit - self.used),
            "by_category": self.by_category,
            "updated_unix": time.time(),
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for attempt in range(6):
            try:
                tmp.replace(self.path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))

    def reserve(self, count: int = 1, category: str = "general") -> None:
        count = int(count)
        if count < 0:
            raise ValueError("count must be non-negative")
        if self.used + count > self.limit:
            raise RuntimeError(
                f"Phase 6 invocation cap exceeded: used={self.used}, requested={count}, limit={self.limit}"
            )
        self.used += count
        self.by_category[category] = self.by_category.get(category, 0) + count
        self._save()


def summarize_outcome(res: dict[str, Any]) -> dict[str, Any]:
    """Extract compact auditable summary from an engine battle result."""
    log = res.get("log", [])
    enemy_kos = sum(1 for e in log if e.get("type") == "faint" and e.get("side") == "b")
    player_faints = sum(1 for e in log if e.get("type") == "faint" and e.get("side") == "a")
    surv_b = res.get("survivors_hp", {}).get("b", {}) or {}
    surv_a = res.get("survivors_hp", {}).get("a", {}) or {}
    fallbacks = res.get("policy_fallbacks", []) or []
    return {
        "result": res["result"],
        "winner": res["winner"],
        "turns": int(res["turns"]),
        "end_reason": res["end_reason"],
        "variant": res.get("variant"),
        "first_faint_a": res.get("first_faint_a"),
        "first_faint_b": res.get("first_faint_b"),
        "enemy_kos": int(enemy_kos),
        "player_faints": int(player_faints),
        "remaining_enemy_hp": int(sum(surv_b.values())),
        "remaining_player_hp": int(sum(surv_a.values())),
        "fallback_count": len(fallbacks),
        "fallbacks_sample": fallbacks[:5],
    }


class UpdatedEngineAdapter:
    """Isolated facade for updated_simulator with caching and budget tracking."""

    def __init__(self, cache_path: Path | None = None, verify: bool = True):
        ensure_updated_imports()
        if verify:
            verify_updated_integrity()
        from engine import baseline_policy, cynthia, data as engine_data, runner
        from engine.battle import Battle
        from engine.config import get_mechanics
        from engine.cynthia import CynthiaBot
        from engine.data import load_all
        from engine.policy import check_policy_file, load_policy_callable, load_policy_from_source
        from engine.validator import calculate_team_cost, validate_team

        self.engine_hash = UPDATED_ENGINE_HASH
        self.data = load_all(UPDATED_DIR / "cynthia_data")
        runner._DATA = self.data
        cynthia._DATA = self.data
        engine_data._GLOBAL_DATA = self.data
        baseline_policy._DATA = self.data

        self._runner = runner
        self._Battle = Battle
        self._CynthiaBot = CynthiaBot
        self._baseline = baseline_policy.choose_move
        self._validate = validate_team
        self._cost = calculate_team_cost
        self._mechanics = get_mechanics
        self._check_policy_file = check_policy_file
        self._load_policy_callable = load_policy_callable
        self._load_policy_from_source = load_policy_from_source

        self.cache_path = cache_path or (PHASE6 / "phase6_eval_cache.sqlite")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.cache_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS evals (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.db.commit()

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    def validate_team(self, team: Any) -> tuple[bool, list[str]]:
        return self._validate(team, data=self.data)

    def team_cost(self, team: Any) -> int:
        return self._cost(team, data=self.data)

    def mechanics(self):
        return self._mechanics()

    def _cache_key(
        self,
        team: list[dict[str, Any]],
        seed: int,
        variant: str,
        policy_id: str,
        redirect_policy_variant: bool,
        opponent_team: list[dict[str, Any]] | None = None,
    ) -> str:
        return digest({
            "engine_hash": self.engine_hash,
            "team_ordered": team,
            "seed": int(seed),
            "variant": variant,
            "policy_id": policy_id,
            "redirect": bool(redirect_policy_variant),
            "opponent_team": opponent_team,
        })

    def run_battle(
        self,
        team: Any,
        seed: int,
        *,
        variant: str = "public",
        policy: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        policy_id: str = "default",
        redirect_policy_variant: bool = True,
        budget: Phase6Budget | None = None,
        category: str = "eval",
        use_cache: bool = True,
        debug: bool = False,
    ) -> dict[str, Any]:
        if variant.startswith("variants_private") or variant in ("aggressive", "patient"):
            raise EngineIsolationError(f"Access to hidden variant {variant!r} is forbidden")

        parsed = self._runner.parse_team(team)
        ok, errs = self.validate_team(parsed)
        if not ok:
            raise ValueError(f"Illegal team: {errs}")

        key = self._cache_key(parsed, seed, variant, policy_id, redirect_policy_variant)
        if use_cache and not debug:
            row = self.db.execute("SELECT result FROM evals WHERE key=?", (key,)).fetchone()
            if row:
                cached = json.loads(row[0])
                cached["cache_hit"] = True
                return cached

        if budget is not None:
            budget.reserve(1, category=category)

        t0 = time.perf_counter()
        if redirect_policy_variant:
            res = self._runner.run_battle(parsed, seed=seed, variant=variant, policy=policy, debug=debug)
        else:
            res = self._run_without_redirect(parsed, seed=seed, variant=variant, policy=policy, debug=debug)
        elapsed_s = time.perf_counter() - t0

        summary = summarize_outcome(res)
        summary["elapsed_seconds"] = elapsed_s
        summary["cache_hit"] = False
        if debug:
            summary["log"] = res.get("log", [])
        if use_cache and not debug:
            self.db.execute("INSERT OR REPLACE INTO evals VALUES (?, ?)", (key, json.dumps(summary, separators=(",", ":"))))
            self.db.commit()
        return summary

    def _run_without_redirect(
        self,
        team: list[dict[str, Any]],
        seed: int,
        variant: str,
        policy: Callable[[dict[str, Any]], dict[str, Any]] | None,
        debug: bool,
    ) -> dict[str, Any]:
        """Exact runner.py battle loop without redirecting 'public' -> 'policy'."""
        cynthia = self._CynthiaBot(variant=variant)
        active_policy = policy if policy is not None else self._baseline
        battle = self._Battle(
            team_a=team,
            team_b=cynthia.team_for_seed(seed),
            seed=seed,
            data=self.data,
            debug=debug,
            variant=variant,
        )
        policy_fallbacks: list[dict[str, Any]] = []

        def _call_policy(obs: dict[str, Any], forced_switch: bool = False) -> dict[str, Any]:
            if hasattr(active_policy, "last_fallback_reason"):
                active_policy.last_fallback_reason = None  # type: ignore[attr-defined]
            act = active_policy(obs)
            reason = getattr(active_policy, "last_fallback_reason", None)
            if reason:
                if len(policy_fallbacks) < 50:
                    policy_fallbacks.append({"turn": battle.turn, "reason": reason})
                return act
            if forced_switch:
                legal_switches = [a["index"] for a in obs.get("legal_actions", []) if a.get("action") == "switch"]
                if not isinstance(act, dict) or act.get("action") != "switch" or act.get("index") not in legal_switches:
                    if len(policy_fallbacks) < 50:
                        policy_fallbacks.append({"turn": battle.turn, "reason": f"illegal_switch: {act}"})
                    return self._baseline(obs)
            else:
                if not battle._is_legal("a", act):
                    if len(policy_fallbacks) < 50:
                        policy_fallbacks.append({"turn": battle.turn, "reason": f"illegal_action: {act}"})
                    return self._baseline(obs)
            return act

        while not battle.is_over:
            if battle.needs_replacement("a"):
                obs_a = battle.observation("a")
                action_a = _call_policy(obs_a, forced_switch=True)
                legal_switches_a = [a["index"] for a in obs_a.get("legal_actions", []) if a.get("action") == "switch"]
                idx_a = action_a.get("index") if action_a.get("action") == "switch" else None
                if idx_a not in legal_switches_a:
                    idx_a = legal_switches_a[0] if legal_switches_a else 0
                battle.replace("a", idx_a)

            if battle.needs_replacement("b"):
                obs_b = battle.observation("b")
                action_b = cynthia.choose_move(obs_b)
                legal_switches_b = [a["index"] for a in obs_b.get("legal_actions", []) if a.get("action") == "switch"]
                idx_b = action_b.get("index") if action_b.get("action") == "switch" else None
                if idx_b not in legal_switches_b:
                    idx_b = legal_switches_b[0] if legal_switches_b else 0
                battle.replace("b", idx_b)

            if battle.is_over:
                break

            if not battle.needs_replacement("a") and not battle.needs_replacement("b"):
                obs_a = battle.observation("a")
                obs_b = battle.observation("b")
                act_a = _call_policy(obs_a, forced_switch=False)
                act_b = cynthia.choose_move(obs_b)
                battle.step(act_a, act_b)

        return {
            "result": "win" if battle.winner == "a" else "loss",
            "winner": battle.winner,
            "turns": battle.turn,
            "end_reason": battle.end_reason,
            "variant": variant,
            "policy_fallbacks": policy_fallbacks,
            "first_faint_a": battle.first_faint.get("a"),
            "first_faint_b": battle.first_faint.get("b"),
            "survivors_hp": {
                "a": {p.species: p.current_hp for p in battle.teams["a"] if not p.fainted},
                "b": {p.species: p.current_hp for p in battle.teams["b"] if not p.fainted},
            },
            "log": battle.log,
        }


def spawn_worker_eval(args: tuple[list[dict[str, Any]], list[int], str, str | None, bool]) -> list[dict[str, Any]]:
    """Picklable Windows-spawn worker for isolated updated_simulator evaluation."""
    team, seeds, variant, policy_path_str, redirect = args
    adapter = UpdatedEngineAdapter(verify=False)
    policy_fn = None
    if policy_path_str:
        policy_fn = adapter._load_policy_callable(Path(policy_path_str), sandbox=False)
    try:
        out = []
        for s in seeds:
            r = adapter.run_battle(
                team,
                s,
                variant=variant,
                policy=policy_fn,
                policy_id=Path(policy_path_str).stem if policy_path_str else "default",
                redirect_policy_variant=redirect,
                use_cache=False,
            )
            out.append(r)
        return out
    finally:
        if policy_fn is not None and hasattr(policy_fn, "close"):
            policy_fn.close()
        adapter.close()
