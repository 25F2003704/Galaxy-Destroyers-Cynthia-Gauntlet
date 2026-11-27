"""Stable project-facing facade for the currently pinned public engine.

New engine versions are ingested and inspected by engine_manager first. This
adapter intentionally refuses to run a different digest until an explicit,
reviewed compatibility implementation is added.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


class EngineCompatibilityError(RuntimeError):
    pass


class EngineAdapter:
    def __init__(self, engine_dir: Path = ENGINE_DIR, expected_hash: str | None = None):
        self.engine_dir = Path(engine_dir).resolve()
        bundle = self.engine_dir / "engine_bundle.json"
        if not bundle.is_file():
            raise EngineCompatibilityError(f"Pinned public engine bundle missing: {bundle}")
        self.engine_hash = hashlib.sha256(bundle.read_bytes()).hexdigest()
        if expected_hash is None:
            version = ROOT / "engine_versions" / "version_manifest.json"
            if version.exists():
                doc = json.loads(version.read_text(encoding="utf-8"))
                expected_hash = doc.get("active_version")
            else:
                expected_hash = self.engine_hash
        if self.engine_hash != expected_hash:
            raise EngineCompatibilityError(
                f"Engine digest {self.engine_hash} differs from pinned baseline {expected_hash}; "
                "run compare-engine and add a reviewed version adapter before evaluating."
            )
        try:
            from engine.data import load_all
            from engine.validator import validate_team, calculate_team_cost
            from engine.runner import run_battle, evaluate
            from engine.damage import calculate_damage, is_ohko_move
            from engine.config import get_mechanics
        except Exception as exc:
            raise EngineCompatibilityError(f"Pinned engine import failed: {exc}") from exc
        self._load_all = load_all
        self._validate = validate_team
        self._cost = calculate_team_cost
        self._run = run_battle
        self._evaluate = evaluate
        self._damage = calculate_damage
        self._is_ohko = is_ohko_move
        self._mechanics = get_mechanics
        self.data = load_all(self.engine_dir / "cynthia_data")

    def load_data(self): return self.data
    def validate_team(self, team): return self._validate(team, data=self.data)
    def team_cost(self, team): return self._cost(team, data=self.data)
    def run_battle(self, team, seed: int, variant="public", policy=None, debug=False):
        self._assert_policy_action(policy)
        result = self._run(team, seed=seed, variant=variant, policy=policy, debug=debug)
        if "error" in result:
            raise ValueError(f"Engine rejected battle team: {result.get('errors', result)}")
        return result
    def evaluate(self, team, seeds: Iterable[int], variant="public", policy=None):
        self._assert_policy_action(policy)
        result = self._evaluate(team, seeds=seeds, variant=variant, policy=policy)
        if "error" in result:
            raise ValueError(f"Engine rejected evaluation team: {result.get('errors', result)}")
        return result
    def calculate_damage(self, *args, **kwargs): return self._damage(*args, **kwargs)
    def is_ohko_move(self, move): return self._is_ohko(move)
    def mechanics(self): return self._mechanics()

    def _assert_policy_action(self, policy):
        if policy is None: return
        # runtime legal-action checking occurs at the policy boundary as observations vary.
        if not callable(policy): raise TypeError("custom policy must be a callable observation -> legal action")

    @staticmethod
    def load_opponent_config(path: Path) -> dict[str, Any]:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not ("team" in doc or "configurations" in doc):
            raise ValueError("Opponent config must contain a team or configurations array")
        return doc

    @staticmethod
    def metrics(results: Iterable[dict[str, Any]]) -> dict[str, Any]:
        rows = list(results)
        wins = sum(r.get("result") == "win" for r in rows)
        return {"battles": len(rows), "wins": wins, "losses": len(rows)-wins,
                "win_rate": wins / len(rows) if rows else 0.0}

    @staticmethod
    def _assert_action(observation: dict, action: dict) -> dict:
        legal = observation.get("legal_actions", [])
        if action not in legal:
            raise EngineCompatibilityError(f"Policy returned illegal action {action!r}; legal actions: {legal!r}")
        return action


class CheckedPolicy:
    """Callable wrapper that enforces legal-action compliance (no silent fallback)."""
    def __init__(self, policy: Callable[[dict], dict]): self.policy = policy
    def __call__(self, observation):
        if not isinstance(observation, dict): raise TypeError("Engine observation must be a dictionary")
        legal = observation.get("legal_actions")
        if not isinstance(legal, list): raise EngineCompatibilityError("Observation lacks legal_actions list")
        action = self.policy(observation)
        return EngineAdapter._assert_action(observation, action)
