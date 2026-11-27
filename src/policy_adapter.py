"""Replaceable callable adapter; future submission API changes belong here."""
from __future__ import annotations
from typing import Any,Callable
from src.smart_policy import PolicyParams,choose_v1,choose_v2,choose_v3
from engine.baseline_policy import choose_move as baseline
from src.engine_adapter import CheckedPolicy

class PolicyAdapter:
    def __init__(self,version="V2",params:dict|None=None,strict=True):
        self.version=version.upper(); self.params=PolicyParams(**(params or {}))
        self._policies={"V0":baseline,"V1":lambda o:choose_v1(o,self.params),"V2":lambda o:choose_v2(o,self.params),"V3":lambda o:choose_v3(o,self.params)}
        if self.version not in self._policies:raise ValueError(f"Unknown policy version {version}")
        self.strict=bool(strict)
    def __call__(self,observation:dict[str,Any])->dict[str,Any]:
        # Policy receives only the engine-supplied observation. Invalid actions fail
        # clearly by default instead of being silently replaced with another action.
        act=self._policies[self.version](observation)
        if self.strict:return CheckedPolicy(lambda _obs:act)(observation)
        legal=observation.get("legal_actions",[])
        if act in legal:return act
        if not legal:raise RuntimeError("Observation has no legal actions")
        return legal[0]
