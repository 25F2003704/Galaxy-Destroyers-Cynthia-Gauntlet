"""Shared, strictly budgeted tools for Phase 4 local research."""
from __future__ import annotations
import hashlib, json, sys, time, uuid
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
import os
ENGINE_DIR = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
PHASE4 = ROOT / "results" / "phase4"
if (ENGINE_DIR / "cynthia_data").is_dir():
    if str(ENGINE_DIR) not in sys.path:
        sys.path.insert(0, str(ENGINE_DIR))
    from engine.data import load_all
    DATA = load_all(ENGINE_DIR / "cynthia_data")
else:
    DATA = None
ENGINE_HASH = hashlib.sha256((ENGINE_DIR / "engine_bundle.json").read_bytes()).hexdigest() if (ENGINE_DIR / "engine_bundle.json").is_file() else "f9153bec13720842d668e20b4d70c711217492e43755658710b295d820dcd60b"
CANONICAL = ("garchomp", "spiritomb", "lucario", "milotic", "roserade", "gastrodon", "togekiss", "glaceon", "porygon-z")

def digest(value: Any) -> str:
    b = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(b).hexdigest()

class Budget:
    """Invocation and wall clock limits. Every attempted battle is reserved first."""
    def __init__(self, invocations: int = 3_000_000, seconds: int = 5400, path: Path | None = None):
        self.limit, self.deadline = int(invocations), time.monotonic() + int(seconds)
        self.path = path or PHASE4 / "simulation_ledger.json"
        self.used = 0
        self.started = time.time()
        existing=[]
        for candidate in (self.path,self.path.with_suffix(".tmp")):
            if candidate.exists():
                try: existing.append(json.loads(candidate.read_text(encoding="utf-8")))
                except (OSError,json.JSONDecodeError): pass
        if existing:
            d=max(existing,key=lambda x:int(x.get("invocations",0))); self.used=int(d.get("invocations",0)); self.started=float(d.get("started_unix",self.started))
            if d.get("engine_hash") != ENGINE_HASH: raise RuntimeError("Budget ledger engine hash mismatch")
        if time.time()-self.started >= seconds: raise RuntimeError("Phase 4 cumulative wall-clock cap reached")
        self._save()
    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name+"."+uuid.uuid4().hex+".tmp")
        tmp.write_text(json.dumps({"invocations":self.used,"limit":self.limit,"engine_hash":ENGINE_HASH,"started_unix":self.started,"updated_unix":time.time()},indent=2),encoding="utf-8")
        for attempt in range(6):
            try:
                tmp.replace(self.path); break
            except PermissionError:
                if attempt==5: raise
                time.sleep(.025*(attempt+1))
    def reserve(self, count: int = 1):
        if self.used + count > self.limit: raise RuntimeError("Phase 4 battle invocation cap reached")
        if time.monotonic() >= self.deadline or time.time()-self.started >= 5400: raise RuntimeError("Phase 4 wall-clock cap reached")
        self.used += count; self._save()
    def run(self, fn: Callable, *args, **kwargs):
        self.reserve()
        return fn(*args, **kwargs)

def json_atomic(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8"); tmp.replace(path)
