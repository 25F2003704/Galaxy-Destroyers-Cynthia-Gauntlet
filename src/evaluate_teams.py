"""Default-policy local evaluator with optional spawn-safe multiprocessing."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(os.environ["CYNTHIA_OFFICIAL_SIMULATOR_DIR"]).resolve() if os.environ.get("CYNTHIA_OFFICIAL_SIMULATOR_DIR") else (ROOT / "official_simulator")
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from engine import baseline_policy, cynthia, data as engine_data, runner  # noqa: E402
from engine.data import load_all  # noqa: E402

SAMPLE_TEAM = [
    {"species": "lucario", "moves": ["aura-sphere", "dragon-pulse", "shadow-claw", "extreme-speed"]},
    {"species": "medicham", "moves": ["brick-break", "strength", "swift", "vacuum-wave"]},
    {"species": "quagsire", "moves": ["aqua-tail", "earthquake", "stone-edge", "surf"]},
    {"species": "bibarel", "moves": ["aqua-tail", "cut", "shock-wave", "surf"]},
    {"species": "staraptor", "moves": ["aerial-ace", "air-cutter", "u-turn", "wing-attack"]},
    {"species": "pikachu", "moves": ["brick-break", "quick-attack", "shock-wave", "slam"]},
]


def _configure_engine() -> None:
    """Point all official engine caches at its bundled, pinned data files."""
    data = load_all(ENGINE_DIR / "cynthia_data")
    runner._DATA = data
    cynthia._DATA = data
    engine_data._GLOBAL_DATA = data
    baseline_policy._TYPE_CHART = data.type_chart


_configure_engine()


def _evaluate_chunk(args: tuple[list[dict[str, Any]], list[int]]) -> dict[str, Any]:
    team, seed_chunk = args
    _configure_engine()
    # `policy=None` is deliberate: engine.runner selects its unchanged official
    # baseline policy. `debug=False` suppresses verbose logs; the public API
    # still creates transient internal battle events.
    return runner.evaluate(team, seeds=seed_chunk, variant="public", policy=None)


def _combine(parts: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    records = [record for part in parts for record in part.get("per_seed", [])]
    records.sort(key=lambda item: item["seed"])
    wins = sum(record["result"] == "win" for record in records)
    win_turns = [record["turns"] for record in records if record["result"] == "win"]
    return {
        "win_rate": round(100.0 * wins / len(seeds), 3) if seeds else 0.0,
        "total_battles": len(records),
        "wins": wins,
        "losses": [record["seed"] for record in records if record["result"] != "win"],
        "avg_turns_in_wins": round(sum(win_turns) / len(win_turns), 2) if win_turns else 0.0,
        "per_seed": records,
    }


def evaluate_team(
    team: list[dict[str, Any]],
    seeds: Iterable[int],
    *,
    workers: int = 1,
    chunk_count: int | None = None,
) -> dict[str, Any]:
    """Evaluate a legal team against public Cynthia with the fixed default policy."""
    seed_list = [int(seed) for seed in seeds]
    legal, errors = __import__("engine.validator", fromlist=["validate_team"]).validate_team(
        team, data=runner._get_data()
    )
    if not legal:
        raise ValueError("Illegal team: " + "; ".join(errors))
    if workers <= 1 or len(seed_list) <= 1:
        return runner.evaluate(team, seeds=seed_list, variant="public", policy=None)

    part_count = max(1, min(chunk_count or workers * 4, len(seed_list)))
    width = (len(seed_list) + part_count - 1) // part_count
    chunks = [seed_list[i:i + width] for i in range(0, len(seed_list), width)]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        parts = list(pool.map(_evaluate_chunk, [(team, chunk) for chunk in chunks]))
    return _combine(parts, seed_list)


def benchmark(counts: tuple[int, ...] = (100, 1000, 10000), workers: int = 4) -> dict[str, Any]:
    """Measure serial/spawn-pool throughput and compare per-seed outcomes."""
    rows = []
    for count in counts:
        seeds = list(range(count))
        start = time.perf_counter()
        serial = evaluate_team(SAMPLE_TEAM, seeds, workers=1)
        serial_seconds = time.perf_counter() - start
        start = time.perf_counter()
        parallel = evaluate_team(SAMPLE_TEAM, seeds, workers=workers)
        parallel_seconds = time.perf_counter() - start
        serial_records = serial["per_seed"]
        parallel_records = parallel["per_seed"]
        identical = serial_records == parallel_records
        rows.append({
            "battles": count,
            "workers": workers,
            "serial_seconds": round(serial_seconds, 3),
            "serial_battles_per_second": round(count / serial_seconds, 1),
            "parallel_seconds": round(parallel_seconds, 3),
            "parallel_battles_per_second": round(count / parallel_seconds, 1),
            "parallel_speedup": round(serial_seconds / parallel_seconds, 3),
            "identical_per_seed_results": identical,
            "wins": serial["wins"],
            "win_rate_percent": serial["win_rate"],
        })
        if not identical:
            raise RuntimeError(f"Serial/parallel mismatch for {count} seeds")
    return {"team": SAMPLE_TEAM, "variant": "public", "policy": "official default", "benchmarks": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", type=Path, help="JSON file; omitted uses saved simulatorinfo team")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmarks.json")
    args = parser.parse_args()
    team = SAMPLE_TEAM
    if args.team:
        raw = json.loads(args.team.read_text(encoding="utf-8"))
        team = raw.get("pokemon", raw) if isinstance(raw, dict) else raw
    if args.benchmark:
        result = benchmark(workers=args.workers)
    else:
        result = evaluate_team(team, range(args.start, args.start + args.count), workers=args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_seed"}, indent=2))


if __name__ == "__main__":  # Required for Windows spawn multiprocessing.
    main()
