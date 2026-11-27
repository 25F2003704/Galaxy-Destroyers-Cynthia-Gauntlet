"""Validate team.json, team_info.json, policy.py hashes, schema equivalence, legality, sandbox AST check, and bounded local smoke test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TEAM_SHA256 = "d3ee7023ca0a28a41d2d45f69913ef3c1f638c331fef16f96c7d27de734845b6"
EXPECTED_TEAM_INFO_SHA256 = "83e2c172f130ad37d6c7bad0c9618d4a4c8a40ad22a68e2fdd76dcd2c5cf197c"
EXPECTED_POLICY_SHA256 = "ab4c4b24abdf6e670b320abc730f4cef1a54a44db046350eaa1a295f49f96eea"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_simulator_dir(sim_dir_arg: str | None) -> Path | None:
    candidates = []
    if sim_dir_arg:
        candidates.append(Path(sim_dir_arg))
    env_dir = os.environ.get("CYNTHIA_SIMULATOR_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([ROOT / "updated_simulator", ROOT / "simulator"])
    for cand in candidates:
        if (cand / "engine" / "runner.py").is_file() and (cand / "cynthia_data").is_dir():
            return cand.resolve()
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", type=str, default=None, help="Path to externally obtained updated_simulator directory")
    parser.add_argument("--learnsets-csv", type=str, default=None, help="Optional replacement learnsets.csv path for compatibility check")
    parser.add_argument("--smoke-battles", type=int, default=10, help="Number of local fair-public acceptance smoke battles (<= 100)")
    args = parser.parse_args()

    if args.smoke_battles < 0 or args.smoke_battles > 100:
        raise SystemExit("--smoke-battles must be between 0 and 100")

    team_path = ROOT / "team.json"
    team_info_path = ROOT / "team_info.json"
    pol_path = ROOT / "policy.py"

    team_sha = sha256_file(team_path)
    pol_sha = sha256_file(pol_path)
    assert team_sha == EXPECTED_TEAM_SHA256, f"team.json SHA mismatch: {team_sha}"
    assert pol_sha == EXPECTED_POLICY_SHA256, f"policy.py SHA mismatch: {pol_sha}"

    team_raw = json.loads(team_path.read_text(encoding="utf-8"))
    assert isinstance(team_raw, list) and len(team_raw) == 6, "team.json must be a 6-element list"

    report: dict = {
        "repo_root": str(ROOT.name),
        "team_sha256": team_sha,
        "policy_sha256": pol_sha,
        "policy_size_bytes": pol_path.stat().st_size,
        "hashes_verified": True,
    }

    if team_info_path.is_file():
        ti_sha = sha256_file(team_info_path)
        assert ti_sha == EXPECTED_TEAM_INFO_SHA256, f"team_info.json SHA mismatch: {ti_sha}"
        ti_raw = json.loads(team_info_path.read_text(encoding="utf-8"))
        ti_equiv = [{"species": x["species"], "moves": list(x["moves"])} for x in ti_raw["team"]]
        assert team_raw == ti_equiv, "team.json and team_info.json['team'] are not semantically equal!"
        report["team_info_sha256"] = ti_sha
        report["semantic_team_equivalence"] = True

    sim_dir = resolve_simulator_dir(args.sim_dir)
    if sim_dir is None:
        report["simulator_found"] = False
        report["note"] = "Supply --sim-dir PATH or set CYNTHIA_SIMULATOR_DIR to run official validator, policy checker, and smoke test."
        print(json.dumps(report, indent=2))
        return 0

    sys.path.insert(0, str(sim_dir))
    from engine.data import load_all
    from engine.policy import check_policy_file, load_policy_callable
    from engine.runner import parse_team
    from engine.validator import calculate_team_cost, validate_team

    team = parse_team(team_path)
    assert team == team_raw and len(team) == 6, "Official parse_team(team.json) mismatch!"

    data = load_all(sim_dir / "cynthia_data")
    ok_team, team_errs = validate_team(team, data=data)
    cost = calculate_team_cost(team, data=data)
    chk = check_policy_file(pol_path, sandbox=True)

    assert ok_team and cost == 40, f"Team invalid: {team_errs} cost={cost}"
    assert chk["valid"], f"Policy check failed: {chk}"

    if args.learnsets_csv:
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory(prefix="cynthia_val_ls_") as tmpd:
            tmp_data = Path(tmpd) / "cynthia_data"
            shutil.copytree(sim_dir / "cynthia_data", tmp_data)
            shutil.copy2(Path(args.learnsets_csv), tmp_data / "learnsets.csv")
            data_filt = load_all(tmp_data)
            ok_filt, errs_filt = validate_team(team, data=data_filt)
            cost_filt = calculate_team_cost(team, data=data_filt)
            assert ok_filt and cost_filt == 40, f"Team invalid under custom learnsets: {errs_filt}"
            report["custom_learnsets_valid"] = True

    wins = 0
    fallbacks = 0
    if args.smoke_battles > 0:
        from engine.battle import Battle
        from engine.cynthia import CynthiaBot

        sb_pol = load_policy_callable(pol_path, sandbox=True)
        try:
            for s in range(6900000, 6900000 + args.smoke_battles):
                bot = CynthiaBot(variant="public")
                b = Battle(team_a=team, team_b=bot.team_for_seed(s), seed=s, data=data, debug=False, variant="public")
                while not b.is_over:
                    if b.needs_replacement("a"):
                        oa = b.observation("a")
                        aa = sb_pol(oa)
                        if getattr(sb_pol, "last_fallback_reason", None):
                            fallbacks += 1
                        va = [x["index"] for x in oa["legal_actions"] if x["action"] == "switch"]
                        b.replace("a", aa["index"] if aa.get("action") == "switch" and aa.get("index") in va else va[0])
                    if b.needs_replacement("b"):
                        ob = b.observation("b")
                        ab = bot.choose_move(ob)
                        vb = [x["index"] for x in ob["legal_actions"] if x["action"] == "switch"]
                        b.replace("b", ab["index"] if ab.get("action") == "switch" and ab.get("index") in vb else vb[0])
                    if b.is_over:
                        break
                    b.step(sb_pol(b.observation("a")), bot.choose_move(b.observation("b")))
                if b.winner == "a":
                    wins += 1
        finally:
            if hasattr(sb_pol, "close"):
                sb_pol.close()

    report.update({
        "simulator_found": True,
        "team_legal": ok_team,
        "team_cost": cost,
        "policy_check": chk,
        "smoke_battles": args.smoke_battles,
        "smoke_wins": wins,
        "smoke_fallbacks": fallbacks,
    })
    print(json.dumps(report, indent=2))
    return 0 if (ok_team and chk["valid"] and fallbacks == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
