"""Immutable, local versioning and compatibility checks for public engine bundles.

No network access is performed here. Pass a bundle explicitly supplied by the user
or organizer. Stored versions are content-addressed and never replace the baseline.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "official_simulator"
VERSIONS = ROOT / "engine_versions"
VERSION_MANIFEST = VERSIONS / "version_manifest.json"
DATASETS = ("pokemon.csv", "moves.csv", "learnsets.csv", "costs.csv", "type_chart.csv")
CONFIGS = ("mechanics.json", "unsupported_moves.json")
MECHANICS_FILES = ("engine/battle.py", "engine/damage.py", "engine/rng.py", "engine/stats.py", "engine/config.py")
POLICY_FILES = ("engine/baseline_policy.py", "engine/cynthia.py", "engine/ai_config.py", "engine/ai_core.py", "engine/ai_search.py")
INTERFACE_FILES = ("engine/runner.py", "engine/battle.py", "engine/policy.py")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_tree(root: Path, include=None) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*"))
            if p.is_file() and ".git" not in p.parts and (include is None or include(p))}


def build_baseline_manifest() -> dict[str, Any]:
    """Hash the engine, configs, datasets, research sources and sealed outputs."""
    files: dict[str, str] = {}
    for base, predicate in (
        (BASELINE, lambda p: p.suffix != ".pyc" and "__pycache__" not in p.parts and (p.is_relative_to(BASELINE / "engine") or p.is_relative_to(BASELINE / "config")
         or p.is_relative_to(BASELINE / "variants") or p == BASELINE / "engine_bundle.json"
         or p.is_relative_to(BASELINE / "cynthia_data"))),
        (ROOT / "src", lambda p: p.suffix == ".py"),
        (ROOT / "tests", lambda p: p.is_file() and p.suffix in {".py", ".json"}),
        (ROOT / "config", lambda p: p.is_file()),
        (ROOT / "cynthia_data", lambda p: p.is_file()),
        (ROOT / "results", lambda p: True),
        (ROOT / "submission_drafts", lambda p: True),
    ):
        if base.exists():
            for rel, digest in hash_tree(base, predicate).items():
                files[(base.name if base != ROOT / "results" else "results") + "/" + rel] = digest
    for name in ("README.md", "requirements.txt", "main.py", "phase2_report.md", "phase3_report.md", "phase4_report.md", "simulator_analysis.md", "infrastructure_report.md"):
        path = ROOT / name
        if path.exists():
            files[name] = sha256(path)
    return {
        "schema_version": 1,
        "baseline_version": "public-engine-baseline",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "engine_bundle_sha256": sha256(BASELINE / "engine_bundle.json"),
        "extracted_engine_modules": {p: h for p,h in files.items() if p.startswith("official_simulator/engine/") and p.endswith(".py")},
        "configuration_files": {p: h for p,h in files.items() if "/config/" in p or p.startswith("config/") or p.startswith("official_simulator/variants/")},
        "dataset_files": {p: h for p,h in files.items() if "/cynthia_data/" in p or p.startswith("cynthia_data/")},
        "champion_files": {p: h for p,h in files.items() if p in ("results/phase4/champion_default_policy.json", "results/phase4/champion_custom_policy.json")},
        "files": dict(sorted(files.items())),
        "preservation_note": "Hash inventory only; existing result files, checkpoints, caches, and champions remain in place.",
    }


def ensure_version_manifest() -> dict[str, Any]:
    VERSIONS.mkdir(parents=True, exist_ok=True)
    if VERSION_MANIFEST.exists():
        return json.loads(VERSION_MANIFEST.read_text(encoding="utf-8"))
    baseline = build_baseline_manifest()
    baseline_dir = VERSIONS / baseline["engine_bundle_sha256"]
    baseline_dir.mkdir(exist_ok=True)
    (baseline_dir / "bundle.json").write_bytes((BASELINE / "engine_bundle.json").read_bytes())
    baseline_files=json.loads((BASELINE/"engine_bundle.json").read_text(encoding="utf-8"))
    for rel, content in baseline_files.items():
        path=baseline_dir/"files"/rel
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(content,encoding="utf-8")
    (baseline_dir / "version.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    doc = {"schema_version": 1, "active_version": baseline["engine_bundle_sha256"], "versions": [
        {"id": baseline["engine_bundle_sha256"], "label": "baseline", "bundle_sha256": baseline["engine_bundle_sha256"],
         "stored_at": baseline["created_utc"], "bundle_path": str((BASELINE / "engine_bundle.json").relative_to(ROOT))}
    ]}
    VERSION_MANIFEST.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def create_preservation_snapshot() -> dict[str, Any]:
    """Create a unique, immutable full workspace hash inventory for this point in time."""
    current_hash=sha256(BASELINE/"engine_bundle.json")
    manifest=ensure_version_manifest()
    if manifest.get("active_version")!=current_hash:
        raise RuntimeError("Active bundle no longer matches the registered baseline")
    inventory=build_baseline_manifest()
    body={"schema_version":1,"engine_version":current_hash,"created_utc":inventory["created_utc"],
          "file_count":len(inventory["files"]),"engine_bundle_sha256":inventory["engine_bundle_sha256"],
          "extracted_engine_modules":inventory["extracted_engine_modules"],
          "configuration_files":inventory["configuration_files"],"dataset_files":inventory["dataset_files"],
          "champion_files":inventory["champion_files"],"files":inventory["files"]}
    snapshot_id=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    out=VERSIONS/current_hash/f"preservation_{snapshot_id[:16]}.json"
    if out.exists(): raise FileExistsError(f"Snapshot already exists; refusing to overwrite {out}")
    body["snapshot_sha256"]=snapshot_id
    out.write_text(json.dumps(body,indent=2),encoding="utf-8")
    manifest.setdefault("preservation_snapshots",[]).append({"snapshot_sha256":snapshot_id,"path":str(out.relative_to(ROOT)),"file_count":body["file_count"]})
    VERSION_MANIFEST.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return body


def _read_bundle(source: Path) -> tuple[bytes, dict[str, str]]:
    raw = source.read_bytes()
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as zf:
            files = {n: zf.read(n).decode("utf-8") for n in zf.namelist() if not n.endswith("/")}
    else:
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in obj.items()):
            raise ValueError("Expected the public engine bundle JSON mapping paths to UTF-8 source text, or a ZIP archive.")
        files = obj
    required = {"engine/runner.py", "engine/battle.py", "config/mechanics.json"}
    if not required.issubset(files):
        raise ValueError(f"Bundle is missing required public engine files: {sorted(required-set(files))}")
    return raw, files


def _csv_rows(content: str) -> list[dict[str, str]]:
    return list(csv.DictReader(content.splitlines()))


def _row_changes(old: str | None, new: str | None, key_candidates: tuple[str, ...]) -> dict[str, Any]:
    if old is None or new is None:
        return {"changed": old != new, "reason": "file added or removed"}
    a, b = _csv_rows(old), _csv_rows(new)
    if not a or not b:
        return {"changed": old != new, "old_rows": len(a), "new_rows": len(b)}
    cols = list(dict.fromkeys(list(a[0]) + list(b[0])))
    composite = len(key_candidates)>=2 and all(k in a[0] and k in b[0] for k in key_candidates[:2])
    key = None if composite else next((k for k in key_candidates if k in a[0] and k in b[0]), None)
    if key is None and not composite:
        return {"changed": old != new, "old_rows": len(a), "new_rows": len(b), "reason": "no stable key"}
    def rowkey(r): return "|".join(r.get(k,"") for k in key_candidates[:2]) if composite else r.get(key,"")
    am = {rowkey(r): r for r in a}; bm = {rowkey(r): r for r in b}
    added, removed, changed = [], [], []
    for ident in sorted(bm.keys() - am.keys()): added.append(ident)
    for ident in sorted(am.keys() - bm.keys()): removed.append(ident)
    for ident in sorted(am.keys() & bm.keys()):
        diffs = {c: {"old": am[ident].get(c), "new": bm[ident].get(c)} for c in cols
                 if am[ident].get(c) != bm[ident].get(c)}
        if diffs: changed.append({"key": ident, "fields": diffs})
    return {"changed": bool(added or removed or changed), "added": added, "removed": removed,
            "changed_rows": changed, "old_rows": len(a), "new_rows": len(b)}


def compare_bundles(old_files: dict[str, str], new_files: dict[str, str]) -> dict[str, Any]:
    all_paths = sorted(old_files.keys() | new_files.keys())
    file_changes = {p: {"old_sha256": hashlib.sha256(old_files[p].encode()).hexdigest() if p in old_files else None,
                        "new_sha256": hashlib.sha256(new_files[p].encode()).hexdigest() if p in new_files else None}
                    for p in all_paths if old_files.get(p) != new_files.get(p)}
    row_specs = {
        "pokemon": ("cynthia_data/pokemon.csv", ("identifier", "pokemon", "id")),
        "moves": ("cynthia_data/moves.csv", ("identifier", "move", "id")),
        "learnsets": ("cynthia_data/learnsets.csv", ("pokemon", "species", "identifier", "id")),
        "point_costs": ("cynthia_data/costs.csv", ("identifier", "pokemon", "species", "id")),
        "type_chart": ("cynthia_data/type_chart.csv", ("attacking_type", "defending_type")),
    }
    data = {name: _row_changes(old_files.get(path), new_files.get(path), keys) for name, (path, keys) in row_specs.items()}
    cfg = {p: {"changed": old_files.get(p) != new_files.get(p), "old": old_files.get(p), "new": new_files.get(p)}
           for p in ("config/mechanics.json", "config/unsupported_moves.json", "variants/public.json")
           if old_files.get(p) != new_files.get(p)}
    def supported_ids(files):
        raw=files.get("config/unsupported_moves.json","[]")
        try: blocked=json.loads(raw)
        except json.JSONDecodeError: blocked=[]
        blocked=blocked.get("unsupported_moves",[]) if isinstance(blocked,dict) else blocked
        blocked={str(x).strip().lower() for x in blocked}
        rows=_csv_rows(files.get("cynthia_data/moves.csv",""))
        # Current source's single source of truth: not in unsupported_moves and learnable in Gen 4.
        return {r.get("identifier","").lower() for r in rows
                if r.get("identifier") and r.get("learnable_in_gen4","").strip().lower() in {"1","true","yes"}
                and r.get("identifier","").lower() not in blocked}
    old_supported,new_supported=supported_ids(old_files),supported_ids(new_files)
    old_all={r.get("identifier","").lower() for r in _csv_rows(old_files.get("cynthia_data/moves.csv","")) if r.get("identifier")}
    new_all={r.get("identifier","").lower() for r in _csv_rows(new_files.get("cynthia_data/moves.csv","")) if r.get("identifier")}
    old_unsupported,new_unsupported=old_all-old_supported,new_all-new_supported
    supported_changes={"old_supported_count":len(old_supported),"new_supported_count":len(new_supported),
                       "added_supported":sorted(new_supported-old_supported),"removed_supported":sorted(old_supported-new_supported),
                       "old_unsupported_count":len(old_unsupported),"new_unsupported_count":len(new_unsupported),
                       "added_unsupported":sorted(new_unsupported-old_unsupported),"removed_unsupported":sorted(old_unsupported-new_unsupported)}
    return {
        "changed_files": file_changes,
        "data_changes": data,
        "configuration_changes": cfg,
        "battle_mechanics_changed_files": [p for p in file_changes if p in MECHANICS_FILES],
        "default_policy_changed_files": [p for p in file_changes if p in POLICY_FILES],
        "policy_interface_changed_files": [p for p in file_changes if p in INTERFACE_FILES],
        "supported_move_configuration_changed": any(p in file_changes for p in ("config/unsupported_moves.json", "cynthia_data/moves.csv", "cynthia_data/learnsets.csv")),
        "supported_move_changes": supported_changes,
        "review_required": bool(file_changes),
    }


def compare_with_baseline(new_files: dict[str, str]) -> dict[str, Any]:
    bundle = json.loads((BASELINE / "engine_bundle.json").read_text(encoding="utf-8"))
    return compare_bundles(bundle, new_files)


def ingest_bundle(source: Path, label: str | None = None) -> dict[str, Any]:
    """Store explicitly supplied bundle in a new immutable content-addressed version."""
    source = source.resolve()
    raw, files = _read_bundle(source)
    for rel in files:
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe bundle path: {rel}")
    bundle_hash = hashlib.sha256(raw).hexdigest()
    VERSIONS.mkdir(parents=True, exist_ok=True)
    target = VERSIONS / bundle_hash
    if target.exists():
        raise FileExistsError(f"Version already exists: {target}; refusing to overwrite it.")
    target.mkdir()
    (target / "bundle.json").write_bytes(raw)
    extracted = target / "files"
    for rel, content in files.items():
        path = (extracted / rel).resolve()
        if not path.is_relative_to(extracted.resolve()):
            raise ValueError(f"Unsafe bundle path: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(content, encoding="utf-8")
    report = compare_with_baseline(files)
    (target / "compatibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    doc = {"schema_version": 1, "bundle_sha256": bundle_hash, "label": label or source.stem,
           "source_name": source.name, "files": {p: hashlib.sha256(v.encode()).hexdigest() for p, v in sorted(files.items())},
           "comparison_to_baseline": report, "installed": False,
           "note": "Stored separately. Baseline engine and active adapter were not replaced."}
    (target / "version.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    manifest = ensure_version_manifest()
    manifest["versions"].append({"id": bundle_hash, "label": doc["label"], "bundle_sha256": bundle_hash,
                                 "stored_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                                 "bundle_path": str((target / "bundle.json").relative_to(ROOT))})
    VERSION_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return doc


def collect_public_directory_bundle(sim_dir: Path) -> dict[str, str]:
    """Collect public participant-facing engine, config, dataset, and variant files.

    Explicitly excludes ``variants_private/`` and any binary/cache files.
    """
    sim_dir = Path(sim_dir).resolve()
    files: dict[str, str] = {}
    for sub in ("engine", "config", "cynthia_data", "variants"):
        base = sim_dir / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = p.relative_to(sim_dir).as_posix()
            if rel.startswith("variants_private/") or "/variants_private/" in rel:
                continue
            files[rel] = p.read_text(encoding="utf-8")
    required = {"engine/runner.py", "engine/battle.py", "config/mechanics.json"}
    if not required.issubset(files):
        raise ValueError(f"Directory is missing required public engine files: {sorted(required - set(files))}")
    return dict(sorted(files.items()))


def ingest_directory(sim_dir: Path, label: str | None = None) -> dict[str, Any]:
    """Register an extracted public simulator directory as an immutable version."""
    sim_dir = Path(sim_dir).resolve()
    files = collect_public_directory_bundle(sim_dir)
    canonical_json = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    bundle_hash = hashlib.sha256(canonical_json).hexdigest()
    VERSIONS.mkdir(parents=True, exist_ok=True)
    target = VERSIONS / bundle_hash
    if target.exists():
        raise FileExistsError(f"Version already exists: {target}; refusing to overwrite it.")
    target.mkdir()
    (target / "bundle.json").write_bytes(canonical_json)
    extracted = target / "files"
    for rel, content in files.items():
        path = (extracted / rel).resolve()
        if not path.is_relative_to(extracted.resolve()):
            raise ValueError(f"Unsafe bundle path: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    report = compare_with_baseline(files)
    (target / "compatibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    doc = {
        "schema_version": 1,
        "bundle_sha256": bundle_hash,
        "label": label or sim_dir.name,
        "source_name": sim_dir.name,
        "files": {p: hashlib.sha256(v.encode()).hexdigest() for p, v in sorted(files.items())},
        "comparison_to_baseline": report,
        "installed": False,
        "note": "Stored separately from extracted public simulator directory (variants_private excluded). Baseline engine and active adapter were not replaced.",
    }
    (target / "version.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    manifest = ensure_version_manifest()
    manifest["versions"].append({
        "id": bundle_hash,
        "label": doc["label"],
        "bundle_sha256": bundle_hash,
        "stored_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "bundle_path": str((target / "bundle.json").relative_to(ROOT)),
    })
    VERSION_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return doc


def format_report(doc: dict[str, Any]) -> str:
    c = doc["comparison_to_baseline"]
    lines = [f"# Engine compatibility: {doc['label']}", "", f"Bundle SHA-256: `{doc['bundle_sha256']}`", "",
             "The bundle is stored separately; no active engine files were replaced.", "",
             f"Changed files: {len(c['changed_files'])}", f"Battle mechanics changes: {', '.join(c['battle_mechanics_changed_files']) or 'none'}",
             f"Default policy changes: {', '.join(c['default_policy_changed_files']) or 'none'}",
             f"Policy interface changes: {', '.join(c['policy_interface_changed_files']) or 'none'}",
             f"Supported move inputs changed: {c['supported_move_configuration_changed']}", ""]
    for name, rows in c["data_changes"].items():
        lines.append(f"## {name.replace('_',' ').title()}")
        if not rows.get("changed"): lines.append("No row changes detected.")
        else:
            lines += [f"Rows: {rows.get('old_rows')} → {rows.get('new_rows')}; added {len(rows.get('added', []))}, removed {len(rows.get('removed', []))}, modified {len(rows.get('changed_rows', []))}."]
            for row in rows.get("changed_rows", [])[:20]: lines.append(f"- `{row['key']}`: `{json.dumps(row['fields'], sort_keys=True)}`")
        lines.append("")
    lines += ["## Changed paths", *[f"- `{p}`" for p in c["changed_files"]], "", "Review required before adapting, testing, or selecting this engine."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("baseline", help="Create/verify the baseline version and project hash inventory")
    sub.add_parser("snapshot", help="Write a unique current-project preservation hash inventory")
    p = sub.add_parser("ingest", help="Store an explicitly supplied JSON bundle or ZIP without activating it")
    p.add_argument("bundle", type=Path); p.add_argument("--label")
    args = parser.parse_args(argv)
    if args.command == "baseline":
        doc = ensure_version_manifest(); print(json.dumps(doc, indent=2))
    elif args.command=="snapshot":
        doc=create_preservation_snapshot();print(json.dumps({"snapshot_sha256":doc["snapshot_sha256"],"file_count":doc["file_count"]},indent=2))
    else:
        doc = ingest_directory(args.bundle, args.label) if args.bundle.is_dir() else ingest_bundle(args.bundle, args.label)
        text = format_report(doc)
        out = VERSIONS / doc["bundle_sha256"] / "compatibility.md"
        out.write_text(text, encoding="utf-8"); print(text)


if __name__ == "__main__": main()
