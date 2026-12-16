"""
Discover recordings, preserve splits, rebuild v5, and optionally retrain.

Put verified negatives in raw_audio\\own_speech and annotated recordings in
raw_audio\\own_transients (matching <stem>_labels.txt, with label-1 regions).
Scan supported v5 folders recursively. Each NEW own recording is assumed
independent, as confirmed for this workflow; related excerpts must instead be
entered manually with a shared group before running this command.

Run from the project root:
    python -m scripts.update_dataset --dry_run
    python -m scripts.update_dataset --reviewed_new
    python -m scripts.update_dataset --reviewed_new --train

Direct execution also works: python scripts\\update_dataset.py --dry_run.

Defaults: raw_audio for recordings, manifests\\sources_v5.csv for review/splits,
datasets for datasets/audits, models for trained models. Use --dataset_dir and
--models_dir to override the output directories.

--reviewed_new confirms end-to-end review of ALL pending unreviewed own/test
and negative sources, including pending entries from an earlier scan. It never
approves public-transient proposals. Without confirmation, pending sources
are saved as unreviewed and the rebuild stops. Annotation itself is NOT
automated. Existing reviewed files changed since the last matching build
also require confirmation. Test data always stays held out.

Existing auto assignments are frozen using the matching build's source table,
or the builder's seed/val_frac when no matching snapshot exists. New groups
are split separately; existing groups keep their split. Small single-group
additions go to training. --val_frac applies only to new unassigned groups.

Manifest updates are atomic and validated; no persistent backups are made.
The latest complete v5 dataset in the dataset directory is updated in place,
or dataset_v5 is used for the first build. --output selects a different stem.
Rebuilds finish in a temporary directory before replacing the five dataset
files (audit last). Replacement errors roll back the old files; if rollback
fails, recovery files are retained and their location is reported. This is
not an atomic multi-file swap, so do not read a dataset while it is publishing.
Unchanged inputs reuse the matching dataset. --sync_only updates the manifest
without rebuilding. Models remain timestamped and train only with --train.
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import prepare_dataset_v5 as builder

OUTPUT_SUFFIXES = builder.OUTPUT_SUFFIXES


def available_path(base, suffixes=("",)):
    candidate = base
    index = 0
    while any(Path(str(candidate) + suffix).exists() for suffix in suffixes):
        index += 1
        candidate = base.with_name(f"{base.name}_{index:02d}")
    return candidate


def matching_snapshot(manifest, fingerprint, dataset_dir=None):
    directory = dataset_dir if dataset_dir is not None else manifest.parent
    candidates = sorted(directory.glob("*_audit.json"),
                        key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in candidates:
        try:
            audit = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"WARNING: ignoring malformed audit {path}: {exc}", file=sys.stderr)
            continue
        if audit.get("schema_version") != 5 or audit.get("manifest_sha256") != fingerprint:
            continue
        stem = path.with_name(path.name.removesuffix("_audit.json"))
        source_path = Path(str(stem) + "_sources.csv")
        if not source_path.is_file():
            raise ValueError(f"Matching audit has no source table: {source_path}")
        with source_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = {*builder.MANIFEST_FIELDS, "sha256", "label_sha256"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Incomplete source snapshot: {source_path}")
            rows = list(reader)
        if len({r["path"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate paths in source snapshot: {source_path}")
        return stem, {row["path"]: row for row in rows}
    return None, {}


def latest_dataset(directory):
    for path in sorted(directory.glob("*_audit.json"),
                       key=lambda p: p.stat().st_mtime_ns, reverse=True):
        try:
            audit = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"WARNING: ignoring malformed audit {path}: {exc}", file=sys.stderr)
            continue
        stem = path.with_name(path.name.removesuffix("_audit.json"))
        if audit.get("schema_version") == 5:
            if all(Path(str(stem) + suffix).is_file() for suffix in OUTPUT_SUFFIXES):
                return stem
            print(f"WARNING: ignoring incomplete dataset {stem}", file=sys.stderr)
    return directory / "dataset_v5"


def synchronise(root, manifest, reviewed_new, val_frac, seed, dataset_dir=None):
    original = manifest.read_bytes()
    fingerprint = builder.file_hash(manifest)
    existing = builder.read_manifest(root, manifest)
    original_rows = [{key: row[key] for key in builder.MANIFEST_FIELDS} for row in existing]
    snapshot_stem, snapshot = matching_snapshot(manifest, fingerprint, dataset_dir)
    changed_files = []
    if snapshot:
        if set(snapshot) != {row["path"] for row in existing}:
            raise ValueError("Matching snapshot and manifest contain different sources.")
        for row in existing:
            old = snapshot[row["path"]]
            for key in ("kind", "group", "review_status", "label_file"):
                if row[key] != old[key]:
                    raise ValueError(f"Snapshot {key} mismatch: {row['path']}")
            if old["split"] not in builder.SPLITS:
                raise ValueError(f"Unresolved snapshot split: {row['path']}")
            if row["split"] != "auto" and row["split"] != old["split"]:
                raise ValueError(f"Snapshot split mismatch: {row['path']}")
            row["split"] = old["split"]
            if any(row[key] != old[key] for key in ("sha256", "label_sha256")):
                changed_files.append(row["path"])
                if row["review_status"] == "reviewed":
                    row["review_status"] = "unreviewed"
    else:
        print(f"No matching build snapshot; freezing existing auto splits "
              f"with seed={seed}, val_frac={val_frac}.")
    builder.assign_source_splits(existing, val_frac, np.random.default_rng(seed))
    known = {builder.resolve_input(root, row["path"]) for row in existing}
    rows = list(existing)
    added = []
    for folder, kind in builder.KINDS.items():
        for path in sorted((root / folder).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in builder.AUDIO_EXT:
                continue
            path = builder.resolve_input(root, str(path.relative_to(root)))
            if path in known:
                continue
            known.add(path)
            relative = str(path.relative_to(root))
            if kind.startswith(("own_", "test_")):
                group = "recording:" + relative
            elif kind == "public_speech":
                group = "libri:" + builder.group_for(kind, path.name)
            else:
                group = "esc:" + builder.group_for(kind, path.name)
            row = dict(
                path=relative, kind=kind, group=group,
                split="test" if kind.startswith("test_") else "auto",
                review_status="proposed" if kind == "public_transients" else "unreviewed",
                label_file="",
            )
            rows.append(row)
            added.append(relative)
    pending = []
    approved = []
    for row in rows:
        if row["review_status"] != "unreviewed":
            continue
        path = builder.resolve_input(root, row["path"])
        if row["kind"] not in builder.NEGATIVE_KINDS:
            label_path = path.with_name(path.stem + "_labels.txt")
            if not row["label_file"] and label_path.is_file():
                row["label_file"] = str(label_path.relative_to(root))
        if reviewed_new and row["kind"] != "public_transients":
            if row["kind"] not in builder.NEGATIVE_KINDS:
                if not row["label_file"]:
                    raise ValueError(f"Reviewed transient needs a label file: {row['path']}")
                builder.read_regions(
                    builder.resolve_input(root, row["label_file"]), sf.info(path).duration,
                )
            row["review_status"] = "reviewed"
            approved.append(row["path"])
        else:
            pending.append(row["path"])
    builder.assign_source_splits(rows, val_frac, np.random.default_rng(seed))
    return dict(
        rows=rows, original=original, original_rows=original_rows,
        snapshot_stem=snapshot_stem, added=added, pending=pending,
        approved=approved, changed_files=changed_files,
    )


def save_manifest(root, manifest, plan, dry_run):
    projected = [{key: row[key] for key in builder.MANIFEST_FIELDS} for row in plan["rows"]]
    changed = projected != plan["original_rows"]
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=manifest.parent,
            prefix=".manifest-check-", suffix=".csv", delete=False,
        ) as f:
            temporary = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=builder.MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(projected)
        # Reuse the builder's path, schema and duplicate-content validation.
        builder.read_manifest(root, temporary)
        if changed and not dry_run:
            if manifest.read_bytes() != plan["original"]:
                raise RuntimeError("Manifest changed during update; rerun against the latest file.")
            temporary.replace(manifest)
            print(f"Updated {manifest}", flush=True)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return changed


def require_training_data(stem):
    with np.load(str(stem) + ".npz") as data:
        for split, mask_name in (("train", "train_mask"), ("val", "eval_mask")):
            y = data["y_" + split]
            mask = data[f"{mask_name}_{split}"]
            if (mask.dtype != np.bool_ or mask.shape != y.shape
                    or not np.isin(y, [0, 1]).all()):
                raise ValueError(f"Invalid labels/mask for {split}")
            if not np.any(mask & (y == 1)) or not np.any(mask & (y == 0)):
                raise ValueError(f"{split} needs supervised positive and negative endpoints "
                                 "before training. Check the audit and reviewed splits.")


def run_command(command):
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def rebuild_dataset(root, manifest, stem, seed, val_frac):
    originals = builder.dataset_output_state(stem)
    with builder.dataset_staging(stem) as staged:
        run_command([
            sys.executable, "-m", "scripts.prepare_dataset_v5",
            "--input_dir", str(root), "--manifest", str(manifest),
            "--output", str(staged), "--seed", str(seed),
            "--val_frac", str(val_frac),
        ])
        for suffix in OUTPUT_SUFFIXES:
            if not Path(str(staged) + suffix).is_file():
                raise ValueError(f"Build did not produce {staged}{suffix}")
        with Path(str(staged) + "_audit.json").open(encoding="utf-8") as f:
            audit = json.load(f)
        if audit["schema_version"] != 5 or audit["manifest_sha256"] != builder.file_hash(manifest):
            raise RuntimeError("Staged dataset does not match the current v5 manifest.")
        builder.publish_dataset(staged, stem, originals)
        print(f"Updated dataset in place: {stem}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", type=Path, default=PROJECT_ROOT / "raw_audio")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "manifests" / "sources_v5.csv")
    parser.add_argument("--dataset_dir", type=Path, default=PROJECT_ROOT / "datasets")
    parser.add_argument("--models_dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--reviewed_new", action="store_true",
                        help="confirm complete review of all pending own/test and negative sources")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--sync_only", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path,
                        help="dataset stem to create or replace (default: latest complete v5 dataset)")
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--features", choices=("core", "all"), default="all")
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train and args.sync_only:
        parser.error("--train cannot be combined with --sync_only.")
    if args.out_dir and not args.train:
        parser.error("--out_dir requires --train.")
    if not 0 < args.val_frac < 1:
        parser.error("--val_frac must be between 0 and 1.")
    root, manifest = args.input_dir.resolve(), args.manifest.resolve()
    dataset_dir, models_dir = args.dataset_dir.resolve(), args.models_dir.resolve()
    if not root.is_dir() or not manifest.is_file():
        parser.error("Existing input directory and v5 manifest are required.")
    if not dataset_dir.is_dir():
        parser.error(f"Dataset directory does not exist: {dataset_dir}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = args.output.resolve() if args.output else latest_dataset(dataset_dir)
    targets = [Path(str(stem) + suffix) for suffix in OUTPUT_SUFFIXES]
    if not stem.parent.is_dir() or manifest in targets:
        parser.error("Dataset output needs an existing parent and must not overwrite the manifest.")
    if any(path.exists() for path in targets):
        if not all(path.is_file() for path in targets):
            parser.error("Existing dataset is incomplete; choose another --output stem.")
        with targets[-1].open(encoding="utf-8") as f:
            if json.load(f).get("schema_version") != 5:
                parser.error("Only complete v5 datasets can be replaced.")
    model_dir = (args.out_dir.resolve() if args.out_dir else available_path(
        models_dir / f"gru_{stem.name}_{stamp}",
    ))
    if args.train and (model_dir.exists() or not model_dir.parent.is_dir()):
        parser.error("Model output directory must be new with an existing parent.")
    plan = synchronise(root, manifest, args.reviewed_new, args.val_frac, args.seed, dataset_dir)
    print(f"Discovered {len(plan['added'])} new recordings; "
          f"{len(plan['changed_files'])} changed existing files; "
          f"{len(plan['approved'])} review confirmations; "
          f"{len(plan['pending'])} sources still unreviewed.")
    for name in plan["added"]:
        print(f"  NEW: {name}")
    for name in plan["changed_files"]:
        print(f"  CONTENT CHANGED: {name}")
    print(f"Dataset target: {stem}.npz")
    changed = save_manifest(root, manifest, plan, args.dry_run)
    if args.dry_run:
        print("Dry run: manifest, datasets and models unchanged.")
        return
    if args.sync_only:
        print("Manifest sync complete; no dataset or model was built.")
        return
    if plan["pending"]:
        raise SystemExit(
            "STOP: unreviewed sources were saved but no dataset was built. "
            "Review recordings and labels, then rerun with --reviewed_new "
            "to confirm ALL pending own/test and negative sources."
        )
    existing_stem = plan["snapshot_stem"]
    reusable = (not changed and not plan["changed_files"] and existing_stem is not None
                and all(Path(str(existing_stem) + suffix).is_file()
                        for suffix in OUTPUT_SUFFIXES))
    if reusable and stem == existing_stem:
        print(f"No input changes; reusing {stem}.npz")
    else:
        rebuild_dataset(root, manifest, stem, args.seed, args.val_frac)
    with Path(str(stem) + "_audit.json").open(encoding="utf-8") as f:
        audit = json.load(f)
    if audit["manifest_sha256"] != builder.file_hash(manifest):
        raise RuntimeError("Built dataset does not match the current manifest.")
    for warning in audit["warnings"]:
        print(f"WARNING: {warning}")
    print(f"Dataset: {stem}.npz\nAudit: {stem}_audit.json", flush=True)
    if args.train:
        require_training_data(stem)
        run_command([
            sys.executable, "-m", "scripts.train_model_gru",
            "--data", str(stem) + ".npz", "--features", args.features,
            "--out_dir", str(model_dir), "--seed", str(args.seed),
        ])
    else:
        print("Training not requested. Add --train to train on the resulting dataset.")


if __name__ == "__main__":
    main()
