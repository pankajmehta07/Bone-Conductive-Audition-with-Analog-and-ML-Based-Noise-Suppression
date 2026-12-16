"""
Manifest-driven transient dataset builder.

Reuses v4 audio processing and causal features, but splits original sources
before augmentation and retains ALL frames, including silence and uncertainty.
Labels stay binary; train_mask_* and eval_mask_* specify trusted endpoints.
The first 40 feature frames are context-only, not deleted.

1. Initialise a manifest (default status is unreviewed):
   python -m scripts.prepare_dataset_v5 --input_dir raw_audio --init_manifest manifests\\sources_v5.csv
   Add --reviewed_existing ONLY after reviewing own/test and negative folders.
2. Edit group to identify recording sessions; set split to auto/train/val/test.
   Own training recordings conservatively share one group until edited.
3. Build, replacing the same output name after a successful staged rebuild:
   python -m scripts.prepare_dataset_v5 --input_dir raw_audio --manifest manifests\\sources_v5.csv

Outputs: dataset_v5.npz, dataset_v5_meta.csv, dataset_v5_sources.csv,
dataset_v5_events.csv, dataset_v5_audit.json. Use train_model_gru.py, not legacy
trainers which do not understand supervision masks. Proposed public events are
context-only unless --use_proposed_labels explicitly enables training on them.
Proposals NEVER contribute to evaluation. Reviewed empty label files are valid
negative recordings. Review means exhaustive annotation of the entire file.

Run commands as python -m scripts.<command> from the project root.
Direct execution with python scripts\\prepare_dataset_v5.py also works.
Source manifests live in manifests, dataset outputs in datasets, trained
models in models, and regression tests in tests. Original audio stays in raw_audio.

For ongoing additions, use python -m scripts.update_dataset --reviewed_new after reviewing
new recordings. It discovers files, preserves existing splits and replaces the
latest dataset after a successful staged build, without manifest backups.
--train optionally retrains the GRU in a new versioned model directory.

Existing outputs are replaced without prompting. During replacement, do not
read the dataset: the five files cannot be swapped atomically as one unit.
Replacement failures roll back old files; if rollback fails, recovery files
are retained and their location is reported. No persistent backups are made.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_dataset_v4 import (
    AUDIO_EXT, CONTEXT, FEATURE_NAMES, FRAME, HOP, LEAD_S, PEAK_RANGE,
    SCENE_SNR, SNR_RANGE_DB, SR, compute_features, detect_events, group_for,
    label_from_regions, load_processed, make_frames,
)

KINDS = {
    "own_speech": "own_speech",
    "own_transients": "own_transients",
    "public_speech": "public_speech",
    "public_noise": "public_noise",
    "public_transients": "public_transients",
    "test\\speech": "test_speech",
    "test\\transients": "test_transients",
}
NEGATIVE_KINDS = {"own_speech", "public_speech", "public_noise", "test_speech"}
MANIFEST_FIELDS = ["path", "kind", "group", "split", "review_status", "label_file"]
SPLITS = ("train", "val", "test")
OUTPUT_SUFFIXES = (".npz", "_meta.csv", "_sources.csv", "_events.csv", "_audit.json")


class DatasetRecoveryError(RuntimeError):
    pass


def dataset_output_state(stem):
    state = {}
    for suffix in OUTPUT_SUFFIXES:
        path = Path(str(stem) + suffix)
        if path.exists() and not path.is_file():
            raise ValueError(f"Dataset output is not a file: {path}")
        state[suffix] = (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None
    return state


@contextmanager
def dataset_staging(stem):
    workspace = Path(tempfile.mkdtemp(prefix=".dataset-update-", dir=stem.parent))
    preserve = False
    try:
        yield workspace / stem.name
    except DatasetRecoveryError:
        preserve = True
        raise
    finally:
        if not preserve:
            shutil.rmtree(workspace)


def publish_dataset(staged, stem, originals):
    for suffix, before in originals.items():
        if not Path(str(staged) + suffix).is_file():
            raise ValueError(f"Build did not produce {staged}{suffix}")
        path = Path(str(stem) + suffix)
        current = (path.stat().st_size, path.stat().st_mtime_ns) if path.exists() else None
        if current != before:
            raise RuntimeError(f"Dataset changed during rebuild: {path}; rerun the update.")
    previous = staged.parent / "previous"
    previous.mkdir()
    moved = []
    installed = []
    try:
        for suffix in OUTPUT_SUFFIXES:
            target = Path(str(stem) + suffix)
            if originals[suffix] is not None:
                old = previous / target.name
                target.replace(old)
                moved.append((old, target))
            Path(str(staged) + suffix).replace(target)
            installed.append(target)
    except (OSError, KeyboardInterrupt) as exc:
        failures = []
        old_targets = {target for _, target in moved}
        for target in reversed(installed):
            if target not in old_targets:
                try:
                    target.unlink()
                except OSError as rollback_error:
                    failures.append(str(rollback_error))
        for old, target in reversed(moved):
            try:
                old.replace(target)
            except OSError as rollback_error:
                failures.append(str(rollback_error))
        if failures:
            raise DatasetRecoveryError(
                f"Dataset replacement and rollback failed. Recovery files retained at "
                f"{staged.parent}. Errors: {'; '.join(failures)}"
            ) from exc
        raise


def init_manifest(root, destination, reviewed_existing):
    rows = []
    for folder, kind in KINDS.items():
        for path in sorted((root / folder).glob("*")):
            if not path.is_file() or path.suffix.lower() not in AUDIO_EXT:
                continue
            test = kind.startswith("test_")
            if kind.startswith("own_"):
                group = "own_session_unknown"
            elif test:
                group = "heldout_session_unknown"
            elif kind == "public_speech":
                group = "libri:" + group_for(kind, path.name)
            else:
                group = "esc:" + group_for(kind, path.name)
            labels = path.with_name(path.stem + "_labels.txt")
            status = "proposed" if kind == "public_transients" else "unreviewed"
            if reviewed_existing and kind != "public_transients":
                status = "reviewed"
            rows.append(dict(
                path=str(path.relative_to(root)), kind=kind, group=group,
                split="test" if test else "auto", review_status=status,
                label_file=str(labels.relative_to(root)) if labels.exists() else "",
            ))
    if not rows:
        raise ValueError(f"No supported audio found under {root}")
    with destination.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {destination}: {len(rows)} sources.")
    print("Edit session groups before training. Existing test-session independence "
          "must also be verified; filenames alone cannot establish it.")


def resolve_input(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing file or path outside input_dir: {relative}")
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(root, path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(MANIFEST_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires columns: {MANIFEST_FIELDS}")
        rows = [{key: value.strip() for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError("Manifest is empty.")
    seen = set()
    hashes = {}
    for row in rows:
        if (row["kind"] not in KINDS.values() or not row["group"]
                or row["split"] not in ("auto", *SPLITS)
                or row["review_status"] not in ("reviewed", "proposed", "unreviewed")):
            raise ValueError(f"Invalid manifest entry: {row}")
        audio = resolve_input(root, row["path"])
        if audio in seen:
            raise ValueError(f"Repeated manifest path: {audio}")
        seen.add(audio)
        if row["kind"].startswith("test_") and row["split"] != "test":
            raise ValueError(f"Held-out source must stay in test: {audio}")
        if row["kind"] in NEGATIVE_KINDS and row["label_file"]:
            raise ValueError(f"Negative-only kind cannot have event labels: {audio}")
        if row["label_file"]:
            resolve_input(root, row["label_file"])
        if (row["review_status"] == "reviewed"
                and row["kind"] not in NEGATIVE_KINDS and not row["label_file"]):
            raise ValueError(f"Reviewed event source needs a label file (may be empty): {audio}")
        row["sha256"] = file_hash(audio)
        previous = hashes.setdefault(row["sha256"], row["group"])
        if previous != row["group"]:
            raise ValueError(f"Identical audio files have different groups: {audio}. "
                             "Assign them the same group.")
        row["label_sha256"] = (
            file_hash(resolve_input(root, row["label_file"])) if row["label_file"] else ""
        )
    return rows


def assign_source_splits(rows, val_frac, rng):
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be between 0 and 1.")
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    buckets = {}
    for group, members in sorted(groups.items()):
        fixed = {row["split"] for row in members if row["split"] != "auto"}
        if len(fixed) > 1:
            raise ValueError(f"Group {group} crosses explicitly assigned splits: {fixed}")
        if fixed:
            split = next(iter(fixed))
            for row in members:
                row["split"] = split
        else:
            kinds = tuple(sorted({row["kind"] for row in members}))
            buckets.setdefault(kinds, []).append(group)
    for keys in buckets.values():
        shuffled = [keys[i] for i in rng.permutation(len(keys))]
        n_val = min(len(keys) - 1, max(1, round(val_frac * len(keys)))) if len(keys) > 1 else 0
        for i, group in enumerate(shuffled):
            for row in groups[group]:
                row["split"] = "val" if i < n_val else "train"


def read_regions(path, duration):
    regions = []
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip() or line.lstrip().startswith("\\"):
                continue
            parts = line.split()
            if len(parts) != 3 or parts[2] not in ("0", "1"):
                raise ValueError(f"{path}:{number}: expected start, end, binary label")
            start, end = float(parts[0]), float(parts[1])
            if not (np.isfinite(start) and np.isfinite(end)
                    and 0 <= start < end <= duration + 1 / SR):
                raise ValueError(f"{path}:{number}: invalid interval for {duration:.6f}s audio")
            if parts[2] == "1":
                regions.append((start, min(end, duration)))
    merged = []
    for start, end in sorted(regions):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def make_stream(row, audio, regions, rng, source_id, use_proposed=False,
                background=None, lead_samples=0, snr_db=None, background_offset=0):
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    scale = rng.uniform(*PEAK_RANGE) / peak if peak > 1e-9 else 1.0
    frames, starts = make_frames((audio * scale).astype(np.float32))
    if not len(frames):
        raise ValueError(f"Audio is shorter than one frame: {row['path']}")
    features, valid = compute_features(frames)
    labels = label_from_regions(starts, regions)
    reviewed = row["review_status"] == "reviewed"
    train_mask = valid & reviewed
    eval_mask = train_mask.copy()
    if use_proposed and row["review_status"] == "proposed":
        train_mask |= valid & (labels == 1)
    if background is not None and not reviewed:
        # A frame straddling the clip boundary is not verified background.
        train_mask |= valid & (starts + FRAME <= lead_samples)
    return dict(
        row=row, source=source_id, background=background, snr_db=snr_db,
        background_offset_s=background_offset / SR, gain=scale, regions=regions,
        X=frames, F=features, y=labels, train_mask=train_mask,
        eval_mask=eval_mask, starts=starts,
    )


def sample_background(pool, length, rng, cache):
    row = pool[int(rng.integers(len(pool)))]
    audio = cache[row["path"]]
    if len(audio) < length:
        audio = np.tile(audio, int(np.ceil(length / len(audio))))
    offset = int(rng.integers(len(audio) - length + 1))
    return row, audio[offset:offset + length].copy(), offset


def build_streams(root, rows, rng, mix_copies, scenes_per_clip, scene_snr,
                  use_proposed):
    cache = {row["path"]: load_processed(str(resolve_input(root, row["path"])))
             for row in rows}
    for path, audio in cache.items():
        if len(audio) < FRAME or not np.isfinite(audio).all():
            raise ValueError(f"Empty, too short, or non-finite audio: {path}")
    pools = {split: [r for r in rows if r["split"] == split
                     and r["kind"] in NEGATIVE_KINDS
                     and r["review_status"] == "reviewed"
                     and np.any(cache[r["path"]])] for split in SPLITS}
    noise_pools = {s: [r for r in pools[s] if r["kind"] == "public_noise"]
                   for s in SPLITS}
    streams = []
    warnings = []
    for row in rows:
        audio = cache[row["path"]]
        regions = []
        if row["label_file"]:
            regions = read_regions(resolve_input(root, row["label_file"]), len(audio) / SR)
        elif row["review_status"] == "proposed" and row["kind"] == "public_transients":
            regions, _ = detect_events(audio)
        source = row["path"]
        public = row["kind"] == "public_transients"
        pool = pools[row["split"]]
        if public and scenes_per_clip and row["split"] != "test":
            if not pool:
                warnings.append(f"No reviewed background in {row['split']}; "
                                f"kept {source} without scene mixing.")
            else:
                lead = int(LEAD_S * SR)
                shifted = [(s + LEAD_S, e + LEAD_S) for s, e in regions]
                fr, _ = make_frames(audio)
                peak_rms = float(np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1)).max())
                for i in range(scenes_per_clip):
                    bg, mixed, offset = sample_background(pool, lead + len(audio), rng, cache)
                    snr = float(rng.uniform(*scene_snr))
                    rms = float(np.sqrt(np.mean(mixed.astype(np.float64) ** 2)))
                    if rms <= 1e-12:
                        raise ValueError(f"Silent background segment: {bg['path']}")
                    mixed *= peak_rms / (rms * 10 ** (snr / 20))
                    mixed[lead:] += audio
                    streams.append(make_stream(
                        row, mixed, shifted, rng, f"{source}__scene{i + 1}",
                        use_proposed, bg, lead, snr, offset,
                    ))
                continue
        streams.append(make_stream(row, audio, regions, rng, source, use_proposed))
        if (row["kind"] not in ("own_speech", "public_speech")
                or row["split"] == "test" or row["review_status"] != "reviewed"):
            continue
        noise_pool = noise_pools[row["split"]]
        if mix_copies and not noise_pool:
            warnings.append(f"No reviewed noise in {row['split']}; no speech mixes for {source}.")
        for i in range(mix_copies if noise_pool else 0):
            bg, noise, offset = sample_background(noise_pool, len(audio), rng, cache)
            s_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
            n_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
            if n_rms <= 1e-12 or s_rms <= 1e-12:
                raise ValueError(f"Cannot mix silent speech/noise: {source}, {bg['path']}")
            snr = float(rng.uniform(*SNR_RANGE_DB))
            mixed = audio + noise * (s_rms / (n_rms * 10 ** (snr / 20)))
            streams.append(make_stream(
                row, mixed, [], rng, f"{source}__mix{i + 1}",
                background=bg, snr_db=snr, background_offset=offset,
            ))
    return streams, warnings


def audit_dataset(rows, streams, warnings, seed, use_proposed):
    ownership = {}
    for row in rows:
        for key in ("group", "sha256"):
            identity = (key, row[key])
            if ownership.setdefault(identity, row["split"]) != row["split"]:
                raise ValueError(f"Cross-split {key}: {row['path']}")
    report = dict(schema_version=5, seed=seed, use_proposed_labels=use_proposed,
                  source_count=len(rows), stream_count=len(streams), splits={},
                  cross_split_group_overlap=0, cross_split_file_hash_overlap=0,
                  warnings=list(warnings))
    if any("session_unknown" in r["group"] for r in rows):
        report["warnings"].append(
            "Own-session grouping is unresolved. Own training files are kept together; "
            "verify held-out session independence and assign real session groups in the manifest."
        )
    for split in SPLITS:
        selected = [u for u in streams if u["row"]["split"] == split]
        stats = dict(frames=0, class0_frames=0, class1_frames=0,
                     train_endpoints=0, eval_endpoints=0, reviewed_positive_frames=0,
                     event_regions=0, reviewed_event_regions=0,
                     reviewed_events_without_eligible_endpoint=0)
        for unit in selected:
            bg = unit["background"]
            if bg is not None and bg["split"] != split:
                raise ValueError(f"Cross-split background: {unit['source']}")
            y = unit["y"]
            stats["frames"] += len(y)
            stats["class0_frames"] += int((y == 0).sum())
            stats["class1_frames"] += int(y.sum())
            stats["train_endpoints"] += int(unit["train_mask"].sum())
            stats["eval_endpoints"] += int(unit["eval_mask"].sum())
            stats["reviewed_positive_frames"] += int(((y == 1) & unit["eval_mask"]).sum())
            stats["event_regions"] += len(unit["regions"])
            if unit["row"]["review_status"] == "reviewed":
                stats["reviewed_event_regions"] += len(unit["regions"])
                for region in unit["regions"]:
                    covered = label_from_regions(unit["starts"], [region]).astype(bool)
                    if not np.any(covered & unit["eval_mask"]):
                        stats["reviewed_events_without_eligible_endpoint"] += 1
        report["splits"][split] = stats
        if not stats["reviewed_positive_frames"]:
            report["warnings"].append(f"{split}: no reviewed positive endpoints. "
                                      "Do not interpret this as a validated detector.")
        if stats["reviewed_events_without_eligible_endpoint"]:
            report["warnings"].append(f"{split}: reviewed events occur entirely during "
                                      "feature warm-up; see event table.")
    if report["splits"]["test"]["reviewed_event_regions"] < 100:
        report["warnings"].append("Test has fewer than 100 reviewed event regions; "
                                  "collect more independent held-out events.")
    return report


def export_dataset(stem, rows, streams, report):
    originals = dataset_output_state(stem)
    if any(state is not None for state in originals.values()):
        with dataset_staging(stem) as staged:
            export_dataset(staged, rows, streams, report)
            publish_dataset(staged, stem, originals)
        return
    arrays = dict(schema_version=np.array(5), feature_names=np.array(FEATURE_NAMES))
    for split in SPLITS:
        selected = [u for u in streams if u["row"]["split"] == split]
        for name, shape, dtype in (
            ("X", (0, FRAME), np.float32), ("F", (0, len(FEATURE_NAMES)), np.float32),
            ("y", (0,), np.int8), ("train_mask", (0,), bool), ("eval_mask", (0,), bool),
        ):
            arrays[f"{name}_{split}"] = (
                np.concatenate([u[name] for u in selected]) if selected
                else np.empty(shape, dtype=dtype)
            )
    with Path(str(stem) + ".npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    source_fields = MANIFEST_FIELDS + ["sha256", "label_sha256"]
    with Path(str(stem) + "_sources.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=source_fields)
        writer.writeheader()
        writer.writerows(rows)
    meta_fields = [
        "split_index", "split", "folder", "group", "source_file", "start_s",
        "end_s", "label", "train_mask", "eval_mask", "review_status",
        "foreground_source", "background_source", "background_group",
        "snr_db", "background_offset_s", "peak_gain",
    ]
    with Path(str(stem) + "_meta.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(meta_fields)
        for split in SPLITS:
            index = 0
            for unit in streams:
                row = unit["row"]
                if row["split"] != split:
                    continue
                bg = unit["background"]
                for i, start in enumerate(unit["starts"]):
                    writer.writerow([
                        index, split, row["kind"], row["group"], unit["source"],
                        f"{start / SR:.6f}", f"{(start + FRAME) / SR:.6f}",
                        int(unit["y"][i]), int(unit["train_mask"][i]),
                        int(unit["eval_mask"][i]), row["review_status"], row["path"],
                        bg["path"] if bg else "", bg["group"] if bg else "",
                        unit["snr_db"], unit["background_offset_s"], unit["gain"],
                    ])
                    index += 1
    with Path(str(stem) + "_events.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "source_file", "event_id", "start_s", "end_s",
                         "review_status", "eligible_for_evaluation"])
        for unit in streams:
            for i, (start, end) in enumerate(unit["regions"]):
                covered = label_from_regions(unit["starts"], [(start, end)]).astype(bool)
                writer.writerow([
                    unit["row"]["split"], unit["source"], i, start, end,
                    unit["row"]["review_status"],
                    int(np.any(covered & unit["eval_mask"])),
                ])
    with Path(str(stem) + "_audit.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--init_manifest", type=Path)
    parser.add_argument("--reviewed_existing", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "datasets" / "dataset_v5")
    parser.add_argument("--val_frac", type=float, default=0.2)
    parser.add_argument("--mix_copies", type=int, default=1)
    parser.add_argument("--scenes_per_clip", type=int, default=2)
    parser.add_argument("--scene_snr_min", type=float, default=SCENE_SNR[0])
    parser.add_argument("--scene_snr_max", type=float, default=SCENE_SNR[1])
    parser.add_argument("--use_proposed_labels", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    if not root.is_dir():
        parser.error(f"Not an audio directory: {root}")
    if args.init_manifest:
        if args.manifest:
            parser.error("Use --init_manifest or --manifest, not both.")
        init_manifest(root, args.init_manifest, args.reviewed_existing)
        return
    if not args.manifest or args.reviewed_existing:
        parser.error("Building requires --manifest; --reviewed_existing is only for initialisation.")
    if (args.mix_copies < 0 or args.scenes_per_clip < 0
            or not np.isfinite([args.scene_snr_min, args.scene_snr_max]).all()
            or args.scene_snr_min > args.scene_snr_max):
        parser.error("Copy counts must be nonnegative and SNR bounds finite and ordered.")
    if not args.output.parent.is_dir():
        parser.error(f"Output parent does not exist: {args.output.parent}")
    if args.manifest.resolve() in [
        Path(str(args.output) + suffix).resolve() for suffix in OUTPUT_SUFFIXES
    ]:
        parser.error("Dataset output must not overwrite the input manifest.")
    dataset_output_state(args.output)
    rng = np.random.default_rng(args.seed)
    rows = read_manifest(root, args.manifest)
    assign_source_splits(rows, args.val_frac, rng)
    print(f"Assigned {len(rows)} original sources before augmentation.", flush=True)
    streams, warnings = build_streams(
        root, rows, rng, args.mix_copies, args.scenes_per_clip,
        (args.scene_snr_min, args.scene_snr_max), args.use_proposed_labels,
    )
    report = audit_dataset(rows, streams, warnings, args.seed, args.use_proposed_labels)
    report["build_options"] = dict(
        val_frac=args.val_frac, mix_copies=args.mix_copies,
        scenes_per_clip=args.scenes_per_clip,
        scene_snr_db=[args.scene_snr_min, args.scene_snr_max],
    )
    report["manifest_sha256"] = file_hash(args.manifest)
    report["preprocessing"] = dict(
        sample_rate=SR, frame_samples=FRAME, hop_samples=HOP,
        feature_warmup_frames=CONTEXT, bandpass_hz=[100, 3400],
        peak_range=list(PEAK_RANGE), speech_snr_db=list(SNR_RANGE_DB),
        scene_lead_seconds=LEAD_S,
    )
    export_dataset(args.output, rows, streams, report)
    print(json.dumps(report, indent=2))
    print(f"Saved dataset and audit under {args.output}")


if __name__ == "__main__":
    main()
