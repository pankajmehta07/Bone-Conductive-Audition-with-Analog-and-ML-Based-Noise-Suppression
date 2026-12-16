import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import prepare_dataset_v5 as builder
from scripts import update_dataset as updater


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / "raw_audio"
        self.manifest = self.directory / "sources.csv"
        entries = [
            ("own_speech", "negative1.wav", "train", ""),
            ("own_speech", "negative2.wav", "val", ""),
            ("own_transients", "hit1.wav", "train", "0.5\t0.52\t1\n"),
            ("own_transients", "hit2.wav", "val", "0.5\t0.52\t1\n"),
            ("test\\transients", "test1.wav", "test", "0.5\t0.52\t1\n"),
            ("public_noise", "esc50_1-123-A-40.wav", "auto", ""),
            ("public_noise", "esc50_1-456-A-40.wav", "auto", ""),
        ]
        rows = []
        for folder, name, split, labels in entries:
            path = self.audio(folder, name, labels)
            kind = builder.KINDS[folder]
            group = ("esc:" + builder.group_for(kind, name)
                     if kind == "public_noise" else name)
            rows.append(dict(
                path=str(path.relative_to(self.root)), kind=kind, group=group,
                split=split, review_status="reviewed",
                label_file=str(path.with_name(path.stem + "_labels.txt").relative_to(self.root))
                if labels else "",
            ))
        with self.manifest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=builder.MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        checked = builder.read_manifest(self.root.resolve(), self.manifest)
        builder.assign_source_splits(checked, .2, np.random.default_rng(17))
        streams, warnings = builder.build_streams(
            self.root, checked, np.random.default_rng(17), 0, 0, (6, 40), False,
        )
        audit = builder.audit_dataset(checked, streams, warnings, 17, False)
        audit["manifest_sha256"] = builder.file_hash(self.manifest)
        self.baseline = self.directory / "baseline"
        builder.export_dataset(self.baseline, checked, streams, audit)
        self.initial_splits = {r["path"]: r["split"] for r in checked}

    def audio(self, folder, name, labels=""):
        path = self.root / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        seed = sum(name.encode())
        rng = np.random.default_rng(seed)
        audio = rng.normal(0, .01, builder.SR).astype(np.float32)
        if labels:
            audio[8000:8080] += .5
        sf.write(path, audio, builder.SR)
        if labels:
            path.with_name(path.stem + "_labels.txt").write_text(labels)
        return path

    def plan(self, reviewed=False):
        return updater.synchronise(
            self.root.resolve(), self.manifest, reviewed, .2, 42,
        )

    def cli(self, *arguments):
        with patch("sys.argv", [
            "update_dataset.py", "--input_dir", str(self.root),
            "--manifest", str(self.manifest), "--dataset_dir", str(self.directory),
            "--models_dir", str(self.directory), *map(str, arguments),
        ]), contextlib.redirect_stdout(io.StringIO()):
            updater.main()

    def test_direct_script_launches_from_another_directory(self):
        cases = [
            ("update_dataset.py", [
                "--input_dir", str(self.root), "--manifest", str(self.manifest),
                "--dataset_dir", str(self.directory), "--dry_run",
            ], 0, "Dry run: manifest, datasets and models unchanged."),
            ("prepare_dataset_v5.py", ["--help"], 0, "--manifest"),
            ("train_model_gru.py", ["--sequence_length", "1"], 1,
             "ERROR: --sequence_length must be at least 2."),
        ]
        original = self.manifest.read_bytes()
        for filename, arguments, returncode, message in cases:
            with self.subTest(script=filename):
                result = subprocess.run(
                    [sys.executable, str(updater.PROJECT_ROOT / "scripts" / filename),
                     *arguments],
                    cwd=self.directory, capture_output=True, text=True,
                )
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, returncode, output)
                self.assertIn(message, output)
        self.assertEqual(self.manifest.read_bytes(), original)

    def test_existing_splits_stay_fixed_when_new_groups_arrive(self):
        self.audio("own_transients", "new_hit.wav", "0.5\t0.52\t1\n")
        self.audio("public_noise", "esc50_2-123-B-40.wav")
        self.audio("public_noise", "esc50_2-999-B-40.wav")
        plan = self.plan()
        assigned = {r["path"]: r for r in plan["rows"]}
        for path, split in self.initial_splits.items():
            self.assertEqual(assigned[path]["split"], split)
        old = assigned[str(Path("public_noise") / "esc50_1-123-A-40.wav")]
        new = assigned[str(Path("public_noise") / "esc50_2-123-B-40.wav")]
        self.assertEqual(old["group"], new["group"])
        self.assertEqual(old["split"], new["split"])
        self.assertEqual(len(plan["added"]), 3)
        self.assertTrue(all(r["split"] in builder.SPLITS for r in plan["rows"]))

    def test_separate_manifest_dataset_and_model_directories(self):
        manifest_dir = self.directory / "manifests"
        dataset_dir = self.directory / "datasets"
        models_dir = self.directory / "models"
        for directory in (manifest_dir, dataset_dir, models_dir):
            directory.mkdir()
        self.manifest = self.manifest.rename(manifest_dir / self.manifest.name)
        relocated = dataset_dir / self.baseline.name
        for suffix in updater.OUTPUT_SUFFIXES:
            Path(str(self.baseline) + suffix).rename(Path(str(relocated) + suffix))
        self.baseline = relocated
        self.audio("own_transients", "new.wav", "0.5\t0.52\t1\n")

        plan = updater.synchronise(
            self.root.resolve(), self.manifest, True, .2, 42, dataset_dir,
        )
        self.assertEqual(plan["snapshot_stem"], self.baseline)
        assigned = {row["path"]: row["split"] for row in plan["rows"]}
        for path, split in self.initial_splits.items():
            self.assertEqual(assigned[path], split)

        arguments = ("--dataset_dir", dataset_dir, "--models_dir", models_dir)
        self.cli("--reviewed_new", *arguments)
        with Path(str(self.baseline) + "_audit.json").open() as f:
            audit = json.load(f)
        self.assertEqual(audit["source_count"], 8)
        self.assertEqual(audit["manifest_sha256"], builder.file_hash(self.manifest))
        self.assertEqual(
            {path.name for path in dataset_dir.iterdir()},
            {self.baseline.name + suffix for suffix in updater.OUTPUT_SUFFIXES},
        )
        with patch.object(updater, "run_command") as run:
            self.cli("--train", *arguments)
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[1:3], ["-m", "scripts.train_model_gru"])
        self.assertEqual(command[command.index("--data") + 1], str(self.baseline) + ".npz")
        self.assertEqual(Path(command[command.index("--out_dir") + 1]).parent, models_dir)

    def test_pending_review_then_one_command_rebuild_and_opt_in_training(self):
        self.audio("own_speech", "negative_new.wav")
        self.audio("own_transients", "hit_new.wav", "0.5\t0.52\t1\n")
        output = self.directory / "rebuilt"
        with self.assertRaisesRegex(SystemExit, "unreviewed sources"):
            self.cli("--output", output)
        self.assertFalse(output.with_suffix(".npz").exists())
        pending = builder.read_manifest(self.root, self.manifest)
        self.assertEqual(sum(r["review_status"] == "unreviewed" for r in pending), 2)
        self.cli("--reviewed_new", "--output", output)
        self.assertTrue(output.with_suffix(".npz").exists())
        self.assertFalse(list(self.directory.glob("gru_*")))
        saved = builder.read_manifest(self.root, self.manifest)
        self.assertTrue(all(r["review_status"] == "reviewed" for r in saved))
        self.assertEqual(len(saved), 9)
        with Path(str(output) + "_audit.json").open() as f:
            audit = json.load(f)
        self.assertEqual(audit["manifest_sha256"], builder.file_hash(self.manifest))
        with Path(str(output) + "_sources.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["path"] in self.initial_splits:
                    self.assertEqual(row["split"], self.initial_splits[row["path"]])
        self.assertFalse(list(self.directory.glob("sources_backup_*.csv")))
        before = {p.name for p in self.directory.iterdir()}
        with patch.object(updater, "run_command") as run:
            self.cli("--train")
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[1:3], ["-m", "scripts.train_model_gru"])
        self.assertEqual(command[command.index("--data") + 1], str(output) + ".npz")
        self.assertEqual(command[command.index("--features") + 1], "all")
        self.assertEqual(before, {p.name for p in self.directory.iterdir()})
        first_model = Path(command[command.index("--out_dir") + 1])
        first_model.mkdir()
        with patch.object(updater, "run_command") as run:
            self.cli("--train")
        second_command = run.call_args.args[0]
        second_model = Path(second_command[second_command.index("--out_dir") + 1])
        self.assertNotEqual(first_model, second_model)
        self.assertTrue(first_model.is_dir())

    def test_missing_labels_cannot_be_approved(self):
        self.audio("own_transients", "unlabeled.wav")
        original = self.manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, "needs a label file"):
            self.plan(reviewed=True)
        self.assertEqual(self.manifest.read_bytes(), original)

    def test_changed_reviewed_inputs_need_new_confirmation(self):
        path = self.root / "own_transients" / "hit1_labels.txt"
        path.write_text("0.6\t0.62\t1\n")
        plan = self.plan()
        self.assertIn(str(Path("own_transients") / "hit1.wav"), plan["changed_files"])
        self.assertIn(str(Path("own_transients") / "hit1.wav"), plan["pending"])
        confirmed = self.plan(reviewed=True)
        self.assertFalse(confirmed["pending"])
        self.assertEqual(len(confirmed["approved"]), 1)

    def test_dry_run_changes_nothing_and_duplicate_audio_is_rejected(self):
        new = self.audio("own_speech", "new.wav")
        original = self.manifest.read_bytes()
        files_before = {p.name for p in self.directory.iterdir()}
        self.cli("--dry_run")
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(files_before, {p.name for p in self.directory.iterdir()})
        new.write_bytes((self.root / "own_speech" / "negative1.wav").read_bytes())
        with self.assertRaisesRegex(ValueError, "Identical audio"):
            updater.save_manifest(self.root, self.manifest, self.plan(), False)
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertFalse(list(self.directory.glob(".manifest-check-*")))

    def test_manifest_concurrent_edits_and_outputs_are_protected(self):
        plan = self.plan()
        with self.manifest.open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(RuntimeError, "changed during update"):
            updater.save_manifest(self.root, self.manifest, plan, False)
        original = self.manifest.read_bytes()
        incomplete = self.directory / "incomplete"
        incomplete.with_suffix(".npz").write_bytes(b"unfinished")
        with self.assertRaises(SystemExit):
            self.cli("--output", incomplete)
        self.assertEqual(self.manifest.read_bytes(), original)
        selected = updater.available_path(self.baseline, updater.OUTPUT_SUFFIXES)
        self.assertNotEqual(selected, self.baseline)
        self.assertFalse(selected.with_suffix(".npz").exists())

    def test_failed_build_never_starts_training(self):
        self.audio("own_transients", "new.wav", "0.5\t0.52\t1\n")
        original = {s: Path(str(self.baseline) + s).read_bytes()
                    for s in updater.OUTPUT_SUFFIXES}
        with patch.object(updater, "run_command",
                          side_effect=subprocess.CalledProcessError(1, ["builder"])) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                self.cli("--reviewed_new", "--train")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][1:3], ["-m", "scripts.prepare_dataset_v5"])
        for suffix, content in original.items():
            self.assertEqual(Path(str(self.baseline) + suffix).read_bytes(), content)
        self.assertFalse(list(self.directory.glob(".dataset-update-*")))

    def test_new_test_recordings_never_enter_train_or_validation(self):
        self.audio("test\\transients", "new_test.wav", "0.5\t0.52\t1\n")
        plan = self.plan(reviewed=True)
        added = next(r for r in plan["rows"] if r["path"] in plan["added"])
        self.assertEqual(added["split"], "test")
        self.assertEqual(added["review_status"], "reviewed")

    def test_latest_dataset_is_updated_without_new_names_or_backups(self):
        self.audio("own_transients", "new.wav", "0.5\t0.52\t1\n")
        before = {p.name for p in self.directory.iterdir()}
        self.cli("--reviewed_new")
        self.assertEqual(before, {p.name for p in self.directory.iterdir()})
        with Path(str(self.baseline) + "_audit.json").open() as f:
            audit = json.load(f)
        self.assertEqual(audit["source_count"], 8)
        self.assertEqual(audit["manifest_sha256"], builder.file_hash(self.manifest))
        self.assertEqual(updater.latest_dataset(self.directory), self.baseline)

    def test_prepare_command_replaces_the_same_output_without_prompting(self):
        before = {p.name for p in self.directory.iterdir()}
        with patch("sys.argv", [
            "prepare_dataset_v5.py", "--input_dir", str(self.root),
            "--manifest", str(self.manifest), "--output", str(self.baseline),
            "--mix_copies", "0", "--scenes_per_clip", "0",
        ]), contextlib.redirect_stdout(io.StringIO()):
            builder.main()
        with Path(str(self.baseline) + "_audit.json").open() as f:
            audit = json.load(f)
        self.assertEqual(audit["seed"], 42)
        self.assertEqual(audit["source_count"], 7)
        self.assertEqual(before, {p.name for p in self.directory.iterdir()})
        with np.load(str(self.baseline) + ".npz") as data:
            self.assertEqual(int(data["schema_version"]), 5)

    def test_incomplete_staged_build_does_not_replace_working_dataset(self):
        original = {s: Path(str(self.baseline) + s).read_bytes()
                    for s in updater.OUTPUT_SUFFIXES}
        with patch.object(updater, "run_command"):
            with self.assertRaisesRegex(ValueError, "did not produce"):
                self.cli("--output", self.baseline)
        for suffix, content in original.items():
            self.assertEqual(Path(str(self.baseline) + suffix).read_bytes(), content)
        self.assertFalse(list(self.directory.glob(".dataset-update-*")))

    def test_publication_failure_restores_all_previous_outputs(self):
        self.audio("own_transients", "new.wav", "0.5\t0.52\t1\n")
        original = {s: Path(str(self.baseline) + s).read_bytes()
                    for s in updater.OUTPUT_SUFFIXES}
        replace = Path.replace

        def fail_meta(path, target):
            if (path.parent.name.startswith(".dataset-update-")
                    and path.name.endswith("_meta.csv")):
                raise PermissionError("Simulated locked metadata file")
            return replace(path, target)

        with patch.object(Path, "replace", fail_meta):
            with self.assertRaisesRegex(PermissionError, "locked metadata"):
                self.cli("--reviewed_new")
        for suffix, content in original.items():
            self.assertEqual(Path(str(self.baseline) + suffix).read_bytes(), content)
        self.assertFalse(list(self.directory.glob(".dataset-update-*")))

    def test_failed_rollback_retains_and_reports_recovery_files(self):
        self.audio("own_transients", "new.wav", "0.5\t0.52\t1\n")
        original_npz = self.baseline.with_suffix(".npz").read_bytes()
        replace = Path.replace

        def fail_replacement_and_rollback(path, target):
            if (path.parent.name.startswith(".dataset-update-")
                    and path.name.endswith("_meta.csv")):
                raise PermissionError("Simulated publication failure")
            if path.parent.name == "previous" and path.suffix == ".npz":
                raise PermissionError("Simulated rollback failure")
            return replace(path, target)

        with patch.object(Path, "replace", fail_replacement_and_rollback):
            with self.assertRaisesRegex(RuntimeError, "Recovery files retained"):
                self.cli("--reviewed_new")
        recovery = list(self.directory.glob(".dataset-update-*"))
        self.assertEqual(len(recovery), 1)
        self.assertEqual((recovery[0] / "previous" / "baseline.npz").read_bytes(), original_npz)


if __name__ == "__main__":
    unittest.main()
