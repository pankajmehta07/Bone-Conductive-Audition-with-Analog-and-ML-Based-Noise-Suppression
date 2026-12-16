import csv
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import prepare_dataset_v5 as builder
from scripts import train_model_gru as gru


def source(path="clip.wav", kind="own_transients", group="session", split="train",
           status="reviewed", labels="clip_labels.txt"):
    return dict(path=path, kind=kind, group=group, split=split,
                review_status=status, label_file=labels, sha256=path,
                label_sha256=labels)


class DatasetTests(unittest.TestCase):
    def test_silence_and_unknown_frames_remain_sequence_context(self):
        rng = np.random.default_rng(42)
        audio = np.zeros(builder.SR, dtype=np.float32)
        audio[8000:8160] = 0.5
        unit = builder.make_stream(
            source(status="unreviewed"), audio, [(0.5, 0.51)], rng, "clip.wav",
        )
        self.assertEqual(len(unit["y"]), 199)
        np.testing.assert_array_equal(np.diff(unit["starts"]), builder.HOP)
        self.assertTrue(np.isfinite(unit["F"]).all())
        self.assertFalse(unit["train_mask"].any())
        self.assertFalse(unit["eval_mask"].any())
        meta = [dict(source_file="clip.wav", folder="own_transients",
                     start_s=str(t / builder.SR)) for t in unit["starts"]]
        sequences = gru.make_sequences(
            unit["F"], unit["y"], unit["train_mask"], meta, 40,
        )
        self.assertEqual(int(sequences[1].sum()), int(unit["y"].sum()))
        self.assertFalse(sequences[2].any())

    def test_proposed_labels_never_become_evaluation_truth(self):
        audio = np.ones(builder.SR, dtype=np.float32)
        background = source(path="noise.wav", kind="public_noise", labels="")
        for enabled in (False, True):
            unit = builder.make_stream(
                source(status="proposed"), audio, [(0.6, 0.65)],
                np.random.default_rng(3), "scene", enabled, background, 8000,
            )
            positive = unit["y"] == 1
            self.assertEqual(bool(unit["train_mask"][positive].any()), enabled)
            self.assertFalse(unit["eval_mask"].any())
            self.assertTrue(unit["train_mask"][40:99].all())
            self.assertFalse(unit["train_mask"][99])
            self.assertFalse(unit["train_mask"][:40].any())

    def test_global_groups_and_explicit_test_are_preserved(self):
        rows = [
            source("noise.wav", "public_noise", "esc:1", "auto", labels=""),
            source("hit.wav", "public_transients", "esc:1", "auto", "proposed"),
            source("other.wav", "public_noise", "esc:2", "auto", labels=""),
            source("own1.wav", group="own_session_unknown", split="auto"),
            source("own2.wav", group="own_session_unknown", split="auto"),
            source("test.wav", "test_transients", "heldout", "test"),
        ]
        builder.assign_source_splits(rows, 0.2, np.random.default_rng(4))
        self.assertEqual(rows[0]["split"], rows[1]["split"])
        self.assertEqual(rows[3]["split"], rows[4]["split"])
        self.assertEqual(rows[5]["split"], "test")
        conflicting = [source(group="same", split="train"), source(group="same", split="test")]
        with self.assertRaisesRegex(ValueError, "crosses"):
            builder.assign_source_splits(conflicting, 0.2, np.random.default_rng(4))

    def test_reviewed_empty_labels_and_invalid_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "labels.txt"
            path.write_text("")
            self.assertEqual(builder.read_regions(path, 1.0), [])
            unit = builder.make_stream(
                source(), np.zeros(builder.SR, dtype=np.float32), [],
                np.random.default_rng(3), "negative.wav",
            )
            self.assertEqual(int(unit["train_mask"].sum()), 159)
            self.assertFalse(unit["y"].any())
            for text in ("0\t2\t1", "0\t0.1\tbang", "nan\t0.1\t1", "bad label"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    builder.read_regions(path, 1.0)

    def test_end_to_end_provenance_masks_and_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for i, split in enumerate(builder.SPLITS):
                time = np.arange(builder.SR) / builder.SR
                noise = (0.02 * np.sin(2 * np.pi * (110 + i * 31) * time)).astype(np.float32)
                speech = (0.03 * np.sin(2 * np.pi * (230 + i * 41) * time)).astype(np.float32)
                hit = np.zeros(builder.SR, dtype=np.float32)
                hit[8000:8080] = np.linspace(0.7 - 0.1 * i, 0, 80)
                for kind, audio in (("public_noise", noise), ("public_speech", speech),
                                    ("public_transients", hit)):
                    name = f"{split}_{kind}.wav"
                    sf.write(root / name, audio, builder.SR)
                    labels = ""
                    if kind == "public_transients":
                        labels = name + ".txt"
                        (root / labels).write_text("0.5\t0.52\t1\n")
                    rows.append(source(name, kind, name, split,
                                       "proposed" if labels else "reviewed", labels))
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=builder.MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerows({k: r[k] for k in builder.MANIFEST_FIELDS} for r in rows)
            checked = builder.read_manifest(root, manifest)
            streams, warnings = builder.build_streams(
                root, checked, np.random.default_rng(42), 1, 2, (6, 12), True,
            )
            report = builder.audit_dataset(checked, streams, warnings, 42, True)
            for unit in streams:
                if unit["background"]:
                    self.assertEqual(unit["row"]["split"], unit["background"]["split"])
                if unit["row"]["split"] == "test":
                    self.assertIsNone(unit["background"])
            stem = root / "dataset"
            builder.export_dataset(stem, checked, streams, report)
            with np.load(str(stem) + ".npz") as data:
                sizes = {s: len(data["y_" + s]) for s in builder.SPLITS}
                metadata = gru.load_meta(str(stem) + "_meta.csv", sizes)
                labels = {s: data["y_" + s] for s in builder.SPLITS}
                version, masks = gru.load_supervision(data, labels, metadata)
                self.assertEqual(version, 5)
                for split in builder.SPLITS:
                    self.assertEqual(data["X_" + split].shape, (sizes[split], 160))
                    self.assertEqual(data["F_" + split].shape, (sizes[split], 9))
                    self.assertTrue(np.isfinite(data["F_" + split]).all())
                    self.assertFalse(masks[split]["eval_mask"][labels[split] == 1].any())
                sequences = gru.make_sequences(
                    data["F_train"], labels["train"], masks["train"]["train_mask"],
                    metadata["train"], 40,
                )
                self.assertEqual(int(sequences[1].sum()), int(labels["train"].sum()))
                self.assertTrue(sequences[2][sequences[1] == 1].all())
                metadata["train"][0]["train_mask"] = "1"
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    gru.load_supervision(data, labels, metadata)
            saved = json.loads(Path(str(stem) + "_audit.json").read_text())
            self.assertEqual(saved["cross_split_group_overlap"], 0)
            self.assertEqual(saved["cross_split_file_hash_overlap"], 0)
            self.assertEqual(saved["splits"]["val"]["reviewed_positive_frames"], 0)
            with Path(str(stem) + "_events.csv").open(newline="") as f:
                events = list(csv.DictReader(f))
            self.assertEqual(len(events), 5)
            self.assertTrue(all(r["eligible_for_evaluation"] == "0" for r in events))
            Path(str(stem) + "_audit.json").write_text("stale audit")
            builder.export_dataset(stem, checked, streams, report)
            self.assertEqual(
                json.loads(Path(str(stem) + "_audit.json").read_text())["schema_version"], 5,
            )
            with np.load(str(stem) + ".npz") as replaced:
                self.assertEqual(replaced["X_train"].shape[1], 160)
            self.assertFalse(list(root.glob(".dataset-update-*")))
            model_dir = root / "model"
            with patch("sys.argv", [
                "train_model_gru.py", "--data", str(stem) + ".npz",
                "--out_dir", str(model_dir),
            ]), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "val needs supervised"):
                    gru.main()
            self.assertFalse(model_dir.exists())

    def test_identical_audio_in_different_groups_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sf.write(root / "a.wav", np.ones(1000), builder.SR)
            (root / "b.wav").write_bytes((root / "a.wav").read_bytes())
            rows = [source(name, "public_noise", name, labels="") for name in ("a.wav", "b.wav")]
            manifest = root / "sources.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=builder.MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerows({k: r[k] for k in builder.MANIFEST_FIELDS} for r in rows)
            with self.assertRaisesRegex(ValueError, "Identical audio"):
                builder.read_manifest(root, manifest)

    def test_review_mask_controls_threshold_false_alarms_and_time(self):
        meta = [dict(source_file="a.wav", start_s=str(i * .005),
                     eval_mask="1" if i < 10 else "0") for i in range(20)]
        y = np.zeros(20, dtype=np.int8)
        y[[5, 15]] = 1
        scores = np.zeros(20)
        scores[5] = .8
        scores[10:] = 1.0
        scores[15] = .1
        self.assertAlmostEqual(gru.pick_threshold_events(y, scores, meta, .95), .8)
        metrics = gru.evaluate(y, scores, .5, meta)
        self.assertEqual(metrics["event"]["events"], 1)
        self.assertEqual(metrics["event"]["false_alarms"], 0)
        self.assertEqual(metrics["event"]["evaluated_seconds"], .05)
        self.assertEqual(metrics["frame"]["fp"], 0)
        with self.assertRaisesRegex(ValueError, "reviewed validation events"):
            gru.pick_threshold_events(np.zeros(20), scores, meta, .95)

    def test_tolerance_does_not_cross_recording_or_time_gap(self):
        for same_source in (False, True):
            meta = [dict(source_file="a.wav", start_s="0.0"),
                    dict(source_file="a.wav" if same_source else "b.wav", start_s="1.0")]
            metrics = gru.event_metrics(np.array([1, 0]), np.array([1, 1]), meta)
            self.assertEqual(metrics["false_alarms"], 1)

    def test_legacy_arrays_still_have_full_supervision(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "v4.npz"
            labels = {s: np.array([0, 1], dtype=np.int8) for s in builder.SPLITS}
            np.savez(path, **{"y_" + s: y for s, y in labels.items()})
            with np.load(path) as data:
                version, masks = gru.load_supervision(data, labels, {s: [] for s in labels})
            self.assertEqual(version, 4)
            self.assertTrue(all(masks[s]["eval_mask"].all() for s in labels))


if __name__ == "__main__":
    unittest.main()
