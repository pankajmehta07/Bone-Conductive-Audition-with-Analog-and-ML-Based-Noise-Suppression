"""
prepare_dataset_v4.py
=====================
Same folders and rules as prepare_dataset_v3.py, with three changes that give the
model the one thing a single 10 ms frame cannot: what the last 200 ms sounded like.

1. CONTEXT FEATURES. Every frame gets 9 numbers saved next to the raw samples
   (arrays F_train, F_val, F_test):
       5 about the frame itself : log10 RMS, peak, crest factor,
                                  high-frequency ratio, zero-crossing rate
       4 about its recent past  : rise_vs_median  loudness minus the median of frames 4..40 back
                                  rise_vs_min     loudness minus the quietest of the last 40 frames
                                  rise_1          loudness minus the previous frame
                                  rise_3          loudness minus 3 frames back
   Everything is causal (past frames only), so the firmware can compute the same
   numbers with a 40-value history buffer. The first 200 ms of every recording has
   no history and is dropped.

2. PUBLIC IMPACT CLIPS BECOME SCENES. In v3 only the event frames of an ESC-50 or
   Freesound clip were kept, so there was no lead-in to measure a rise against.
   Now each clip is mixed into a real background (random speech or noise from your
   other folders, with 0.5 s of background-only lead-in) at a random level between
   --scene_snr_min and --scene_snr_max dB below the event peak. Frames of the event
   are class 1, the rest of the scene is class 0. Weaker hits in the same clip
   that the detector did not label are dropped, not labeled 0.

3. NOTHING ELSE CHANGES: same 16 kHz, band-pass, random peak level, group-based
   split, noise-mixed speech copies, test_own held out.

Output
------
    <output>.npz       X_*, F_*, y_* for train / val / test, plus feature_names
    <output>_meta.csv  one row per frame

Usage
-----
    python -m scripts.prepare_dataset_v4 --input_dir raw_audio --output datasets\\dataset
    python -m scripts.prepare_dataset_v4 --input_dir raw_audio --scenes_per_clip 3

Requirements
------------
    pip install numpy scipy soundfile
"""

import argparse
import csv
import math
import os
import re

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfilt_zi, resample_poly

# ----------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------
SR = 16_000
FRAME = 160            # 10 ms
HOP = 80               # 50% overlap
BP_LOW, BP_HIGH, BP_ORDER = 100, 3400, 4
SILENCE_RMS = 1e-5     # frames quieter than this are digital silence
AUDIO_EXT = (".wav", ".flac")
PEAK_RANGE = (0.3, 0.95)
SNR_RANGE_DB = (0.0, 20.0)

# event detection inside public transient clips
EV_THRESH_DB = 12.0    # above the background level
EV_REL_DB = 25.0       # or within this many dB of the clip's loudest point
EV_MERGE_GAP = 0.10
EV_PAD_BEFORE = 0.02
EV_PAD_AFTER = 0.05
EV_MIN_DUR = 0.01
EV_MAX_DUR = 1.0       # longer "events" are not treated as transients

CONTEXT = 40           # frames of history (200 ms)
GAP = 3                # newest frames left out of the median background
LEAD_S = 0.5           # background-only lead-in added before each public clip
SCENE_SNR = (6.0, 40.0)
FEATURE_NAMES = ["log10_rms", "peak", "crest", "hf_ratio", "zcr",
                 "rise_vs_median", "rise_vs_min", "rise_1", "rise_3"]

SOS = butter(BP_ORDER, [BP_LOW / (SR / 2), BP_HIGH / (SR / 2)],
             btype="band", output="sos")


# ----------------------------------------------------------------------------
# audio helpers
# ----------------------------------------------------------------------------
def list_audio(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(AUDIO_EXT))


def load_processed(path):
    """Mono, 16 kHz, band-passed. Level is NOT changed here."""
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, sr)
        data = resample_poly(data, SR // g, sr // g).astype(np.float32)
    if len(data) == 0:
        return data
    zi = sosfilt_zi(SOS) * data[0]
    return sosfilt(SOS, data, zi=zi)[0].astype(np.float32)


def random_peak_scale(audio, rng):
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak < 1e-9:
        return None
    return (audio / peak * rng.uniform(*PEAK_RANGE)).astype(np.float32)


def make_frames(audio):
    if len(audio) < FRAME:
        return np.empty((0, FRAME), np.float32), np.empty(0, np.int64)
    win = np.lib.stride_tricks.sliding_window_view(audio, FRAME)[::HOP]
    starts = np.arange(0, len(audio) - FRAME + 1, HOP)
    return np.ascontiguousarray(win), starts


def frame_rms(frames):
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))


def label_from_regions(starts, regions):
    lab = np.zeros(len(starts), np.int8)
    for s, e in regions:
        rs, re_ = int(s * SR), int(e * SR)
        lab[(starts < re_) & (starts + FRAME > rs)] = 1
    return lab


# ----------------------------------------------------------------------------
# label files and event detection
# ----------------------------------------------------------------------------
def parse_audacity_labels(path):
    regions = []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                s, e = float(parts[0]), float(parts[1])
            except ValueError:
                continue                       # Audacity spectral-selection lines
            if parts[2].strip() == "1" and e > s:
                regions.append((s, e))
    return regions


def detect_events(audio):
    """Energy-based event finder for public clips. Returns (kept, skipped_long)."""
    frames, _ = make_frames(audio)
    if len(frames) == 0:
        return [], []
    env = 20 * np.log10(frame_rms(frames) + 1e-9)
    hop_s = HOP / SR
    peak_db = float(env.max())
    background = max(float(np.median(env)), peak_db - 60.0)
    thr = max(background + EV_THRESH_DB, peak_db - EV_REL_DB)
    active = env > thr

    raw, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            raw.append((start * hop_s, i * hop_s))
            start = None
    if start is not None:
        raw.append((start * hop_s, len(active) * hop_s))

    merged = []
    for s, e in raw:
        if merged and s - merged[-1][1] <= EV_MERGE_GAP:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    total = len(audio) / SR
    kept, skipped = [], []
    for s, e in merged:
        if e - s < EV_MIN_DUR:
            continue
        reg = (max(0.0, s - EV_PAD_BEFORE), min(total, e + EV_PAD_AFTER))
        (kept if (e - s) <= EV_MAX_DUR else skipped).append(reg)
    return kept, skipped


# ----------------------------------------------------------------------------
# grouping (so related clips stay together when splitting)
# ----------------------------------------------------------------------------
LIBRI_RE = re.compile(r"^(\d+)-\d+-\d+")
ESC_RE = re.compile(r"^(?:esc50_)?\d+-(\d+)-[A-Za-z]+-\d+")


def group_for(kind, filename):
    name = os.path.basename(filename)
    if kind == "public_speech":
        m = LIBRI_RE.match(name)
        return "spk" + m.group(1) if m else name
    if kind in ("public_noise", "public_transients"):
        m = ESC_RE.match(name)
        return "src" + m.group(1) if m else name
    return name


# ----------------------------------------------------------------------------
# turning a processed signal into a "unit" (one file's worth of frames)
# ----------------------------------------------------------------------------
def compute_features(frames):
    """Returns (F, valid). F has 9 columns; valid is False for the first CONTEXT frames."""
    X = frames.astype(np.float64)
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    env = np.maximum(20 * np.log10(rms + 1e-9), -100.0)
    n = len(env)
    r6 = rms + 1e-6
    peak = np.max(np.abs(X), axis=1)
    F = np.zeros((n, 9), dtype=np.float32)
    F[:, 0] = np.log10(r6)
    F[:, 1] = peak
    F[:, 2] = peak / r6
    F[:, 3] = np.mean(np.abs(np.diff(X, axis=1)), axis=1) / r6
    F[:, 4] = np.mean(np.abs(np.diff(np.sign(X), axis=1)) > 0, axis=1)
    valid = np.zeros(n, dtype=bool)
    if n > CONTEXT:
        w = CONTEXT - GAP
        med = np.median(np.lib.stride_tricks.sliding_window_view(env, w)[:n - CONTEXT], axis=1)
        mn = np.min(np.lib.stride_tricks.sliding_window_view(env, CONTEXT)[:n - CONTEXT], axis=1)
        F[CONTEXT:, 5] = env[CONTEXT:] - med
        F[CONTEXT:, 6] = env[CONTEXT:] - mn
        F[1:, 7] = env[1:] - env[:-1]
        F[3:, 8] = env[3:] - env[:-3]
        valid[CONTEXT:] = True
    return F, valid


def make_unit(kind, group, source, audio, rng, regions=None, extra_drop=None):
    """One recording's worth of frames. extra_drop marks frames to discard when they
    would otherwise be labeled 0 (unlabeled but probably real events)."""
    scaled = random_peak_scale(audio, rng)
    if scaled is None:
        return None
    frames, starts = make_frames(scaled)
    if len(frames) <= CONTEXT:
        return None
    labels = (label_from_regions(starts, regions) if regions is not None
              else np.zeros(len(starts), np.int8))
    F, valid = compute_features(frames)
    keep = valid & (frame_rms(frames) >= SILENCE_RMS)
    if extra_drop is not None:
        d = np.zeros(len(frames), dtype=bool)
        m = min(len(d), len(extra_drop))
        d[:m] = extra_drop[:m]
        keep &= ~(d & (labels == 0))
    if not keep.any():
        return None
    return dict(kind=kind, group=group, source=source, split=None,
                X=frames[keep], F=F[keep], y=labels[keep], start_s=starts[keep] / SR)


def mix_with_noise(speech, noise_pool, rng):
    noise = noise_pool[rng.integers(len(noise_pool))]
    if len(noise) < 2:
        return None
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    off = rng.integers(0, len(noise) - len(speech) + 1)
    seg = noise[off:off + len(speech)]
    s_rms = np.sqrt(np.mean(speech ** 2))
    n_rms = np.sqrt(np.mean(seg ** 2))
    if s_rms < 1e-9 or n_rms < 1e-9:
        return None
    snr = rng.uniform(*SNR_RANGE_DB)
    gain = s_rms / (n_rms * 10 ** (snr / 20))
    return (speech + gain * seg).astype(np.float32)


# ----------------------------------------------------------------------------
# folder collectors
# ----------------------------------------------------------------------------
def collect_speechlike(folder, kind, rng, split=None, noise_pool=None, mix_copies=0):
    units = []
    files = list_audio(folder)
    if not files:
        print(f"  [{kind}] no files found in {folder}")
        return units
    for p in files:
        name = os.path.basename(p)
        try:
            audio = load_processed(p)
        except Exception as e:                  # unreadable file
            print(f"  [{kind}] SKIPPED {name}: {e}")
            continue
        g = group_for(kind, name)
        u = make_unit(kind, g, name, audio, rng)
        if u is None:
            print(f"  [{kind}] SKIPPED {name}: no usable frames")
            continue
        u["split"] = split
        units.append(u)
        n_extra = 0
        if noise_pool and mix_copies > 0 and kind in ("own_speech", "public_speech"):
            for k in range(mix_copies):
                mixed = mix_with_noise(audio, noise_pool, rng)
                mu = (make_unit(kind, g, f"{name}__mix{k + 1}", mixed, rng)
                      if mixed is not None else None)
                if mu is not None:
                    mu["split"] = split
                    units.append(mu)
                    n_extra += 1
        extra = f" (+{n_extra} noisy copies)" if n_extra else ""
        print(f"  [{kind}] {name}: {len(u['y'])} frames{extra}")
    return units


def collect_own_transients(folder, kind, rng, split=None):
    units = []
    files = list_audio(folder)
    if not files:
        print(f"  [{kind}] no files found in {folder}")
        return units
    for p in files:
        name = os.path.basename(p)
        label_path = os.path.splitext(p)[0] + "_labels.txt"
        if not os.path.exists(label_path):
            print(f"  [{kind}] SKIPPED {name}: no matching _labels.txt")
            continue
        regions = parse_audacity_labels(label_path)
        if not regions:
            print(f"  [{kind}] SKIPPED {name}: label file has no valid label-1 regions")
            continue
        try:
            audio = load_processed(p)
        except Exception as e:
            print(f"  [{kind}] SKIPPED {name}: {e}")
            continue
        u = make_unit(kind, group_for(kind, name), name, audio, rng, regions=regions)
        if u is None:
            print(f"  [{kind}] SKIPPED {name}: no usable frames")
            continue
        u["split"] = split
        units.append(u)
        print(f"  [{kind}] {name}: {len(regions)} regions, {len(u['y'])} frames "
              f"({int(u['y'].sum())} class 1)")
    return units


def background_segment(pool, length, rng):
    if pool:
        bg = pool[rng.integers(len(pool))]
        if len(bg) < length:
            bg = np.tile(bg, int(np.ceil(length / max(len(bg), 1))))
        off = rng.integers(0, len(bg) - length + 1)
        return bg[off:off + length].astype(np.float32)
    noise = (rng.standard_normal(length) * 0.01).astype(np.float32)
    return sosfilt(SOS, noise).astype(np.float32)


def collect_public_scenes(folder, kind, rng, bg_pool, scenes, snr_lo, snr_hi):
    units = []
    files = list_audio(folder)
    if not files:
        print(f"  [{kind}] no files found in {folder}")
        return units
    lead = int(LEAD_S * SR)
    lead_frames = lead // HOP
    for p in files:
        name = os.path.basename(p)
        try:
            audio = load_processed(p)
        except Exception as e:
            print(f"  [{kind}] SKIPPED {name}: {e}")
            continue
        regions, long_ones = detect_events(audio)
        if not regions:
            why = ("only a long event" if long_ones
                   else "no short event found (silent or sustained sound)")
            print(f"  [{kind}] SKIPPED {name}: {why}")
            continue

        # frames of the clip that look like events but were not labeled: drop them
        fr, _ = make_frames(audio)
        env_c = 20 * np.log10(np.maximum(frame_rms(fr), 1e-9))
        peak_db = float(env_c.max())
        background = max(float(np.median(env_c)), peak_db - 60.0)
        loose = (env_c > background + EV_THRESH_DB).astype(int)
        loose = np.convolve(loose, np.ones(21, dtype=int), mode="same") > 0
        uncertain = np.concatenate([np.zeros(lead_frames, dtype=bool), loose])
        peak_rms = 10 ** (peak_db / 20.0)
        shifted = [(s0 + LEAD_S, e0 + LEAD_S) for s0, e0 in regions]
        group = group_for(kind, name)

        made, n1 = 0, 0
        for k in range(scenes):
            bg = background_segment(bg_pool, lead + len(audio), rng)
            bg_rms = float(np.sqrt(np.mean(bg ** 2)))
            if bg_rms < 1e-9:
                continue
            snr = rng.uniform(snr_lo, snr_hi)
            mixed = bg * (peak_rms / (bg_rms * 10 ** (snr / 20.0)))
            mixed[lead:] += audio
            u = make_unit(kind, group, f"{name}__scene{k + 1}", mixed.astype(np.float32),
                          rng, regions=shifted, extra_drop=uncertain)
            if u is not None:
                units.append(u)
                made += 1
                n1 += int(u["y"].sum())
        if made:
            print(f"  [{kind}] {name}: {len(regions)} events, {made} scenes, {n1} class 1 frames")
        else:
            print(f"  [{kind}] SKIPPED {name}: no usable scene")
    return units


# ----------------------------------------------------------------------------
# splitting, summary, export
# ----------------------------------------------------------------------------
def assign_splits(units, val_frac, rng):
    by_kind = {}
    for u in units:
        if u["split"] is None:
            by_kind.setdefault(u["kind"], {}).setdefault(u["group"], []).append(u)
    for kind, groups in by_kind.items():
        keys = sorted(groups)
        keys = [keys[i] for i in rng.permutation(len(keys))]
        n_val = 0 if len(keys) < 2 else max(1, round(val_frac * len(keys)))
        if n_val == 0:
            print(f"  NOTE: {kind} has only {len(keys)} group, so it goes entirely to train.")
        for i, k in enumerate(keys):
            for u in groups[k]:
                u["split"] = "val" if i < n_val else "train"


def stack(units, split):
    sel = [u for u in units if u["split"] == split]
    if not sel:
        return (np.empty((0, FRAME), np.float32), np.empty(0, np.int8), sel,
                np.empty((0, len(FEATURE_NAMES)), np.float32))
    return (np.concatenate([u["X"] for u in sel]).astype(np.float32),
            np.concatenate([u["y"] for u in sel]).astype(np.int8), sel,
            np.concatenate([u["F"] for u in sel]).astype(np.float32))


def summarise(units, data):
    print("\n" + "=" * 62)
    print("DATASET SUMMARY")
    print("=" * 62)
    for split in ("train", "val", "test"):
        y = data[split][1]
        n1 = int(y.sum())
        n0 = len(y) - n1
        print(f"  {split:5s}: {len(y):8,d} frames   class 0: {n0:8,d}   class 1: {n1:7,d}")
    print("\n  Frames by folder and class (train + val + test):")
    kinds = sorted({u["kind"] for u in units})
    for k in kinds:
        ys = np.concatenate([u["y"] for u in units if u["kind"] == k])
        print(f"    {k:18s} class 0: {int((ys == 0).sum()):8,d}   class 1: {int(ys.sum()):7,d}")

    ytr = data["train"][1]
    n1, n0 = int(ytr.sum()), int((ytr == 0).sum())
    if n1 and n0:
        n = n0 + n1
        print(f"\n  Train imbalance {n0 / n1:.1f} : 1")
        print(f"  class_weight = {{0: {n / (2 * n0):.4f}, 1: {n / (2 * n1):.4f}}}")

    own1 = sum(int(u["y"].sum()) for u in units
               if u["kind"] == "own_transients" and u["split"] != "test")
    all1 = sum(int(u["y"].sum()) for u in units if u["split"] != "test")
    if all1:
        print(f"\n  Class 1 from your own recordings (train+val): {100 * own1 / all1:.0f}%")

    print("\n  Warnings:")
    warned = False
    for split in ("train", "val", "test"):
        y = data[split][1]
        if len(y) == 0:
            print(f"    - {split} set is empty")
            warned = True
        elif int(y.sum()) == 0 or int((y == 0).sum()) == 0:
            print(f"    - {split} set contains only one class")
            warned = True
    if all1 and own1 / all1 < 0.2:
        print("    - Under 20% of class 1 comes from your own recordings. The model may "
              "mostly learn the public clips, so check results on the test set closely.")
        warned = True
    if not warned:
        print("    none")
    print("=" * 62)


def export(units, data, out_stem):
    np.savez_compressed(out_stem + ".npz",
                        X_train=data["train"][0], y_train=data["train"][1], F_train=data["train"][3],
                        X_val=data["val"][0], y_val=data["val"][1], F_val=data["val"][3],
                        X_test=data["test"][0], y_test=data["test"][1], F_test=data["test"][3],
                        feature_names=np.array(FEATURE_NAMES))
    with open(out_stem + "_meta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split_index", "split", "folder", "group", "source_file",
                    "start_s", "end_s", "label"])
        for split in ("train", "val", "test"):
            idx = 0
            for u in data[split][2]:
                for t, lb in zip(u["start_s"], u["y"]):
                    w.writerow([idx, split, u["kind"], u["group"], u["source"],
                                f"{t:.4f}", f"{t + FRAME / SR:.4f}", int(lb)])
                    idx += 1
    print(f"\nSaved {out_stem}.npz and {out_stem}_meta.csv")
    print("Load with:")
    print(f"    d = np.load('{out_stem}.npz')")
    print("    X_train, y_train = d['X_train'], d['y_train']")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Build the transient-detector dataset.")
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output", default="dataset")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--mix_copies", type=int, default=1,
                    help="noisy copies per speech file (0 to turn off)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scenes_per_clip", type=int, default=2,
                    help="backgrounds each public impact clip is mixed into (default 2)")
    ap.add_argument("--scene_snr_min", type=float, default=SCENE_SNR[0])
    ap.add_argument("--scene_snr_max", type=float, default=SCENE_SNR[1])
    a = ap.parse_args()

    if not os.path.isdir(a.input_dir):
        print(f"ERROR: '{a.input_dir}' is not a folder. Current directory: {os.getcwd()}")
        return
    rng = np.random.default_rng(a.seed)
    d = a.input_dir

    print("\nLoading noise pool for mixing:")
    noise_pool = []
    for p in list_audio(os.path.join(d, "public_noise")):
        try:
            noise_pool.append(load_processed(p))
        except Exception as e:
            print(f"  skipped {os.path.basename(p)}: {e}")
    print(f"  {len(noise_pool)} noise clips")
    if a.mix_copies > 0 and not noise_pool:
        print("  No noise clips, so no noisy speech copies will be made.")

    units = []
    print("\nOwn speech:")
    units += collect_speechlike(os.path.join(d, "own_speech"), "own_speech", rng,
                                noise_pool=noise_pool, mix_copies=a.mix_copies)
    print("\nOwn transients (your labels):")
    units += collect_own_transients(os.path.join(d, "own_transients"), "own_transients", rng)
    print("\nPublic speech:")
    units += collect_speechlike(os.path.join(d, "public_speech"), "public_speech", rng,
                                noise_pool=noise_pool, mix_copies=a.mix_copies)
    print("\nPublic noise:")
    units += collect_speechlike(os.path.join(d, "public_noise"), "public_noise", rng)
    print("\nPublic transients (events auto-detected, mixed into real backgrounds):")
    bg_pool = list(noise_pool)
    for sub in ("own_speech", "public_speech"):
        for pth in list_audio(os.path.join(d, sub)):
            try:
                bg_pool.append(load_processed(pth))
            except Exception:
                pass
    print(f"  background pool: {len(bg_pool)} recordings")
    units += collect_public_scenes(os.path.join(d, "public_transients"), "public_transients",
                                   rng, bg_pool, a.scenes_per_clip,
                                   a.scene_snr_min, a.scene_snr_max)
    print("\nTest set (held out):")
    units += collect_speechlike(os.path.join(d, "test", "speech"), "test_speech",
                                rng, split="test")
    units += collect_own_transients(os.path.join(d, "test", "transients"),
                                    "test_transients", rng, split="test")

    if not units:
        print("\nERROR: no usable audio found. Check the folder names and file types.")
        return

    print("\nSplitting train / val by file group:")
    assign_splits(units, a.val_frac, rng)
    data = {s: stack(units, s) for s in ("train", "val", "test")}
    summarise(units, data)
    export(units, data, a.output)


if __name__ == "__main__":
    main()
