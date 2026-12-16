"""
auto_label.py
=============
Proposes transient-event labels automatically so you only have to REVIEW
them in Audacity instead of drawing every region by hand.

How it works
------------
1. Band-pass the audio (100 Hz to 3.4 kHz) to match the hardware front-end,
   so rumble and hiss do not trigger the detector.
2. Compute a short-time RMS envelope in dB (10 ms window, 5 ms hop).
3. Estimate the background level as the median of the envelope.
4. Mark everything more than --threshold_db above that background.
5. Merge regions closer than --merge_gap, pad each region, and drop regions
   shorter than --min_dur.
6. Regions longer than --max_dur are NOT written to the label file. They are
   usually loud speech or sustained noise, not a transient. They are listed
   in the console and drawn in orange on the preview image so you can decide.

Outputs (next to each WAV unless --out_dir is given)
-----------------------------------------------------
    <name>_labels.txt   Audacity label file: start<TAB>end<TAB>1
    <name>_labels.png   waveform + envelope with the proposed regions

Review in Audacity
------------------
    File > Import > Labels... > pick <name>_labels.txt
    Fix any wrong region (drag its edges, or delete it), then
    File > Export > Export Labels to save the corrected file.

Usage
-----
    python -m scripts.auto_label --input raw_audio\\own_transients
    python -m scripts.auto_label --input one_file.wav --threshold_db 12
    python -m scripts.auto_label --input raw_audio\\own_transients --out_dir proposed

Requirements
------------
    pip install numpy scipy soundfile matplotlib --break-system-packages
"""

import argparse
import glob
import os

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

BP_LOW_HZ = 100
BP_HIGH_HZ = 3400
WIN_S = 0.010   # envelope window
HOP_S = 0.005   # envelope hop


def load_mono(path):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr


def bandpass_for_detection(audio, sr):
    """Same band as the hardware filter. Skipped if the file's rate is too low."""
    if sr / 2 <= BP_HIGH_HZ * 1.05:
        return audio
    sos = butter(4, [BP_LOW_HZ / (sr / 2), BP_HIGH_HZ / (sr / 2)],
                 btype="band", output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def envelope_db(audio, sr):
    win = max(1, int(WIN_S * sr))
    hop = max(1, int(HOP_S * sr))
    n = (len(audio) - win) // hop + 1
    env = np.empty(max(n, 0), dtype=np.float32)
    for i in range(len(env)):
        seg = audio[i * hop: i * hop + win]
        env[i] = np.sqrt(np.mean(seg ** 2) + 1e-12)
    return 20 * np.log10(env + 1e-9), hop / sr


def find_regions(env_db, hop_s, threshold_db, merge_gap, pad_before, pad_after,
                 min_dur, total_dur):
    """Return a list of (start_s, end_s) regions above background + threshold."""
    background = float(np.median(env_db))
    active = env_db > (background + threshold_db)

    raw = []
    start = None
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
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    padded = []
    for s, e in merged:
        if (e - s) < min_dur:
            continue
        padded.append((max(0.0, s - pad_before), min(total_dur, e + pad_after)))
    return padded, background


def write_labels(path, regions):
    with open(path, "w") as f:
        for s, e in regions:
            f.write(f"{s:.6f}\t{e:.6f}\t1\n")


def save_preview(path, audio, sr, env_db, hop_s, background, threshold_db,
                 kept, skipped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_audio = np.arange(len(audio)) / sr
    t_env = np.arange(len(env_db)) * hop_s
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(t_audio, audio, lw=0.4, color="#333333")
    ax[0].set_ylabel("amplitude")
    ax[1].plot(t_env, env_db, lw=0.8, color="#1f4e79")
    ax[1].axhline(background + threshold_db, color="red", ls="--", lw=0.8,
                  label=f"threshold ({threshold_db:g} dB above median)")
    ax[1].set_ylabel("envelope (dB)")
    ax[1].set_xlabel("time (s)")
    for s, e in kept:
        for a in ax:
            a.axvspan(s, e, color="#2ca02c", alpha=0.3)
    for s, e in skipped:
        for a in ax:
            a.axvspan(s, e, color="#ff7f0e", alpha=0.3)
    ax[1].legend(loc="upper right", fontsize=8)
    ax[0].set_title("green = written to label file, orange = too long, skipped")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def process_file(path, args):
    audio, sr = load_mono(path)
    total_dur = len(audio) / sr
    det = bandpass_for_detection(audio, sr)
    env_db, hop_s = envelope_db(det, sr)

    regions, background = find_regions(
        env_db, hop_s, args.threshold_db, args.merge_gap,
        args.pad_before, args.pad_after, args.min_dur, total_dur)

    kept = [(s, e) for s, e in regions if (e - s) <= args.max_dur]
    skipped = [(s, e) for s, e in regions if (e - s) > args.max_dur]

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    label_path = os.path.join(out_dir, stem + "_labels.txt")
    write_labels(label_path, kept)

    if not args.no_plot:
        save_preview(os.path.join(out_dir, stem + "_labels.png"), audio, sr,
                     env_db, hop_s, background, args.threshold_db, kept, skipped)

    print(f"{os.path.basename(path)}: {total_dur:.1f}s, background "
          f"{background:.1f} dB, {len(kept)} regions written")
    for s, e in skipped:
        print(f"    skipped (longer than {args.max_dur:g}s, review by hand): "
              f"{s:.2f}s to {e:.2f}s")
    if not kept:
        print("    WARNING: no regions found. Try a lower --threshold_db.")
    return len(kept), len(skipped)


def main():
    p = argparse.ArgumentParser(description="Propose Audacity transient labels automatically.")
    p.add_argument("--input", required=True, help="WAV file or folder of WAV files")
    p.add_argument("--out_dir", default=None, help="Where to write labels (default: next to each WAV)")
    p.add_argument("--threshold_db", type=float, default=20.0,
                   help="dB above the median background to count as an event (default 15)")
    p.add_argument("--merge_gap", type=float, default=0.10, help="merge regions closer than this, seconds")
    p.add_argument("--pad_before", type=float, default=0.02, help="seconds added before each region")
    p.add_argument("--pad_after", type=float, default=0.05, help="seconds added after each region")
    p.add_argument("--min_dur", type=float, default=0.01, help="drop regions shorter than this, seconds")
    p.add_argument("--max_dur", type=float, default=0.5,
                   help="regions longer than this are not labeled, seconds (default 0.5)")
    p.add_argument("--no_plot", action="store_true", help="skip the preview PNG")
    args = p.parse_args()

    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, "*.wav")))
    else:
        files = [args.input]
    if not files:
        print("No WAV files found.")
        return

    total_k = total_s = 0
    for f in files:
        k, s = process_file(f, args)
        total_k += k
        total_s += s
    print(f"\nDone: {total_k} regions written, {total_s} skipped as too long, "
          f"across {len(files)} file(s).")
    print("Next: import each _labels.txt into Audacity (File > Import > Labels) and review.")


if __name__ == "__main__":
    main()