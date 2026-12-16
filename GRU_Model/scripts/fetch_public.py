"""
fetch_public.py
===============
Copies a balanced selection of public audio into the folders that
prepare_dataset_v3.py expects, and writes a sources log for your report.

You download and extract the datasets yourself (see the steps in the chat),
then point this script at the extracted folders.

What it does
------------
ESC-50  (folder that contains audio/ and meta/esc50.csv)
    impact categories   -> raw_audio/public_transients/   (class 1)
    steady categories   -> raw_audio/public_noise/        (class 0)
    Files are renamed  esc50_<original name>.wav
    The category comes from the 'category' column of meta/esc50.csv.

LibriSpeech  (any folder containing the extracted .flac files, e.g. dev-clean)
    -> raw_audio/public_speech/   (class 0)
    Takes a few utterances per speaker until the target number of minutes is
    reached. Original filenames are kept, because the script reads the
    speaker ID from them.

Every copied file is appended to raw_audio/sources_log.csv.

Usage
-----
    python -m scripts.fetch_public --esc50 D:\\datasets\\ESC-50-master ^
                           --librispeech D:\\datasets\\LibriSpeech\\dev-clean ^
                           --out raw_audio

    python -m scripts.fetch_public --esc50 ESC-50-master --out raw_audio    (ESC-50 only)

Requirements
------------
    pip install soundfile
"""

import argparse
import csv
import os
import random
import shutil

import soundfile as sf

# Default category choices. If one of these is not in your CSV, the script
# prints every available category so you can pick replacements.
TRANSIENT_CATS = ["door_wood_knock", "footsteps", "clapping",
                  "glass_breaking", "can_opening"]
NOISE_CATS = ["vacuum_cleaner", "washing_machine", "engine",
              "train", "helicopter"]


def find_esc50_root(path):
    """Accept the repo folder or its parent."""
    for cand in (path, os.path.join(path, "ESC-50-master"), os.path.join(path, "ESC-50")):
        if os.path.isfile(os.path.join(cand, "meta", "esc50.csv")):
            return cand
    return None


def append_log(log_path, rows):
    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["filename", "source", "detail", "license_note"])
        w.writerows(rows)


def copy_esc50(esc_root, out_dir, cats, sub, per_class, rng, log_rows, label):
    with open(os.path.join(esc_root, "meta", "esc50.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    available = sorted({r["category"] for r in rows})
    dest = os.path.join(out_dir, sub)
    os.makedirs(dest, exist_ok=True)
    total = 0
    for cat in cats:
        pool = [r for r in rows if r["category"] == cat]
        if not pool:
            print(f"  [{label}] category '{cat}' not found in the CSV.")
            print("     Available categories: " + ", ".join(available))
            continue
        pool.sort(key=lambda r: r["filename"])
        rng.shuffle(pool)
        picked = pool[:per_class]
        n = 0
        for r in picked:
            src = os.path.join(esc_root, "audio", r["filename"])
            if not os.path.isfile(src):
                continue
            name = "esc50_" + r["filename"]
            dst = os.path.join(dest, name)
            if os.path.exists(dst):
                continue
            shutil.copy2(src, dst)
            log_rows.append([name, "ESC-50", f"category={cat}; src_file={r.get('src_file', '')}",
                             "CC BY-NC; per-clip attribution in the ESC-50 LICENSE file"])
            n += 1
        total += n
        print(f"  [{label}] {cat}: copied {n} of {len(pool)} clips")
    return total


def copy_librispeech(libri_root, out_dir, minutes, per_speaker, rng, log_rows):
    by_spk = {}
    for dp, _, fns in os.walk(libri_root):
        for fn in fns:
            if fn.lower().endswith(".flac"):
                spk = fn.split("-")[0]
                by_spk.setdefault(spk, []).append(os.path.join(dp, fn))
    if not by_spk:
        print(f"  [speech] no .flac files found under {libri_root}")
        return 0
    dest = os.path.join(out_dir, "public_speech")
    os.makedirs(dest, exist_ok=True)

    speakers = sorted(by_spk)
    rng.shuffle(speakers)
    target_s = minutes * 60.0
    got_s, n = 0.0, 0
    # round-robin over speakers so many voices are included
    for round_i in range(per_speaker):
        for spk in speakers:
            if got_s >= target_s:
                break
            files = sorted(by_spk[spk])
            rng.shuffle(files)
            if round_i >= len(files):
                continue
            p = files[round_i]
            try:
                dur = sf.info(p).duration
            except Exception:
                continue
            if not (2.0 <= dur <= 15.0):
                continue
            dst = os.path.join(dest, os.path.basename(p))
            if os.path.exists(dst):
                continue
            shutil.copy2(p, dst)
            log_rows.append([os.path.basename(p), "LibriSpeech", f"speaker={spk}", "CC BY 4.0"])
            got_s += dur
            n += 1
    print(f"  [speech] copied {n} utterances from {len({os.path.basename(p).split('-')[0] for p in os.listdir(dest)})}"
          f" speakers, about {got_s / 60:.1f} minutes")
    return n


def main():
    ap = argparse.ArgumentParser(description="Select public audio into the dataset folders.")
    ap.add_argument("--esc50", help="extracted ESC-50 folder (has audio/ and meta/)")
    ap.add_argument("--librispeech", help="folder with extracted LibriSpeech .flac files")
    ap.add_argument("--out", default="raw_audio")
    ap.add_argument("--per_class_trans", type=int, default=20,
                    help="ESC-50 clips per impact category (default 20)")
    ap.add_argument("--per_class_noise", type=int, default=20,
                    help="ESC-50 clips per noise category (default 20)")
    ap.add_argument("--libri_minutes", type=float, default=15.0)
    ap.add_argument("--libri_per_speaker", type=int, default=5)
    ap.add_argument("--trans_cats", nargs="*", default=TRANSIENT_CATS)
    ap.add_argument("--noise_cats", nargs="*", default=NOISE_CATS)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not a.esc50 and not a.librispeech:
        print("Nothing to do. Give --esc50 and/or --librispeech.")
        return
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log_rows = []

    if a.esc50:
        root = find_esc50_root(a.esc50)
        if root is None:
            print(f"ERROR: no meta/esc50.csv found in '{a.esc50}' (or ESC-50-master inside it).")
        else:
            print("\nESC-50 impacts (class 1):")
            copy_esc50(root, a.out, a.trans_cats, "public_transients",
                       a.per_class_trans, rng, log_rows, "impact")
            print("\nESC-50 steady noise (class 0):")
            copy_esc50(root, a.out, a.noise_cats, "public_noise",
                       a.per_class_noise, rng, log_rows, "noise")

    if a.librispeech:
        if not os.path.isdir(a.librispeech):
            print(f"ERROR: '{a.librispeech}' is not a folder.")
        else:
            print("\nLibriSpeech (class 0):")
            copy_librispeech(a.librispeech, a.out, a.libri_minutes,
                             a.libri_per_speaker, rng, log_rows)

    if log_rows:
        append_log(os.path.join(a.out, "sources_log.csv"), log_rows)
        print(f"\nLogged {len(log_rows)} files to {os.path.join(a.out, 'sources_log.csv')}")
    print("\nNext: add Freesound clips (hammer, door slam, drops) to public_transients/")


if __name__ == "__main__":
    main()
