"""
Rebuild lgja_sequence_index.csv from the .npy files that actually exist on
disk.

WHY YOU NEED THIS:
The old data collector reset its per-label counter to 1 every time it was
launched. A second recording session therefore overwrote files from the first
session (Pershendetje_0001.npy, ...), while still *appending* new rows to the
CSV. The result: the CSV listed ~280 samples but only ~210 files existed, and
the trainer loaded the surviving duplicates two or three times each - which
leaks near-identical rows into the "test" split and inflates accuracy.

This script throws the hand-maintained CSV away and regenerates it purely from
the filenames on disk, which is the only trustworthy source. It also validates
the shape of every array and reports the class distribution.

Run it any time after a recording session:
    python rebuild_index.py
"""

import csv
import glob
import json
import os
import re
from collections import Counter

import numpy as np

import config

FILENAME_RE = re.compile(r"^(?P<label>.+)_(?P<num>\d+)\.npy$")


def signer_and_session(npy_name):
    """
    Recover who recorded a clip, and in which sitting, from the sidecar JSON
    that 02_data_collector.py writes beside the raw video.

    The index is regenerated from disk, so this metadata must be recoverable
    from disk too - otherwise a rebuild would silently erase the signer labels
    and make a train-on-some-signers / test-on-unseen-signers split impossible.

    Clips recorded before signer tagging existed have a sidecar without those
    fields: fall back to signer "1" and take the session from the recording
    date already stored there.
    """
    stem = os.path.splitext(npy_name)[0]
    meta_path = os.path.join(config.RAW_VIDEO_DIR, stem + ".json")
    if not os.path.exists(meta_path):
        return "unknown", "unknown"
    try:
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return "unknown", "unknown"
    signer = str(meta.get("signer", "1"))
    session = str(meta.get("session") or meta.get("recorded", "unknown")[:10])
    return signer, session


def main():
    paths = sorted(glob.glob(os.path.join(config.DATA_DIR, "*.npy")))
    if not paths:
        print(f"No .npy files found in {config.DATA_DIR}")
        return

    rows = []
    bad_shape = []
    dist = Counter()
    by_signer = Counter()

    for path in paths:
        name = os.path.basename(path)
        m = FILENAME_RE.match(name)
        if not m:
            print(f"  ! skipping unrecognised filename: {name}")
            continue
        label = m.group("label")

        try:
            arr = np.load(path)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! cannot load {name}: {exc}")
            continue

        if arr.ndim != 2 or arr.shape[1] != config.FRAME_FEATURES:
            bad_shape.append((name, arr.shape))

        signer, session = signer_and_session(name)
        rows.append((os.path.relpath(path, config.PROJECT_ROOT).replace(chr(92), "/"),
                     label, signer, session))
        dist[label] += 1
        by_signer[signer] += 1

    with open(config.INDEX_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label", "signer", "session"])
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {os.path.basename(config.INDEX_FILE)}")
    print(chr(10) + "--- BY SIGNER ---")
    for signer_id, count in sorted(by_signer.items()):
        print(f"  signer {signer_id:<10} {count:>3}")
    if "unknown" in by_signer:
        print("  ('unknown' = no sidecar JSON; raw video may have been deleted)")
    print("\n--- CLASS DISTRIBUTION ON DISK ---")
    for label, count in sorted(dist.items(), key=lambda kv: -kv[1]):
        flag = "  <-- low" if count < 20 else ""
        print(f"  {label:<16} {count:>3}{flag}")

    if bad_shape:
        print("\n--- FILES WITH UNEXPECTED SHAPE (frames, features) ---")
        for name, shape in bad_shape:
            print(f"  {name}: {shape}  (expected (*, {config.FRAME_FEATURES}))")
        print("These were recorded with a different feature definition. Re-record "
              "them, or delete them before training.")

    total = sum(dist.values())
    n_classes = len(dist)
    print(f"\nTotal: {total} sequences across {n_classes} classes "
          f"(avg {total / n_classes:.1f}/class)")


if __name__ == "__main__":
    main()
