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
import os
import re
from collections import Counter

import numpy as np

import config

FILENAME_RE = re.compile(r"^(?P<label>.+)_(?P<num>\d+)\.npy$")


def main():
    paths = sorted(glob.glob(os.path.join(config.DATA_DIR, "*.npy")))
    if not paths:
        print(f"No .npy files found in {config.DATA_DIR}")
        return

    rows = []
    bad_shape = []
    dist = Counter()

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

        rows.append((os.path.relpath(path, config.PROJECT_ROOT).replace("\\", "/"), label))
        dist[label] += 1

    with open(config.INDEX_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "label"])
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {os.path.basename(config.INDEX_FILE)}")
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
