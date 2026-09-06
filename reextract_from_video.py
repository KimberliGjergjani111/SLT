"""
Rebuild the .npy feature clips from the raw videos in data/_raw/.

WHY THIS EXISTS
A .npy stores only the extracted per-frame vector. Change the feature
definition - add the body anchor, add a face signal, change SEQUENCE_LENGTH -
and every existing clip becomes unusable. That is exactly what happened when
the body anchor was added: 211 clips had to be thrown away because no video had
been kept.

With 02_data_collector.py saving raw video (config.SAVE_RAW_VIDEO), that never
needs to happen again. Change the feature code, run this, and the whole dataset
is regenerated offline in minutes instead of being re-filmed over days.

USAGE
    python reextract_from_video.py            # regenerate under current schema
    python reextract_from_video.py --dry-run  # list what would be written

Output goes to config.DATA_DIR, which follows USE_BODY_ANCHOR, so re-extracting
under a different setting cannot overwrite the other schema's dataset.
Run rebuild_index.py afterwards, then 03_model_trainer.py.
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np
import mediapipe.python.solutions.hands as mp_hands

import config
from lgja_features import extract_frame_features, TOTAL_FEATURES
from lgja_pose import PoseTracker
from lgja_sequence_features import pad_or_truncate_sequence

SEQUENCE_LENGTH = config.SEQUENCE_LENGTH
VIDEO_PATTERNS = ("*.mp4", "*.avi")


def label_from_filename(path):
    """Pershendetje_0007.mp4 -> ('Pershendetje', 7)"""
    stem = os.path.splitext(os.path.basename(path))[0]
    label, _, index = stem.rpartition("_")
    if not label or not index.isdigit():
        return None, None
    return label, int(index)


def extract_one(video_path, hands, verbose=False):
    """Run the live feature pipeline over a whole video, frame by frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    # Same cadence as the live capture loop, so re-extracted clips match what
    # the camera path produces rather than being subtly "better".
    pose_tracker = PoseTracker()
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # NOTE: the collector already flipped the image before writing it, so
        # the video is in the same orientation the model sees live. Do not
        # flip again here.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        pose_landmarks = pose_tracker.get(rgb)
        # Unconditional, matching 02_data_collector.py: the hand block is
        # zero-padded when no hand is visible, but the body anchor is kept.
        frames.append(extract_frame_features(results.multi_hand_landmarks,
                                             results.multi_handedness,
                                             pose_landmarks))
    cap.release()
    pose_tracker.close()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be written, change nothing")
    args = ap.parse_args()

    videos = []
    for pat in VIDEO_PATTERNS:
        videos.extend(glob.glob(os.path.join(config.RAW_VIDEO_DIR, pat)))
    videos.sort()

    if not videos:
        print(f"No videos in {config.RAW_VIDEO_DIR}")
        print("Record with 02_data_collector.py (config.SAVE_RAW_VIDEO must be on).")
        return

    print(f"Found {len(videos)} videos in "
          f"{os.path.relpath(config.RAW_VIDEO_DIR, config.PROJECT_ROOT)}")
    print(f"Schema: USE_BODY_ANCHOR={config.USE_BODY_ANCHOR} "
          f"-> {TOTAL_FEATURES} features/frame, {SEQUENCE_LENGTH} frames")
    print(f"Writing to: {os.path.relpath(config.DATA_DIR, config.PROJECT_ROOT)}")
    if args.dry_run:
        print("(dry run - nothing will be written)\n")

    os.makedirs(config.DATA_DIR, exist_ok=True)
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MAX_NUM_HANDS,
        model_complexity=config.HAND_MODEL_COMPLEXITY,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )

    written = skipped = failed = 0
    for i, video in enumerate(videos, 1):
        label, index = label_from_filename(video)
        if label is None:
            print(f"  ! unrecognised name, skipping: {os.path.basename(video)}")
            skipped += 1
            continue

        frames = extract_one(video, hands)
        if not frames:
            print(f"  ! unreadable, skipping: {os.path.basename(video)}")
            failed += 1
            continue
        if len(frames) < config.MIN_FRAMES_PER_GESTURE:
            print(f"  ! too short ({len(frames)} frames), skipping: "
                  f"{os.path.basename(video)}")
            skipped += 1
            continue

        out = os.path.join(config.DATA_DIR, f"{label}_{index:04d}.npy")
        if not args.dry_run:
            np.save(out, pad_or_truncate_sequence(frames, SEQUENCE_LENGTH))
        written += 1
        if i % 25 == 0 or i == len(videos):
            print(f"  {i}/{len(videos)} processed")

    hands.close()
    print(f"\n{'Would write' if args.dry_run else 'Wrote'} {written} clips"
          f"   skipped {skipped}   failed {failed}")
    if not args.dry_run and written:
        print("\nNext:  python rebuild_index.py   then   python 03_model_trainer.py")


if __name__ == "__main__":
    main()
