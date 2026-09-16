"""
Final evaluation: produces every number reported in the thesis.

Run:
    python 06_final_evaluation.py            # clip-level analyses (minutes)
    python 06_final_evaluation.py --live     # + live replay of every video (slow)

Writes results/final_results.json (machine-readable) and
results/final_report.txt (human-readable). Every figure in the thesis should be
traceable to one of these two files.

PROTOCOLS
1. Pooled 5-fold cross-validation over all clips and classes. Clips from every
   signer appear on both sides of the split, so this measures performance on
   signers the model has already seen. Optimistic by construction.
2. Leave-one-signer-out (LOSO), clip level. Train on two signers, test on the
   third, for each of the three signers. Restricted to classes all three
   signers recorded, so no test class is unknowable to the model.
3. Ablations under LOSO: hand landmarks only vs. hands + body anchor, and the
   three feature designs (raw / trajectory / both).
4. (--live) LOSO, live. Each held-out signer's raw videos are replayed through
   the real inference loop (MediaPipe -> features -> SignRecognizer), in both
   segment and sliding-window modes. A Background clip counts as correct when
   no word is emitted.
"""

import argparse
import glob
import importlib
import importlib.util
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold

import config
from lgja_sequence_features import extract_trajectory_features

RESULTS_DIR = os.path.join(config.PROJECT_ROOT, "results")
LIVE_CACHE = os.path.join(config.PROJECT_ROOT, "data", "cache_live_body")
SEEDS = (0, 1, 2, 3, 4)


def build_model(seed=42):
    # Identical to 03_model_trainer.py so the evaluation measures the shipped model.
    return RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1,
                                  max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)


def features(seq, cols=None, mode="both"):
    s = seq if cols is None else seq[:, cols]
    raw = s.flatten()
    if mode == "raw":
        return raw
    traj = extract_trajectory_features(s)
    return traj if mode == "trajectory" else np.concatenate([raw, traj])


def load_index():
    df = pd.read_csv(config.INDEX_FILE).drop_duplicates(subset="filepath")
    df["signer"] = df["signer"].astype(str)
    df["label"] = df["label"].astype(str).str.strip()
    df["stem"] = df["filepath"].map(lambda p: os.path.splitext(os.path.basename(p))[0])
    clips = {}
    for p, stem in zip(df["filepath"], df["stem"]):
        path = p if os.path.isabs(p) else os.path.join(config.PROJECT_ROOT, p)
        clips[stem] = np.load(path)
    return df, clips


def dataset_summary(df):
    t = df.pivot_table(index="label", columns="signer", aggfunc="size", fill_value=0)
    return {
        "clips": int(len(df)),
        "classes": int(df.label.nunique()),
        "signs_excluding_background": int(df.label.nunique() - 1),
        "per_signer": {s: int(n) for s, n in df.signer.value_counts().sort_index().items()},
        "per_class_per_signer": {l: {s: int(t.loc[l, s]) for s in t.columns} for l in t.index},
        "sessions": {f"{s}|{ses}": int(n) for (s, ses), n in df.groupby(["signer", "session"]).size().items()},
    }


def pooled_cv(df, clips):
    X = np.asarray([features(clips[s]) for s in df.stem], dtype=np.float32)
    y = df.label.to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores, oof = [], np.empty(len(y), dtype=object)
    for tr, te in cv.split(X, y):
        m = build_model().fit(X[tr], y[tr])
        pred = m.predict(X[te]); oof[te] = pred
        scores.append(accuracy_score(y[te], pred))
    oof = oof.astype(str)
    rep = classification_report(y, oof, zero_division=0, output_dict=True)
    confusions = Counter((a, b) for a, b in zip(y, oof) if a != b)
    return {
        "accuracy_mean": float(np.mean(scores)), "accuracy_std": float(np.std(scores)),
        "folds": [float(s) for s in scores],
        "per_class": {k: {m: float(v[m]) for m in ("precision", "recall", "f1-score", "support")}
                      for k, v in rep.items() if isinstance(v, dict) and k not in ("macro avg", "weighted avg")},
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "errors": int(sum(confusions.values())),
        "top_confusions": [[a, b, int(c)] for (a, b), c in confusions.most_common(15)],
    }


def shared_classes(df):
    t = df.pivot_table(index="label", columns="signer", aggfunc="size", fill_value=0)
    return sorted(l for l in t.index if all(t.loc[l, s] >= 3 for s in t.columns))


def loso(df, clips, cols=None, mode="both", seeds=(42,)):
    signers = sorted(df.signer.unique())
    out = {}
    for held in signers:
        tr = df[df.signer != held]; te = df[df.signer == held]
        Xtr = np.asarray([features(clips[s], cols, mode) for s in tr.stem], dtype=np.float32)
        Xte = np.asarray([features(clips[s], cols, mode) for s in te.stem], dtype=np.float32)
        accs, preds = [], None
        for seed in seeds:
            m = build_model(seed).fit(Xtr, tr.label.to_numpy())
            p = m.predict(Xte); accs.append(accuracy_score(te.label, p))
            if preds is None:
                preds = p
        rep = classification_report(te.label, preds, zero_division=0, output_dict=True)
        out[held] = {
            "train_clips": int(len(tr)), "test_clips": int(len(te)),
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "per_class_recall": {k: float(v["recall"]) for k, v in rep.items()
                                 if isinstance(v, dict) and k not in ("macro avg", "weighted avg")},
        }
    out["mean"] = float(np.mean([out[s]["accuracy_mean"] for s in signers]))
    return out


# ------------------------------------------------------------------ live ----
def cache_live_features(df):
    """Extract per-frame features from every raw video once, exactly as the live
    loop does (Hands every frame, Pose every POSE_EVERY_N_FRAMES)."""
    import cv2
    import mediapipe.python.solutions.hands as mp_hands
    from lgja_features import extract_frame_features
    from lgja_pose import PoseTracker
    os.makedirs(LIVE_CACHE, exist_ok=True)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=config.MAX_NUM_HANDS,
                           model_complexity=config.HAND_MODEL_COMPLEXITY,
                           min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                           min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE)
    todo = [s for s in df.stem if not os.path.exists(os.path.join(LIVE_CACHE, s + ".npz"))]
    t0 = time.time()
    for i, stem in enumerate(todo, 1):
        video = os.path.join(config.RAW_VIDEO_DIR, stem + ".mp4")
        if not os.path.exists(video):
            continue
        tracker = PoseTracker(); cap = cv2.VideoCapture(video); has, feats = [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            r = hands.process(rgb); pose = tracker.get(rgb)
            has.append(bool(r.multi_hand_landmarks))
            feats.append(extract_frame_features(r.multi_hand_landmarks, r.multi_handedness, pose))
        cap.release(); tracker.close()
        np.savez_compressed(os.path.join(LIVE_CACHE, stem + ".npz"),
                            has=np.asarray(has, bool), feats=np.asarray(feats, np.float32))
        if i % 50 == 0:
            print(f"  cached {i}/{len(todo)}  ({time.time()-t0:.0f}s)", flush=True)
    hands.close()


def live_loso(df, clips):
    import lgja_recognizer
    signers = sorted(df.signer.unique())
    out = {}
    for mode in ("segment", "sliding"):
        config.INFERENCE_MODE = mode
        importlib.reload(lgja_recognizer)
        res = {}
        for held in signers:
            tr = df[df.signer != held]; te = df[df.signer == held]
            m = build_model().fit(np.asarray([features(clips[s]) for s in tr.stem], dtype=np.float32),
                                  tr.label.to_numpy())
            per = defaultdict(lambda: [0, 0]); silent = multi = 0; wrong = Counter()
            for stem, lab in zip(te.stem, te.label):
                path = os.path.join(LIVE_CACHE, stem + ".npz")
                if not os.path.exists(path):
                    continue
                z = np.load(path); rec = lgja_recognizer.SignRecognizer(m); em = []
                for h, f in zip(z["has"], z["feats"]):
                    _, _, e = rec.update(bool(h), list(f))
                    if e:
                        em.append(e)
                e = rec.finish()
                if e:
                    em.append(e)
                if lab == config.BACKGROUND_LABEL:
                    ok = not em
                else:
                    ok = lab in em
                    silent += not em; multi += len(em) > 1
                    wrong.update((lab, x) for x in em if x != lab)
                per[lab][0] += ok; per[lab][1] += 1
            hit = sum(a for a, _ in per.values()); n = sum(b for _, b in per.values())
            res[held] = {"accuracy": hit / n if n else 0.0, "correct": hit, "total": n,
                         "per_class": {k: [int(a), int(b)] for k, (a, b) in sorted(per.items())},
                         "no_word_emitted": silent, "more_than_one_word": multi,
                         "top_wrong": [[a, b, int(c)] for (a, b), c in wrong.most_common(10)]}
        c = sum(res[s]["correct"] for s in signers); n = sum(res[s]["total"] for s in signers)
        res["overall"] = c / n if n else 0.0
        out[mode] = res
    return out


def timing(df):
    """
    Per-stage latency measured on real SIGNING frames taken from the recordings
    (so a hand is actually present, unlike an empty camera frame). Video decoding
    is excluded by loading frames first; the camera itself caps capture at ~30 fps.
    """
    import pickle
    import statistics as st
    import cv2
    import mediapipe.python.solutions.hands as mp_hands
    from lgja_features import extract_frame_features
    from lgja_pose import PoseTracker
    import lgja_recognizer
    spec = importlib.util.spec_from_file_location("rt", os.path.join(config.PROJECT_ROOT, "04_realtime_translator.py"))
    rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)

    config.INFERENCE_MODE = "segment"; importlib.reload(lgja_recognizer)
    model = pickle.load(open(config.MODEL_FILE, "rb"))
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=config.MAX_NUM_HANDS,
                           model_complexity=config.HAND_MODEL_COMPLEXITY,
                           min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                           min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE)
    stems = []
    for s in sorted(df.signer.unique()):
        sub = df[(df.signer == s) & (df.label != config.BACKGROUND_LABEL)]
        stems += list(sub.sample(n=min(12, len(sub)), random_state=0).stem)
    t_hand, t_pose, t_feat, t_rec, t_draw, t_total = [], [], [], [], [], []
    frames_with_hand = n_frames = 0
    # One continuous stream, like the live app: the videos are played back to back
    # through a SINGLE Pose tracker and recogniser. Creating them per video would
    # charge each clip the models' start-up cost, which the running app never pays.
    stream = []
    for stem in stems:
        cap = cv2.VideoCapture(os.path.join(config.RAW_VIDEO_DIR, stem + ".mp4"))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            stream.append(f)
        cap.release()
    tracker = PoseTracker(); rec = lgja_recognizer.SignRecognizer(model)
    for f in stream[:30]:                      # warm-up, not timed
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); hands.process(rgb); tracker.get(rgb)
    for frames in (stream,):
        for f in frames:
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            a = time.perf_counter(); r = hands.process(rgb); t_hand.append((time.perf_counter() - a) * 1000)
            a = time.perf_counter(); pose = tracker.get(rgb); t_pose.append((time.perf_counter() - a) * 1000)
            a = time.perf_counter()
            feats = extract_frame_features(r.multi_hand_landmarks, r.multi_handedness, pose)
            t_feat.append((time.perf_counter() - a) * 1000)
            a = time.perf_counter(); rec.update(bool(r.multi_hand_landmarks), feats)
            t_rec.append((time.perf_counter() - a) * 1000)
            a = time.perf_counter()
            rt.draw_text(f, [("guess: përkthyes  93%", (12, 28), 20, (0, 255, 255)),
                             ("Përshëndetje unë përkthyes.", (12, 54), 24, (0, 255, 0))])
            t_draw.append((time.perf_counter() - a) * 1000)
            t_total.append((time.perf_counter() - t0) * 1000)
            frames_with_hand += bool(r.multi_hand_landmarks); n_frames += 1
        tracker.close()
    hands.close()
    med = lambda x: float(st.median(x))
    mean = lambda x: float(st.mean(x))
    return {
        "videos": len(stems), "frames": n_frames, "frames_with_hand": frames_with_hand,
        "median_ms": {"hands": med(t_hand), "pose": med(t_pose), "features": med(t_feat),
                      "recognizer": med(t_rec), "text_drawing": med(t_draw), "total": med(t_total)},
        "mean_ms": {"hands": mean(t_hand), "pose": mean(t_pose), "features": mean(t_feat),
                    "recognizer": mean(t_rec), "text_drawing": mean(t_draw), "total": mean(t_total)},
        "p95_total_ms": float(np.percentile(t_total, 95)),
        "processing_fps_from_mean": 1000.0 / mean(t_total),
    }


def hardware():
    info = {"os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "machine": platform.machine(), "python": sys.version.split()[0]}
    try:
        import subprocess
        ps = ("Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name; "
              "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum; "
              "(Get-CimInstance Win32_Processor | Measure-Object NumberOfLogicalProcessors -Sum).Sum; "
              "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1); "
              "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ' | '")
        lines = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                               text=True, timeout=60).stdout.strip().splitlines()
        info.update(cpu=lines[0].strip(), cores=lines[1].strip(), logical_processors=lines[2].strip(),
                    ram_gb=lines[3].strip(), gpu=lines[4].strip() if len(lines) > 4 else "")
    except Exception as exc:  # noqa: BLE001
        info["hw_error"] = str(exc)
    import cv2, mediapipe, sklearn
    info["libraries"] = {"opencv": cv2.__version__, "mediapipe": mediapipe.__version__,
                         "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__}
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="also replay every video (slow)")
    ap.add_argument("--timing", action="store_true", help="measure per-stage latency on signing frames")
    ap.add_argument("--skip-clip", action="store_true",
                    help="reuse clip-level results already in final_results.json")
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "final_results.json")
    results = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}

    df, clips = load_index()
    results["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    results["config"] = {"sequence_length": config.SEQUENCE_LENGTH, "frame_features": config.FRAME_FEATURES,
                         "feature_mode": config.FEATURE_MODE, "use_body_anchor": config.USE_BODY_ANCHOR,
                         "pose_every_n_frames": config.POSE_EVERY_N_FRAMES,
                         "inference_mode": config.INFERENCE_MODE,
                         "confidence_threshold": config.CONFIDENCE_THRESHOLD,
                         "segment_end_gap_frames": config.SEGMENT_END_GAP_FRAMES,
                         "hand_model_complexity": config.HAND_MODEL_COMPLEXITY,
                         "min_detection_confidence": config.MIN_DETECTION_CONFIDENCE,
                         "min_tracking_confidence": config.MIN_TRACKING_CONFIDENCE,
                         "max_num_hands": config.MAX_NUM_HANDS,
                         "frame_size": [config.FRAME_WIDTH, config.FRAME_HEIGHT]}
    results["hardware"] = hardware()
    shared = shared_classes(df)
    dfs = df[df.label.isin(shared)]
    if not (args.skip_clip and "loso" in results):
        print("dataset ..."); results["dataset"] = dataset_summary(df)
        print("pooled 5-fold CV ..."); results["pooled_cv"] = pooled_cv(df, clips)
        results["shared_classes"] = shared
        results["excluded_from_cross_signer"] = sorted(set(df.label) - set(shared))
        print("leave-one-signer-out ...")
        results["loso"] = loso(dfs, clips, seeds=SEEDS)
        print("ablation: body anchor ...")
        results["ablation_body_anchor"] = {
            "hands_only_126": loso(dfs, clips, cols=slice(0, 126), seeds=SEEDS),
            "hands_plus_body_132": results["loso"],
        }
        print("ablation: feature mode ...")
        results["ablation_feature_mode"] = {m: loso(dfs, clips, mode=m, seeds=SEEDS)["mean"]
                                            for m in ("raw", "trajectory", "both")}
    if args.live:
        print("caching live features from raw video ...")
        cache_live_features(dfs)
        print("live leave-one-signer-out ...")
        results["live_loso"] = live_loso(dfs, clips)

    if args.timing:
        print("timing on signing frames ...")
        results["timing"] = timing(df)
    json.dump(results, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    write_report(results)
    print(f"\nwrote {path}")


def write_report(r):
    L = []
    d = r["dataset"]
    L.append(f"DATASET  {d['clips']} clips | {d['signs_excluding_background']} signs + Background | "
             f"signers {d['per_signer']}")
    p = r["pooled_cv"]
    L.append(f"\nPOOLED 5-FOLD CV  {p['accuracy_mean']*100:.1f}% (+/- {p['accuracy_std']*100:.1f})  "
             f"macro-F1 {p['macro_f1']:.3f}  errors {p['errors']}")
    L.append(f"\nLEAVE-ONE-SIGNER-OUT (clip level, {len(r['shared_classes'])} shared classes)")
    for s, v in r["loso"].items():
        if s != "mean":
            L.append(f"  held-out signer {s}: {v['accuracy_mean']*100:.1f}% (+/- {v['accuracy_std']*100:.1f})  "
                     f"train {v['train_clips']} / test {v['test_clips']}")
    L.append(f"  MEAN {r['loso']['mean']*100:.1f}%")
    a = r["ablation_body_anchor"]
    L.append(f"\nABLATION body anchor (LOSO mean): hands only {a['hands_only_126']['mean']*100:.1f}%  "
             f"| hands+body {a['hands_plus_body_132']['mean']*100:.1f}%")
    L.append("ABLATION feature mode (LOSO mean): " +
             "  ".join(f"{k} {v*100:.1f}%" for k, v in r["ablation_feature_mode"].items()))
    if "live_loso" in r:
        for mode, v in r["live_loso"].items():
            L.append(f"\nLIVE LOSO [{mode}] overall {v['overall']*100:.1f}%")
            for s in sorted(k for k in v if k != "overall"):
                L.append(f"  held-out signer {s}: {v[s]['accuracy']*100:.1f}%  ({v[s]['correct']}/{v[s]['total']})"
                         f"  no-word {v[s]['no_word_emitted']}  multi-word {v[s]['more_than_one_word']}")
    if "timing" in r:
        t = r["timing"]; m = t["mean_ms"]
        L.append(f"\nTIMING ({t['frames']} signing frames, {t['frames_with_hand']} with a hand): "
                 f"hands {m['hands']:.1f} | pose {m['pose']:.1f} | features {m['features']:.2f} | "
                 f"recogniser {m['recognizer']:.2f} | text {m['text_drawing']:.1f} | "
                 f"total {m['total']:.1f} ms -> {t['processing_fps_from_mean']:.1f} fps (p95 {t['p95_total_ms']:.1f} ms)")
    h = r["hardware"]
    L.append(f"\nHARDWARE {h.get('cpu')} | {h.get('cores')} cores / {h.get('logical_processors')} threads | "
             f"{h.get('ram_gb')} GB RAM | GPU {h.get('gpu')} | {h['os']} | Python {h['python']}")
    L.append("LIBRARIES " + ", ".join(f"{k} {v}" for k, v in h["libraries"].items()))
    open(os.path.join(RESULTS_DIR, "final_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
