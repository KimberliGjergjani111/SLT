"""
Trains the sequence classifier for the LGJA translator.

WHAT THIS DOES DIFFERENTLY vs the old trainer
  * De-duplicates the index (the old CSV listed some clips 2-3x -> leakage).
  * Builds the model input with the SHARED sequence_to_features() so training
    and inference can't drift apart.
  * Reports 5-fold stratified CROSS-VALIDATION accuracy (mean +/- std). With
    only ~200 clips this is far more trustworthy than a single 20% test split,
    because every clip is used for evaluation exactly once, in a fold where the
    model never saw it.
  * Saves the out-of-fold predictions for the whole dataset so the evaluator's
    confusion matrix / per-class report matches that same honest number and
    never scores the model on rows it trained on.
  * The DEPLOYED model is then refit on 100% of the data (standard practice -
    you validate with CV, you ship the model trained on everything).
  * Trains ONE model (the old file built two and saved the untuned one).
"""

import json
import os
import pickle
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.metrics import accuracy_score, classification_report

import config
from lgja_sequence_features import FEATURE_VECTOR_LENGTH, sequence_to_features


def build_model():
    # 200 trees keeps real-time predict_proba fast on a laptop with negligible
    # accuracy cost vs 400 at this dataset size.
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced_subsample",  # counteract class imbalance
        n_jobs=-1,
        random_state=42,
    )


def load_dataset():
    df = pd.read_csv(config.INDEX_FILE)
    before = len(df)
    df = df.drop_duplicates(subset="filepath").reset_index(drop=True)
    if len(df) != before:
        print(f"Dropped {before - len(df)} duplicate index rows.")

    X, y, kept = [], [], 0
    for _, row in df.iterrows():
        path = row["filepath"]
        if not os.path.isabs(path):
            path = os.path.join(config.PROJECT_ROOT, path)
        if not os.path.exists(path):
            print(f"  ! missing, skipping: {row['filepath']}")
            continue
        seq = np.load(path)
        X.append(sequence_to_features(seq))
        y.append(str(row["label"]).strip())
        kept += 1

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    print(f"Loaded {kept} sequences -> feature matrix {X.shape} "
          f"(expected (*, {FEATURE_VECTOR_LENGTH}))")
    return X, y


def main():
    X, y = load_dataset()

    dist = Counter(y)
    print("\n--- CLASS DISTRIBUTION ---")
    for label, count in sorted(dist.items(), key=lambda kv: -kv[1]):
        print(f"  {label:<16} {count:>3}")

    too_small = [lbl for lbl, c in dist.items() if c < 5]
    if too_small:
        print(f"\nWARNING: <5 samples, will barely train: {too_small}")
    if len(dist) < 2:
        print("Need at least 2 classes. Collect more data.")
        return

    n_splits = min(5, min(dist.values()))
    if n_splits < 2:
        print("Smallest class has <2 samples - cannot cross-validate. Collect more.")
        return
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # ---- Cross-validation: the headline number ---------------------------- #
    scores = cross_val_score(build_model(), X, y, cv=cv, scoring="accuracy")
    print(f"\n{n_splits}-fold CV accuracy: {scores.mean()*100:.1f}% "
          f"(+/- {scores.std()*100:.1f}%)   folds: "
          f"{', '.join(f'{s*100:.0f}' for s in scores)}")

    # ---- Out-of-fold predictions for the whole dataset -------------------- #
    y_oof = cross_val_predict(build_model(), X, y, cv=cv)
    print(f"Out-of-fold accuracy: {accuracy_score(y, y_oof)*100:.1f}%")
    print(classification_report(y, y_oof, zero_division=0))

    # ---- Deployed model: refit on ALL data ------------------------------- #
    final = build_model()
    final.fit(X, y)
    # For single-sample real-time predict, thread-pool overhead (n_jobs=-1)
    # more than doubles latency. Force serial prediction in the deployed model.
    final.n_jobs = 1

    with open(config.MODEL_FILE, "wb") as f:
        pickle.dump(final, f)
    with open(config.CV_PRED_FILE, "wb") as f:
        pickle.dump({"y_true": y, "y_pred": y_oof, "cv_scores": scores}, f)
    with open(config.LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(dist.keys()), f, ensure_ascii=False, indent=2)

    print(f"\nSaved model          -> {os.path.basename(config.MODEL_FILE)}")
    print(f"Saved CV predictions -> {os.path.basename(config.CV_PRED_FILE)}")
    print(f"Saved labels         -> {os.path.basename(config.LABELS_FILE)}")
    print("\nNext: python 05_evaluate_model.py")


if __name__ == "__main__":
    main()
