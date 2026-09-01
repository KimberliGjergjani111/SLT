"""
Renders the evaluation figures for your thesis from the out-of-fold
cross-validation predictions saved by 03_model_trainer.py.

Every prediction here was made by a model that did NOT see that clip during
training, so these numbers are safe to cite in your defense.

Outputs:
  classification_report.txt   - per-class precision / recall / F1
  confusion_matrix.png        - raw counts
  confusion_matrix_norm.png   - row-normalised (recall per true class)
"""

import pickle

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import config


def main():
    with open(config.CV_PRED_FILE, "rb") as f:
        data = pickle.load(f)
    y_true, y_pred = data["y_true"], data["y_pred"]
    cv_scores = data.get("cv_scores")

    if cv_scores is not None:
        print(f"Cross-validation accuracy: {cv_scores.mean()*100:.1f}% "
              f"(+/- {cv_scores.std()*100:.1f}%)")
    print(f"Out-of-fold accuracy:      {accuracy_score(y_true, y_pred)*100:.1f}% "
          f"({len(y_true)} clips)\n")

    classes, counts = np.unique(y_true, return_counts=True)
    print("--- SAMPLES PER CLASS ---")
    for cls, count in zip(classes, counts):
        print(f"  {cls:<16} {count:>3}")

    report = classification_report(y_true, y_pred, zero_division=0)
    print("\n--- CLASSIFICATION REPORT (out-of-fold) ---")
    print(report)
    with open(config.REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report)

    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    for normalize, fname, title in [
        (None, config.CONFUSION_PNG, "Confusion Matrix - LGJA (counts)"),
        ("true", config.CONFUSION_PNG.replace(".png", "_norm.png"),
         "Confusion Matrix - LGJA (recall per true class)"),
    ]:
        cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d",
                    cmap="Blues", xticklabels=labels, yticklabels=labels,
                    square=True, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        fig.savefig(fname, dpi=200)
        plt.close(fig)
        print(f"Saved {fname}")


if __name__ == "__main__":
    main()
