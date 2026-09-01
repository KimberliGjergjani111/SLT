# LGJA Translator — Albanian Sign Language → Text

Real-time recognition of isolated Albanian Sign Language (Gjuha e Shenjave
Shqipe) signs from webcam video, with a rule-based layer that assembles the
recognised signs into readable Albanian.

Diploma project — Computer Engineering.

---

## How it works

```
webcam ─▶ MediaPipe Hands ─▶ per-frame landmark features (126)
       ─▶ accumulate while hand is visible
       ─▶ on hand-down: resample motion to 15 frames
       ─▶ trajectory features (start, end, mean velocity, path length → 504)
       ─▶ RandomForest classifier ─▶ sign label
       ─▶ gloss→sentence rules ─▶ Albanian text
```

**Segmentation is by hand presence:** raise your hand, perform one sign, lower
it. The moment the hand leaves the frame the whole motion is classified as one
sign. Sign isolated signs with a short pause between them (this matches how the
training data was recorded).

### Why these choices (for the defense)

| Decision | Reason |
|---|---|
| MediaPipe landmarks, not raw pixels | 21×2 hand joints are lighting/background invariant and need orders of magnitude less data than a CNN on pixels. |
| Trajectory features + RandomForest | Trains in seconds on a laptop, cannot silently overfit ~25 samples/class the way a small LSTM can, trivial to explain. An LSTM comparison is Phase B. |
| Wrist-relative + scale-normalised landmarks | Same sign performed near/far from the camera produces the same features. |
| Cross-validation as the headline metric | A 20% test split of ~200 clips is ~40 samples — too small to trust. 5-fold CV evaluates every clip exactly once, unseen. |

### Known limitations (state these explicitly in the thesis)

- **Single signer.** All data recorded by one person. A different signer, or
  different lighting/clothing/background, will score lower.
- **Isolated signs only,** not continuous natural signing (no co-articulation,
  no automatic sentence segmentation).
- **Location is partly discarded.** Features are wrist-relative, so *where* on
  the body a sign is made is not fully represented. Phase B adds a
  face-anchored location signal.
- Small vocabulary (proof-of-concept lexicon).

---

## Files

| File | Purpose |
|---|---|
| `config.py` | **All settings** — camera index, sequence length, thresholds, paths. Every script reads from here. |
| `01_hand_tracking_test.py` | Camera + MediaPipe sanity check. Run first when something breaks. |
| `02_data_collector.py` | Record sign motions. Counter resumes from disk — never overwrites. |
| `rebuild_index.py` | Regenerate `lgja_sequence_index.csv` from the `.npy` files on disk (the trustworthy source). Run after every collection session. |
| `03_model_trainer.py` | Train + cross-validate the RandomForest. Saves `lgja_model.pkl`, `lgja_cv_predictions.pkl`, `lgja_labels.json`. |
| `05_evaluate_model.py` | Confusion matrices + per-class report from out-of-fold predictions. Thesis figures. |
| `04_realtime_translator.py` | **Primary demo** — OpenCV window, real-time translation. |
| `app.py` | Same logic as a local Streamlit website. |
| `lgja_features.py` | Per-frame landmark extraction + normalisation. |
| `lgja_sequence_features.py` | Motion → fixed-size feature vector. `sequence_to_features()` is the single shared entry point. |
| `gloss_to_sentence.py` | Recognised signs → Albanian sentence (rule-based). |

---

## Setup

```powershell
python -m venv lgja_env
lgja_env\Scripts\activate
pip install -r requirements.txt
```

Set which camera to use (0 = laptop, 1 = external) without editing code:

```powershell
$env:LGJA_CAMERA = 1
```

## Workflow

```powershell
# 1. check the camera
python 01_hand_tracking_test.py

# 2. record data  (SPACE = start/stop, label key = save, z = undo, ESC = quit)
python 02_data_collector.py

# 3. rebuild the index from disk
python rebuild_index.py

# 4. train + cross-validate
python 03_model_trainer.py

# 5. generate thesis figures
python 05_evaluate_model.py

# 6. run the translator
python 04_realtime_translator.py
#    ...or the website:
streamlit run app.py
```

---

## Current status (Phase A)

- 9 signs, ~211 clips, one signer.
- 5-fold CV accuracy ≈ **93.8% (± 1.9%)**.
- Weakest classes: `Background` (recall 0.82), `Te dua` (F1 0.88).

### Roadmap

- **Phase B** — feature schema v2 (hands + face-anchored location), re-collect
  to ~40 clips × 15–20 signs, data augmentation, LSTM/GRU comparison.
- **Phase C** — text → sign (reference-clip playback), UI polish, full
  evaluation suite (latency, ablations), thesis writeup.
