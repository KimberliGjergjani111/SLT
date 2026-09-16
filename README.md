# LGJA Translator — Albanian Sign Language → Text

Real-time recognition of isolated Albanian Sign Language (Gjuha e Shenjave
Shqipe, LGJA) signs from an ordinary webcam, with a rule-based layer that turns
the recognised signs into readable Albanian sentences. No depth sensor, glove or
GPU is required: everything runs on a laptop CPU.

Diploma project — Computer Engineering. The vocabulary was selected with the
guidance of ANAD (Shoqata Kombëtare Shqiptare e Njerëzve që nuk Dëgjojnë).

> **Thesis version:** tag [`final-thesis-2026-09-16`](../../tree/final-thesis-2026-09-16).
> Every figure below is produced by `06_final_evaluation.py` and stored in
> [`results/final_results.json`](results/final_results.json).

---

## Results

Final dataset: **1,046 clips**, **27 signs + Background**, **3 signers**.

| Evaluation | What it measures | Accuracy |
|---|---|---|
| 5-fold cross-validation, all signers mixed | Signers the model has already seen | **96.6%** (± 1.0) |
| Leave-one-signer-out, isolated clips | A person the model has never seen | **91.7%** |
| Leave-one-signer-out, live video, segment mode | A new person, through the real-time loop | **82.2%** |
| Leave-one-signer-out, live video, sliding window | Same, older inference method | 70.3% |

Per held-out signer (clip level / live, segment mode):

| Held-out signer | Clip level | Live |
|---|---|---|
| Signer 1 | 96.6% | 90.8% |
| Signer 2 | 91.8% | 81.6% |
| Signer 3 | 86.5% | 70.5% |

**The gap between rows is the main finding.** Cross-validation mixes every
signer into training and test, so it rewards recognising a person's style, not
the sign. Reporting only 96.6% would overstate what a new user experiences.
Leave-one-signer-out uses the 22 classes all three signers recorded.

In live mode, errors are overwhelmingly **refusals, not confusions**: of 171 sign
clips not recognised, 160 produced no word at all because confidence stayed
below the threshold. Background clips stayed silent 51 times out of 55.

### Ablations (leave-one-signer-out, clip level)

| Variant | Accuracy |
|---|---|
| Hand landmarks only (126 values/frame) | 89.2% |
| **Hands + body anchor (132 values/frame)** | **91.7%** |
| Feature design: raw frames only | 91.4% |
| Feature design: trajectory summary only | 79.3% |
| **Feature design: both** | **91.7%** |

### Speed

**14–22 frames per second** of processing on an Intel Core i5-1235U. Two
identical runs on the same 1,551 signing frames gave 22.3 and 14.4 fps: this
low-power laptop CPU throttles when hot under sustained load. MediaPipe Hands
dominates the cost; the Random Forest and feature extraction take a few
milliseconds.

---

## How it works

```
webcam frame (640×480, mirrored)
  ─▶ MediaPipe Hands: 21 3-D landmarks per hand, up to 2 hands
       each landmark relative to its wrist, divided by wrist→middle-fingertip
       distance                                            → 126 values
  ─▶ MediaPipe Pose (every 3rd frame): each wrist relative to the shoulder
       midpoint, divided by shoulder width                  →   6 values
  ─▶ accumulate frames while a hand is visible
  ─▶ hand absent for 3 frames = sign finished
  ─▶ resample the whole motion to 15 frames
  ─▶ features: 15 × 132 raw values + start/end/mean-velocity/path-length
       per coordinate (4 × 132)                             → 2,508 values
  ─▶ Random Forest (200 trees) → sign + probability
  ─▶ accept if probability ≥ 0.50 and not Background
  ─▶ phrase table → Albanian sentence
```

### Design decisions

| Decision | Reason |
|---|---|
| Skeletal landmarks, not pixels | Independent of lighting, background, skin tone and clothing; needs far less data than a network trained on images. |
| **Body anchor** | Wrist-relative normalisation pins the wrist to (0,0,0) in every frame, so *where* a sign is made and whether the hand travels are lost. Many signs share a handshape and differ only by location. Six extra values restore it: +2.5 points on unseen signers. It also rescues *Të lutem*, where pressed palms make MediaPipe Hands see one hand. |
| **Segment-then-classify** | The trainer sees each sign's *whole* motion resampled to 15 frames. A sliding window over the last 15 frames shows the model a different thing (the final half-second). Classifying the completed motion matches training: 82.2% vs 70.3% live on unseen signers. |
| Random Forest | Works with a small dataset, trains in seconds on a CPU, and gives a probability used to refuse uncertain signs. |
| Leave-one-signer-out as the honest metric | An early 3-class pilot scored 100% because back-to-back recordings are near-duplicates that leak across a random split. |
| Raw video kept for every clip | Features can be re-extracted if the pipeline changes, without re-filming (`reextract_from_video.py`). |
| No data augmentation | Tested: +1.8 points overall, but it only helped single-session training data and hurt already-varied data. A real additional signer was preferred. |

---

## Vocabulary

27 signs plus `Background` (resting hands, random movement), grouped:

- **Greetings and politeness:** Përshëndetje, Faleminderit, Më fal, Të lutem, Mirupafshim, Të dua
- **Person and state:** Unë, Ti, Quhem, I lodhur, Kam uri, Buzëqeshje, Qaj, Jam dakord, Në rregull
- **Health and emergency:** I sëmurë, Ilaç, Spital, Polici, Ndihmë
- **Other:** Eja, Shqipëri
- **Presentation:** Profesore, Projekt, Përkthyes, I parë, Gjuha e shenjave

The last six words (Profesore, Projekt, Përkthyes, I parë, Ndihmë, Gjuha e
shenjave) were recorded by one signer only, so they are in the deployed model
but excluded from the cross-signer evaluation.

Example sentences produced by `gloss_to_sentence.py` (39 phrases; phrases are
found anywhere in a longer run of signs):

| Signs | Output |
|---|---|
| Përshëndetje + Profesore | Përshëndetje, profesore! |
| Projekt + Përkthyes + I parë + Gjuha e shenjave + Shqipëri | Ky projekt është përkthyesi i parë i gjuhës së shenjave shqipe. |
| Ti + Në rregull | A je në rregull? |
| Unë + I sëmurë + Spital | Unë jam i sëmurë, më çoni në spital. |
| Të lutem + Ndihmë | Të lutem, më ndihmo! |

---

## Dataset

| Signer | Clips | Recorded |
|---|---|---|
| Signer 1 | 315 | 6–7 Sep 2026 |
| Signer 2 | 461 | 6–7 Sep 2026 |
| Signer 3 | 270 | 15–16 Sep 2026 |

Sessions varied lighting, clothing and background. A clip lasts about 40 frames
(≈ 1.4 s). Each recording produces:

- `data/sequences_body/<Sign>_NNNN.npy` — 15 × 132 landmark features (**in this repository**)
- `data/_raw/<Sign>_NNNN.mp4` — the raw video (**not in this repository**: it shows signers' faces and is 300 MB)
- `data/_raw/<Sign>_NNNN.json` — signer, session, date, frame count, fps

The committed `.npy` files contain landmark coordinates only, not images.

---

## Files

| File | Purpose |
|---|---|
| `config.py` | All settings: camera, paths, thresholds, feature schema, inference mode. Every script reads from here. |
| `lgja_features.py` | Per-frame hand landmarks + body anchor (132 values). |
| `lgja_pose.py` | Runs MediaPipe Pose every 3rd frame. |
| `lgja_sequence_features.py` | Resampling to 15 frames and the 2,508-value feature vector. |
| `lgja_recognizer.py` | Live recognition: segment-then-classify or sliding window. |
| `gloss_to_sentence.py` | Signs → Albanian sentences (phrase table + proper spelling). |
| `01_hand_tracking_test.py` | Camera and MediaPipe sanity check. |
| `02_data_collector.py` | Records clips (features + raw video + metadata). |
| `rebuild_index.py` | Regenerates the dataset index from files on disk. |
| `reextract_from_video.py` | Rebuilds all features from the raw videos. |
| `03_model_trainer.py` | Trains the Random Forest, cross-validates, saves the model. |
| `05_evaluate_model.py` | Confusion matrices and per-class report. |
| `06_final_evaluation.py` | **Every number in the thesis.** |
| `04_realtime_translator.py` | **Main demo:** real-time OpenCV window. |
| `app.py` | The same translator as a local Streamlit page. |

---

## Setup

Python 3.12 on Windows.

```powershell
python -m venv lgja_env
lgja_env\Scripts\activate
pip install -r requirements.txt
```

## Usage

```powershell
# run the translator
python 04_realtime_translator.py        # keys: C clear, Backspace undo word, Q/Esc quit
python -m streamlit run app.py          # or as a web page

# record new clips - always set the signer first
$env:LGJA_SIGNER = 1; $env:LGJA_SESSION = "session-name"
python 02_data_collector.py             # SPACE start/stop, sign key save, Z undo, ESC quit

# rebuild and train after recording
python rebuild_index.py
python 03_model_trainer.py

# reproduce every thesis figure (--live replays all videos; needs data/_raw)
python 06_final_evaluation.py --live --timing
```

Environment switches (no code edits needed):

| Variable | Default | Effect |
|---|---|---|
| `LGJA_CAMERA` | `0` | Camera index |
| `LGJA_SIGNER` / `LGJA_SESSION` | `1` / today | Tag recordings with who recorded them |
| `LGJA_MODE` | `segment` | `sliding` for the older inference method |
| `LGJA_BODY` | `1` | `0` for the original hands-only schema (separate dataset and model) |
| `LGJA_SEQLEN` | `15` | Frames per sign (separate dataset and model) |

---

## Limitations

- **Three signers.** Enough for an honest unseen-signer test, not enough to represent the community's range of signing styles.
- **Six words from one signer** cannot be evaluated on unseen signers.
- **Isolated signs only.** Signs must be separated by lowering the hands; continuous signing is not supported.
- **No facial expressions.** In sign language the face carries grammatical meaning; this system uses hands and their location only.
- **Rule-based sentences.** The phrase table is not a full translation; LGJA grammar differs from written Albanian.
- **Indoor laptop-camera recordings only**; strong backlight and outdoor conditions were not tested.

## Future work

Vocabulary of 40 signs with ANAD; more signers, especially native LGJA users,
with every word recorded by at least two people; facial landmarks; sequence
models once the dataset is large enough; continuous signing.
