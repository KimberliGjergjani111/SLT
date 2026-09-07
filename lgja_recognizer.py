"""
Turns a stream of per-frame features into recognised signs.

WHY THIS FILE EXISTS
04_realtime_translator.py and app.py both need this logic, and when it was
duplicated they drifted. Worse, the live logic has to stay in step with how
03_model_trainer.py builds its input - the trainer resamples the WHOLE motion
to SEQUENCE_LENGTH frames, so any live path that feeds the model something else
is evaluating a representation it was never trained on.

THE TWO MODES (config.INFERENCE_MODE)

  "sliding"  Classify the last SEQUENCE_LENGTH consecutive frames every few
             frames and majority-vote. Reacts while the sign is happening, but
             shows the model only the most recent ~0.5 s of it. A sign whose
             distinctive part comes early is judged on its final pose alone -
             which is why Te lutem (hands coming together, then held) was read
             as Me fal in 9 of 11 recordings.

  "segment"  Accumulate frames while the hand is up; when it goes down,
             classify the whole motion once. This is exactly the trainer's
             representation. One prediction per sign, no mid-sign flicker, at
             the cost of the word appearing after the sign rather than during.

MEASURED, on a held-out signer (train on signer 1, replay signer 2's recordings
through each loop): sliding 27.2%, segment 42.9%.
"""

import math
from collections import Counter, deque

import numpy as np

import config
from lgja_sequence_features import sequence_to_features

VOTE_MIN = max(2, math.ceil(config.SMOOTHING_WINDOW * 0.6))


class SignRecognizer:
    """
    Feed it one frame at a time; it tells you the current best guess and
    whether a word should be appended to the sentence.

    update() returns (label, confidence, emitted_word_or_None).
    """

    def __init__(self, model):
        self.model = model
        self.mode = config.INFERENCE_MODE
        self.frame_i = 0
        self.top = ("-", 0.0)
        # sliding state
        self._buffer = deque(maxlen=config.SEQUENCE_LENGTH)
        self._recent = deque(maxlen=config.SMOOTHING_WINDOW)
        self._last_added = None
        self._cooldown_at = -10 ** 9
        # segment state
        self._acc = []
        self._missing = 0

    # ------------------------------------------------------------------ #
    def reset(self):
        self._buffer.clear()
        self._recent.clear()
        self._acc = []
        self._missing = 0
        self._last_added = None
        self.top = ("-", 0.0)

    def _classify(self, frames):
        proba = self.model.predict_proba(
            sequence_to_features(frames).reshape(1, -1))[0]
        k = int(np.argmax(proba))
        return str(self.model.classes_[k]), float(proba[k])

    # ------------------------------------------------------------------ #
    def update(self, has_hand, features):
        self.frame_i += 1
        if self.mode == "segment":
            return self._update_segment(has_hand, features)
        return self._update_sliding(has_hand, features)

    def _update_sliding(self, has_hand, features):
        if has_hand:
            self._buffer.append(features)
        else:
            self._buffer.clear()
            self._recent.clear()
            self.top = ("-", 0.0)
            return self.top[0], self.top[1], None

        emitted = None
        if (len(self._buffer) == config.SEQUENCE_LENGTH
                and self.frame_i % config.PREDICT_EVERY_N_FRAMES == 0):
            label, conf = self._classify(list(self._buffer))
            self.top = (label, conf)
            if conf >= config.CONFIDENCE_THRESHOLD and label != config.BACKGROUND_LABEL:
                self._recent.append(label)
                cand, votes = Counter(self._recent).most_common(1)[0]
                if (votes >= VOTE_MIN and cand != self._last_added
                        and (self.frame_i - self._cooldown_at) > config.WORD_COOLDOWN_FRAMES):
                    emitted = cand
                    self._last_added = cand
                    self._cooldown_at = self.frame_i
            else:
                self._recent.clear()
        return self.top[0], self.top[1], emitted

    def finish(self):
        """
        Classify whatever is still accumulated, as if the hand had just gone
        down. Only needed when the stream ENDS mid-sign - replaying a recorded
        video, or shutting the camera down. A live camera loop does not need
        it: the hand going down triggers the flush by itself.

        Without this, replaying a recording that stops while the hand is still
        up emits nothing at all, which made segment mode measure 1.1% instead
        of 42.9% in offline evaluation.
        """
        if self.mode != "segment" or len(self._acc) < config.MIN_FRAMES_PER_GESTURE:
            self._acc = []
            return None
        label, conf = self._classify(self._acc)
        self.top = (label, conf)
        self._acc = []
        if conf >= config.CONFIDENCE_THRESHOLD and label != config.BACKGROUND_LABEL:
            return label
        return None

    def _update_segment(self, has_hand, features):
        emitted = None
        if has_hand:
            self._acc.append(features)
            self._missing = 0
            # Show a provisional guess so the UI is not frozen mid-sign. This
            # is display only - it never appends a word.
            if (len(self._acc) >= config.MIN_FRAMES_PER_GESTURE
                    and self.frame_i % config.PREDICT_EVERY_N_FRAMES == 0):
                self.top = self._classify(self._acc)
        else:
            self._missing += 1
            if self._acc and self._missing >= config.SEGMENT_END_GAP_FRAMES:
                # Hand is down: the sign is over, classify the whole motion.
                if len(self._acc) >= config.MIN_FRAMES_PER_GESTURE:
                    label, conf = self._classify(self._acc)
                    self.top = (label, conf)
                    if (conf >= config.CONFIDENCE_THRESHOLD
                            and label != config.BACKGROUND_LABEL):
                        emitted = label
                self._acc = []
        return self.top[0], self.top[1], emitted
