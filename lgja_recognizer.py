"""
Shared segment-then-classify recognition logic for both real-time front-ends
(04_realtime_translator.py and app.py) - so they use the exact same segmentation
and accept/reject rules and can never drift apart the way the old feature
pipeline once did.

WHY SEGMENT-THEN-CLASSIFY (not continuous sliding-window prediction):
Predicting on every frame and smoothing afterwards still flickers between
labels, because a 15-frame window covers a different slice of the sign every
time it slides. Instead we detect where a sign STARTS and ENDS (matching how
the training data was recorded) and classify the whole motion exactly once.
One prediction per sign = no flicker.

WHY ACCEPT-THRESHOLD + MARGIN (not confidence alone):
A RandomForest always outputs a probability for every class, even for input it
has never seen anything like - it has no built-in "none of the above". The top
probability alone is not a reliable "is this even one of my signs?" signal
(see docs - a half-formed sign can still score >70% on some class). Requiring
BOTH a high top probability AND a clear gap to the second-best class catches
the "confidently wrong" case: an ambiguous/unknown input tends to leave the
model torn between two-plus classes, which shows up as a small margin even
when the top score looks confident.

THE HONEST LIMIT: with only ~17 recorded "Background" clips, this is a partial
fix. The real fix is recording many more Background / not-a-sign examples
(resting hands, transitions, half-formed signs) - see README Phase B.
"""

import numpy as np

import config
from lgja_sequence_features import sequence_to_features


class SignSegmenter:
    """
    Feed it one frame's result at a time. It tells you when a sign has just
    finished (hand left the frame, or went still after moving); the finished
    motion is available as `.motion` until you call `reset()`.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.motion = []
        self.prev_feat = None
        self.absent = 0
        self.still = 0
        self.moved_enough = False

    def update(self, has_hand, feat=None):
        """Returns True when `self.motion` holds a just-finished sign."""
        finalize = False

        if has_hand:
            self.absent = 0
            fa = np.asarray(feat, dtype=np.float32)
            if self.prev_feat is not None:
                delta = float(np.mean(np.abs(fa - self.prev_feat)))
                if delta > config.STILL_EPS * 1.8:
                    self.moved_enough = True
                self.still = self.still + 1 if delta < config.STILL_EPS else 0
            self.prev_feat = fa

            if len(self.motion) < config.MAX_FRAMES_PER_GESTURE:
                self.motion.append(feat)

            if (self.moved_enough and self.still >= config.STILL_FRAMES
                    and len(self.motion) >= config.MIN_FRAMES_PER_GESTURE):
                finalize = True
        else:
            self.absent += 1
            self.prev_feat = None
            self.still = 0
            if self.motion and self.absent >= config.HAND_ABSENT_FRAMES:
                finalize = True

        if finalize and not self.moved_enough:
            # the hand was there but never moved - not a sign attempt, drop it
            self.reset()
            return False

        return finalize


def classify_motion(model, motion):
    """
    Classify one finished motion (list of per-frame feature vectors).
    Returns (label, top_probability, margin) or None if too short to classify.
    """
    if len(motion) < config.MIN_FRAMES_PER_GESTURE:
        return None

    # Drop frames from the hand entering/leaving the shot - the recorded
    # training clips don't have that transit noise at their boundaries.
    trim = min(3, int(len(motion) * config.MOTION_TRIM_FRAC))
    core = (motion[trim:len(motion) - trim]
            if trim and len(motion) - 2 * trim >= config.MIN_FRAMES_PER_GESTURE
            else motion)

    x = sequence_to_features(core).reshape(1, -1)
    proba = model.predict_proba(x)[0]
    order = np.argsort(proba)[::-1]
    p1, p2 = float(proba[order[0]]), float(proba[order[1]])
    return str(model.classes_[order[0]]), p1, p1 - p2


def is_accepted(label, p1, margin):
    return (p1 >= config.ACCEPT_THRESHOLD
            and margin >= config.MARGIN_THRESHOLD
            and label != config.BACKGROUND_LABEL)
