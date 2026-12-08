from __future__ import annotations

import numpy as np


CLASS_NAMES = ("positive", "neutral", "negative")
RELATION_NAMES = (
    "same",
    "neutral_involved",
    "visual_positive_text_negative",
    "visual_negative_text_positive",
)
VISUAL = {"happy": 0, "neutral": 1, "sad": 2, "angry": 2, "disgust": 2, "fear": 2}
TEXT = {name: i for i, name in enumerate(CLASS_NAMES)}


def labels(visual, text):
    v, t = VISUAL.get(str(visual).lower(), -1), TEXT.get(str(text).lower(), -1)
    if min(v, t) < 0:
        return None
    r = relation(v, t)
    return {
        "visual_label": v,
        "text_label": t,
        "relation_label": r,
        "stratum": "S1" if r == 0 else "S2" if r == 1 else "S3",
        "affect_target": v if r == 0 else -1,
    }


def relation(v, t):
    if v not in (0, 1, 2) or t not in (0, 1, 2):
        raise ValueError("Labels must use positive=0, neutral=1, negative=2")
    return 0 if v == t else 1 if 1 in (v, t) else 2 if v == 0 else 3


def candidate_mask(rows):
    mask = np.zeros((len(rows), 3), dtype=bool)
    for i, row in enumerate(rows):
        mask[i, [row["visual_label"], row["text_label"]]] = True
    return mask
