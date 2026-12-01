"""Weight the components into the two predictions and put them on the label scale.

Per target:  raw = base level + weights * type levels + weights * index + weights * further parts
then identical texts are averaged, level shifts are added, and the result is mapped to  mean + spread * z.

Under Lin's CCC a prediction scores its correlation with the labels only when it has the labels' mean and spread,
so the last step matters as much as the ranking. WEIGHTS and SCALE were solved from the leaderboard scores of our
own earlier submissions (analysis/gains.py). They are aggregate fits: no single label is estimated.
"""
import numpy as np

from index import BASE_AROUSAL, NEUTRAL_VALENCE, PROCEDURAL_TYPES
from parts import (AROUSAL_CUES, NATIVE_VALENCE_CUES, QUESTION_CUES, VALENCE_CUES, cue_part, length_tilt,
                   short_lexicon_part, shortness_part)

WEIGHTS = {
    "valence": dict(
        approval=1.03, disapproval=0.63,          # type levels above / below neutral
        index_fr=0.67, index_en=0.60,             # index term, French / English rows
        tilt_fr=0.7761, tilt_en=-0.9667,          # length tilt of the index: gain = index * (1 + tilt * length_tilt)
        cues=0.49, cues_native=0.49, question=1.24,
        short=0.73, short_procedural=0.375,       # short_procedural is set by argument, not by score
        level_fr=0.26, level_uk=0.12, level_procedural=0.23),
    "arousal": dict(
        low=0.30, high=1.52,                      # type levels below / above the base level
        index_fr=1.47, index_en=0.57,
        tilt_fr=-0.1497, tilt_en=0.2807,
        cues_en=0.47, short_en=-0.22,
        level_fr=-0.46, level_uk=0.03, level_procedural=0.0),
}
SCALE = {"valence": (0.48, 0.078), "arousal": (0.516, 0.080)}   # (mean, spread) of the prediction

HEADER = "id,valence_chunks_weighted_mean,arousal_chunks_weighted_mean\n"


def z(x):
    return (x - x.mean()) / x.std()


def compose(features, components, weights=WEIGHTS, scale=SCALE):
    """Return (valence, arousal) for every row. Level weights are in units of the prediction's spread."""
    C, typ, french = components, components["typ"], features.french
    english = ~french
    by_language = lambda fr, en: np.where(french, fr, en)
    tilt = length_tilt(features)

    w = weights["valence"]
    valence = (NEUTRAL_VALENCE + w["approval"] * np.maximum(C["v_typed"], 0) + w["disapproval"] * np.minimum(C["v_typed"], 0)
               + by_language(w["index_fr"], w["index_en"]) * (1 + by_language(w["tilt_fr"], w["tilt_en"]) * tilt) * C["v_index"]
               + w["cues"] * cue_part(features, typ, VALENCE_CUES)
               + w["short_procedural"] * short_lexicon_part(features, typ, procedural=True)
               + w["cues_native"] * cue_part(features, typ, NATIVE_VALENCE_CUES) * french
               + w["question"] * cue_part(features, typ, QUESTION_CUES)
               + w["short"] * short_lexicon_part(features, typ))

    w = weights["arousal"]
    arousal = (BASE_AROUSAL + w["high"] * np.maximum(C["a_typed"], 0) + w["low"] * np.minimum(C["a_typed"], 0)
               + by_language(w["index_fr"], w["index_en"]) * (1 + by_language(w["tilt_fr"], w["tilt_en"]) * tilt) * C["a_index"]
               + w["cues_en"] * cue_part(features, typ, AROUSAL_CUES) * english
               + w["short_en"] * shortness_part(features) * english)

    group = C["group"]
    uk_vs_us = (features.src == 2) * 1.0 - (features.src == 3) * 1.0
    procedural = np.isin(typ, PROCEDURAL_TYPES)
    out = []
    for name, raw in (("valence", valence), ("arousal", arousal)):
        w, (mean, spread) = weights[name], scale[name]
        same_text = (np.bincount(group, weights=raw) / np.bincount(group))[group]   # identical texts, identical values
        levelled = z(same_text) + w["level_fr"] * french + w["level_uk"] * uk_vs_us + w["level_procedural"] * procedural
        out.append(np.clip(mean + spread * z(levelled), 0.0, 1.0))
    return out


def write_submission(path, ids, valence, arousal):
    """Write predictions in the format of y_test_zero.csv."""
    with open(path, "w", newline="") as f:
        f.write(HEADER)
        for i, v, a in zip(ids, valence, arousal):
            f.write(f"{i},{v:.6f},{a:.6f}\n")
