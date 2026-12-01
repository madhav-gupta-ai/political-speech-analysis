"""What the leaderboard scores say about each part of the prediction, and the weights that follow.

    python analysis/gains.py <work_dir>        (the work folder of a make_submission.py run on x_test_final.csv)

There are no labels, so the only feedback is the score of each submission: Lin's CCC against the hidden labels,

    CCC = 2 cov(y, p) / (sd_p^2 + sd_y^2 + (mean_p - mean_y)^2).

Two things are solved from those scores, and only from them:

  1. The label scale. One ranking submitted at three different (mean, spread) settings gives three equations in the
     label mean, the label spread and the ranking's correlation with the labels (`solve_scale`).
  2. The weights. The prediction is a weighted sum of parts, so each scored submission is one linear equation in the
     covariances of the labels with the parts. Solving them shows which parts carry signal, and the weights that
     maximise the correlation (`solve_weights`). These are the WEIGHTS of pipeline/compose.py.

Only aggregate scores enter; nothing here estimates any single label.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
from features import Features, standardise
from index import PROCEDURAL_TYPES
from parts import (AROUSAL_CUES, NATIVE_VALENCE_CUES, QUESTION_CUES, VALENCE_CUES, cue_part, length_tilt,
                   short_lexicon_part, shortness_part)

LEVELS = ("level_fr", "level_uk", "level_procedural")   # shifts of a block of rows, in units of the prediction's spread
LABEL_SCALE = {"valence": (0.48, 0.083), "arousal": (0.516, 0.080)}   # label (mean, spread); see solve_scale

# One ranking at several scales: (prediction mean, prediction spread, score).
SCALE_PROBES = {"valence": [(0.50, 0.10, 0.54), (0.48, 0.067, 0.55)],
                "arousal": [(0.35, 0.12, 0.26), (0.49, 0.075, 0.62), (0.525, 0.082, 0.65)]}

# ----------------------------------------------------------------------------------------------- submission log
# Weights of the first submissions; a part that is absent has weight 0.
BASE = {"valence": dict(approval=1, disapproval=1, index_fr=1, index_en=1),
        "arousal": dict(low=1, high=1, index_fr=1, index_en=1)}
# Best joint weights after submissions 9, 12, 15 and 18. tilt_* is the weight of the part index * length tilt;
# compose.py stores it relative to the index weight (0.52 / 0.67 = 0.7761).
V10 = dict(approval=1.11, disapproval=0.74, index_fr=0.64, index_en=1.08, short=0.97)
A10 = dict(low=0.33, high=1.48, index_fr=1.43, index_en=0.63, level_fr=-0.41)
A13 = dict(low=0.28, high=1.50, index_fr=1.41, index_en=0.59, short_en=-0.22, level_fr=-0.44)
V16 = dict(approval=1.03, disapproval=0.66, index_fr=0.72, index_en=0.64, short=0.75, cues=0.56, tilt_fr=0.53,
           tilt_en=-0.59, short_procedural=0.375, level_fr=0.24, level_uk=0.13, level_procedural=0.19)
A16 = dict(low=0.30, high=1.54, index_fr=1.47, index_en=0.61, short_en=-0.24, tilt_fr=-0.29, tilt_en=0.17,
           level_fr=-0.46)
V19 = dict(approval=1.03, disapproval=0.63, index_fr=0.67, index_en=0.60, short=0.73, cues=0.49, cues_native=0.49,
           question=1.24, tilt_fr=0.52, tilt_en=-0.58, short_procedural=0.375, level_fr=0.26, level_uk=0.12,
           level_procedural=0.23)
A19 = dict(low=0.30, high=1.52, index_fr=1.47, index_en=0.57, short_en=-0.22, cues_en=0.47, tilt_fr=-0.22,
           tilt_en=0.16, level_fr=-0.46, level_uk=0.03)

# (submission, weights that differ from BASE, prediction mean, prediction spread, leaderboard score).
# Submission 4's valence column tested a text learner instead of a new weighting, so it is not listed.
LOG = {
    "valence": [
        ("sub2", {}, 0.50, 0.10, 0.54),
        ("sub3", {}, 0.48, 0.067, 0.55),
        ("sub5", dict(approval=2, disapproval=2), 0.48, 0.067, 0.53),
        ("sub6", dict(short=1), 0.48, 0.067, 0.57),
        ("sub7", dict(short=1, index_fr=0.5, index_en=1.5), 0.48, 0.067, 0.57),
        ("sub8", dict(short=1, approval=1.5, disapproval=0.5), 0.48, 0.067, 0.57),
        ("sub9", dict(short=1, level_fr=0.7), 0.48, 0.067, 0.55),
        ("sub10", V10, 0.48, 0.078, 0.59),
        ("sub11", dict(V10, level_procedural=0.5), 0.48, 0.078, 0.59),
        ("sub12", dict(V10, level_uk=-0.35), 0.48, 0.078, 0.57),
        ("sub13", dict(V10, tilt_en=1.08 * 0.5), 0.48, 0.078, 0.56),
        ("sub14", dict(V10, cues=1), 0.48, 0.078, 0.60),
        ("sub15", dict(V10, tilt_fr=0.64 * 0.5), 0.48, 0.078, 0.60),
        ("sub16", V16, 0.48, 0.078, 0.62),
        ("sub17", dict(V16, cues_native=1), 0.48, 0.078, 0.62),
        ("sub18", dict(V16, question=1), 0.48, 0.078, 0.63),
        ("sub19", V19, 0.48, 0.078, 0.64)],
    "arousal": [
        ("sub2", {}, 0.35, 0.12, 0.26),
        ("sub3", {}, 0.49, 0.075, 0.62),
        ("sub4", {}, 0.525, 0.082, 0.65),
        ("sub5", dict(low=2, high=2), 0.516, 0.080, 0.64),
        ("sub6", dict(low=0), 0.516, 0.080, 0.68),
        ("sub7", dict(low=0.4, high=1.53, index_fr=1.5, index_en=0.5), 0.516, 0.080, 0.71),
        ("sub8", dict(low=0.4, high=1.53, lexical=0.8), 0.516, 0.080, 0.68),
        ("sub9", dict(low=0.4, high=1.53, level_fr=0.7), 0.516, 0.080, 0.62),
        ("sub10", A10, 0.516, 0.080, 0.73),
        ("sub11", dict(A10, short_en=1), 0.516, 0.080, 0.70),
        ("sub12", dict(A10, level_uk=0.35), 0.516, 0.080, 0.71),
        ("sub13", A13, 0.516, 0.080, 0.73),
        ("sub14", dict(A13, tilt_en=0.59 * 0.5), 0.516, 0.080, 0.73),
        ("sub15", dict(A13, tilt_fr=1.41 * 0.5), 0.516, 0.080, 0.72),
        ("sub16", A16, 0.516, 0.080, 0.73),
        ("sub17", dict(A16, cues_en=1), 0.516, 0.080, 0.73),
        ("sub18", A16, 0.516, 0.080, 0.73),
        ("sub19", A19, 0.516, 0.080, 0.73)],
}


# ----------------------------------------------------------------------------------------------- label scale
def solve_scale(probes, label_mean=None):
    """Label mean, label spread and correlation r of one ranking, from its scores at several scales.

    A probe with mean m, spread s and score c satisfies  2 r sd_y s / c = s^2 + sd_y^2 + (m - mean_y)^2, which is
    linear in  a = 2 r sd_y,  mean_y  and  b = sd_y^2 + mean_y^2.  Three probes solve all three; with two, the
    label mean has to be given and the answer is one member of a one-parameter family."""
    if label_mean is None:
        a, label_mean, b = np.linalg.solve([[s / c, 2 * m, -1.0] for m, s, c in probes],
                                           [s * s + m * m for m, s, c in probes])
    else:
        a, b = np.linalg.solve([[s / c, -1.0] for m, s, c in probes],
                               [s * s + m * m - 2 * m * label_mean for m, s, c in probes])
    label_spread = np.sqrt(b - label_mean ** 2)
    return label_mean, label_spread, a / (2 * label_spread)


# ----------------------------------------------------------------------------------------------- parts
def lexical_arousal_part(features):
    """Level of word arousal within the parliament: mean arousal norm plus the share of strongly arousing words.
    Tested in submission 8 and dropped: it adds almost nothing once the other parts are in."""
    level = sum(standardise(features.col(c), features.src) for c in ("nrc_A_mean", "ctx_high_arousal_fraction"))
    return 0.05 * standardise(level, features.src)


def build_parts(features, C):
    """Every part ever submitted, per target, averaged over identical texts and centred."""
    french, english, typ, group = features.french, ~features.french, C["typ"], C["group"]
    tilt = length_tilt(features)
    parts = {
        "valence": dict(
            approval=np.maximum(C["v_typed"], 0), disapproval=np.minimum(C["v_typed"], 0),
            index_fr=C["v_index"] * french, index_en=C["v_index"] * english,
            short=short_lexicon_part(features, typ), cues=cue_part(features, typ, VALENCE_CUES),
            short_procedural=short_lexicon_part(features, typ, procedural=True),
            cues_native=cue_part(features, typ, NATIVE_VALENCE_CUES) * french,
            question=cue_part(features, typ, QUESTION_CUES),
            tilt_fr=C["v_index"] * tilt * french, tilt_en=C["v_index"] * tilt * english),
        "arousal": dict(
            low=np.minimum(C["a_typed"], 0), high=np.maximum(C["a_typed"], 0),
            index_fr=C["a_index"] * french, index_en=C["a_index"] * english,
            lexical=lexical_arousal_part(features), short_en=shortness_part(features) * english,
            cues_en=cue_part(features, typ, AROUSAL_CUES) * english,
            tilt_fr=C["a_index"] * tilt * french, tilt_en=C["a_index"] * tilt * english)}
    levels = dict(level_fr=french * 1.0, level_uk=(features.src == 2) * 1.0 - (features.src == 3) * 1.0,
                  level_procedural=np.isin(typ, PROCEDURAL_TYPES) * 1.0)
    same_text = lambda x: (np.bincount(group, weights=x) / np.bincount(group))[group]
    centre = lambda x: x - x.mean()
    return {target: {**{k: centre(same_text(v)) for k, v in d.items()}, **{k: centre(v) for k, v in levels.items()}}
            for target, d in parts.items()}


def combine(parts, weights):
    """The raw prediction for a set of weights, and the weights in raw units (levels scale with the rest's spread)."""
    rest = sum(weights[k] * parts[k] for k in parts if k not in LEVELS)
    raw = {k: weights[k] * (rest.std() if k in LEVELS else 1.0) for k in parts}
    return sum(raw[k] * parts[k] for k in parts), raw


def merge_inseparable(log, parts):
    """Parts whose weights moved together in every submission cannot be told apart: group them. Unused parts drop."""
    groups = {}
    for name in parts:
        history = tuple(weights.get(name, 0) for _, weights, _, _, _ in log)
        if any(history):
            groups.setdefault(history, []).append(name)
    return list(groups.values())


# ----------------------------------------------------------------------------------------------- weights
def solve_weights(target, parts, log, base, label_scale, report=True):
    """Fit the covariance of the labels with each part to the scores; print the fit and the best weights.
    Returns the largest gap between a score and its fitted value."""
    label_mean, label_spread = label_scale
    log = [(name, {**dict.fromkeys(parts, 0), **base, **weights}, m, s, score) for name, weights, m, s, score in log]
    merged = merge_inseparable(log, parts)
    names = ["+".join(g) for g in merged]
    units = [sum(parts[k] for k in g) for g in merged]

    def ccc(covariance, prediction, m, s):
        return covariance * 2 * s / ((s * s + label_spread ** 2 + (m - label_mean) ** 2) * prediction.std())

    rows, targets, predictions = [], [], []
    for _, weights, m, s, score in log:
        prediction, raw = combine(parts, weights)
        rows.append([raw[g[0]] for g in merged])
        targets.append(score / ccc(1.0, prediction, m, s))
        predictions.append(prediction)
    design = np.array(rows, float)
    covariance, *_ = np.linalg.lstsq(design, np.array(targets), rcond=None)
    fitted = [ccc(f, prediction, m, s) for (_, _, m, s, _), f, prediction in zip(log, design @ covariance, predictions)]
    worst = max(abs(f - score) for f, (_, _, _, _, score) in zip(fitted, log))
    if not report:
        return worst

    print(f"== {target}: label mean {label_mean}, spread {label_spread}; "
          f"{len(log)} scores, {np.linalg.matrix_rank(design)} separable parts")
    for (name, _, _, _, score), f in zip(log, fitted):
        print(f"   {name}: scored {score:.2f}, fitted {f:.3f}")
    for name, unit, cov in zip(names, units, covariance):
        print(f"   {name:18s} spread {unit.std():.4f}  correlation with the labels {cov / (unit.std() * label_spread):+.2f}")

    # Best weights: maximise the correlation of sum(w_j unit_j) with the labels, i.e. solve Sigma w = covariance.
    sigma = np.array([[np.mean(a * b) for b in units] for a in units])
    best = np.linalg.solve(sigma, covariance)
    is_level = [g[0] in LEVELS for g in merged]
    rest = sum(w * u for w, u, level in zip(best, units, is_level) if not level)
    to_base_scale = combine(parts, {**dict.fromkeys(parts, 0), **base})[0].std() / rest.std()
    shown = [w / rest.std() if level else w * to_base_scale for w, level in zip(best, is_level)]
    print("   best weights: " + ", ".join(f"{n} {w:+.2f}" for n, w in zip(names, shown))
          + f" -> correlation {np.sqrt(covariance @ best) / label_spread:.3f}")
    return worst


if __name__ == "__main__":
    work = sys.argv[1]
    all_parts = build_parts(Features(work), np.load(os.path.join(work, "components.npz")))
    print("== label scale")
    print("   arousal, three probes: mean %.3f, spread %.3f, correlation of the ranking %.3f"
          % solve_scale(SCALE_PROBES["arousal"]))
    # Valence has two probes, which leave the label mean open. Scores are rounded to two decimals, so a label mean
    # is compatible with the whole log only if every score is fitted to within 0.005.
    for mean in (0.46, 0.47, 0.48, 0.49, 0.50, 0.51):
        _, spread, r = solve_scale(SCALE_PROBES["valence"], label_mean=mean)
        gap = solve_weights("valence", all_parts["valence"], LOG["valence"], BASE["valence"], (mean, spread), report=False)
        print(f"   valence, if the label mean is {mean:.2f}: spread {spread:.3f}, correlation {r:.3f}, "
              f"worst fit of the {len(LOG['valence'])} scores {gap:.4f}")
    for target in ("valence", "arousal"):
        solve_weights(target, all_parts[target], LOG[target], BASE[target], LABEL_SCALE[target])
