"""Further parts of the prediction, each a small correction to the index built from the provided columns.

Every part encodes one hypothesis about how valence or arousal shows in text. Its weight in compose.py was set from
the leaderboard score of a submission that added that part alone.
"""
import numpy as np

from features import standardise
from index import TYPE_ID

SHORT_SLOPE, SHORT_NEUTRAL, SHORT_CAP = 0.7, 0.55, 0.30   # 0.55 = mean lexicon valence of long, mixed turns
SHORT_MAX_WORDS = 6               # untyped turns; short exclamations are short by type
SHORT_PROCEDURAL_MAX_WORDS = 3    # "Défavorable."
CUE_SPREAD = 0.03                 # spread of a cue part on the type-level scale, at weight 1
SHORTNESS_SPREAD = 0.05

# (column, sign) lists. Columns starting with en_ are measured on the English translation and exist for every row.
VALENCE_CUES = (("en_thanks_density", 1), ("en_positive_frame_density", 1), ("en_negative_frame_density", -1),
                ("en_confrontation_density", -1), ("en_negation_density", -1))
NATIVE_VALENCE_CUES = (("native_positive_frame_density", 1), ("native_negative_frame_density", -1),
                       ("native_negations_density", -1))
QUESTION_CUES = (("question_density", -1),)
AROUSAL_CUES = (("en_confrontation_density", 1), ("en_negation_density", 1), ("question_density", 1),
                ("en_pronoun_you_density", 1), ("en_emphasis_density", 1), ("en_intensifier_density", 1))


def short_lexicon_part(features, typ, procedural=False):
    """Valence of very short turns, taken from their lexicon value at full strength.

    Word norms are ratings of single words read alone, so for a turn of one or two words the norm is the natural
    estimate, while the index shrinks it to neutral ("C'est nul !", "Thank you."). Applies to short exclamations and
    to untyped turns of up to SHORT_MAX_WORDS words; with procedural=True, to procedural turns of up to
    SHORT_PROCEDURAL_MAX_WORDS words instead. The cap keeps a single word from deciding."""
    n_words = np.round(features.words())
    has_hit = np.round(np.expm1(features.col("nrc_hit_count_log"))) >= 1
    if procedural:
        eligible = np.isin(typ, [TYPE_ID["procedural"], TYPE_ID["procedural_exclaimed"]]) & (n_words <= SHORT_PROCEDURAL_MAX_WORDS)
    else:
        eligible = (typ == TYPE_ID["short_exclamation"]) | ((typ == TYPE_ID["index"]) & (n_words <= SHORT_MAX_WORDS))
    value = np.clip(SHORT_SLOPE * (features.col("nrc_V_mean") - SHORT_NEUTRAL), -SHORT_CAP, SHORT_CAP)
    return np.where(has_hit & eligible, value, 0.0)


def cue_part(features, typ, cues):
    """Signed sum of cue densities on untyped turns. Each cue, and their sum, is standardised within its parliament."""
    total = sum(sign * standardise(features.col(name), features.src) for name, sign in cues)
    return np.where(typ == TYPE_ID["index"], CUE_SPREAD * standardise(total, features.src), 0.0)


def length_tilt(features):
    """+1 for turns of 10 words or fewer, 0 at 40 words, -1 at 160 words or more, linear in log words.

    index * tilt moves the index's spread between short and long turns."""
    n_words = np.maximum(features.words(), 1.0)
    return np.clip((np.log(40.0) - np.log(n_words)) / np.log(4.0), -1.0, 1.0)


def shortness_part(features):
    """Positive for turns shorter than is usual in their chamber."""
    return SHORTNESS_SPREAD * standardise(-features.col("log_n_words"), features.src)
