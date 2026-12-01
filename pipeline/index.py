"""The label-free index: utterance types, a valence index, an arousal index and the exclamation-propensity model.

Every turn gets, for each target, a type level and an index term:

  utterance type   rules on the text sort short turns into procedure, questions, approval, disapproval and other
                   exclamations; each type has a level taken from the definitions of valence and arousal
  valence index    token-level rule scorer on the original text (lexicon.py), backed by the provided lexicon columns
  arousal index    valence extremity, capped exclamation marks, capitals, the upper tail of word arousal
  propensity       a ridge model trained on French turns to predict "contains an exclamation mark" from content
                   columns only; it supplies the exclamation term for English turns, whose transcripts have none

`build_components` saves these separately, so that compose.py can weight them.
"""
import os
import re

import numpy as np

from features import Features, read_rows, standardise
from lexicon import Scorer

NEUTRAL_VALENCE = 0.50
BASE_AROUSAL = 0.35

# Utterance type: (valence level, arousal level). None = the index decides.
TYPES = {
    "index": (None, None),
    "floor_giving": (0.50, 0.15),
    "procedural": (0.50, 0.18),
    "procedural_exclaimed": (0.50, 0.30),
    "short_question": (0.50, 0.25),
    "approval": (0.75, 0.55),
    "mild_approval": (0.62, 0.55),
    "disapproval": (0.27, 0.65),
    "short_exclamation": (None, 0.60),
}
TYPE_ID = {name: i for i, name in enumerate(TYPES)}
PROCEDURAL_TYPES = [TYPE_ID[t] for t in ("floor_giving", "procedural", "procedural_exclaimed", "short_question")]

FLOOR = re.compile(r"^(dans la discussion générale, )?la parole est (à|aux|m\.|mme) ")
PROCEDURE = {
    "fr": re.compile(
        r"^(dé)?favorable\b|quel est l'avis|(je mets|je vais mettre|mettre) aux voix|amendement (est |n'est pas )?"
        r"(défendu|rédactionnel|retiré)|^(il|elle) est (également |aussi )?défendue?\b|^défendue?\b|"
        r"\bje (le |la |les )?retire\b|^même avis|la séance est |le scrutin est |personne ne demande|je suis saisi|"
        r"rappel au règlement|est-il maintenu|la discussion générale est close|(veuillez|il faut) conclure"),
    "en": re.compile(
        r"unanimous consent|\bi yield\b|yield back|reserve the balance|absence of a quorum|yeas and nays|"
        r"recorded vote|move to reconsider|motion on the table|amendment (at|to) the desk|offer an amendment|"
        r"i move that the|parliamentary inquiry|how much time|strike the last word|^i object|right to object|"
        r"^order\b|^indicated (dis|as)sent|^i beg to move|point of order|claimed to move the closure|"
        r"second reading what day|^i (thank|call) (the|mr|mrs|ms)\b")}
APPROVAL = re.compile(
    r"très bien|bravo|excellent|exactement|^exact\b|tout à fait|absolument|(il|elle|vous) (a|avez) raison|"
    r"c'est (vrai|juste|exact)|très juste|bien dit|(très )?bonne question|parfait|merci|félicitations|hear, hear")
MILD_APPROVAL = re.compile(
    r"^eh oui|^oui\b|c'est (sûr|clair|évident)|bien sûr|heureusement|justement|évidemment|précisément|"
    r"nous aussi|en effet")
DISAPPROVAL = re.compile(
    r"\bnon\b|\bfaux\b|\bpas\b|\brien\b|\bjamais\b|\bn'|scandal|hont|mensonge|ment(ez|eur)|caricatur|"
    r"ridicule|incroyable|inadmissible|inacceptable|démagog|n'importe quoi|provocation|lamentable|"
    r"absurde|hypocri|cyni|insupportable|grotesque|indécen|arrêtez|taisez|répondez|^shame|\bassez\b")

MAX_WORDS = {"floor_giving": 30, "procedural": 40, "short_question": 15, "exclamation": 8}

US_SPEAKER_PREFIX = re.compile(r"^(Mr|Mrs|Ms|Miss|Dr|The)\.? [^.]{1,45}\. ")   # "Mr. McCOLLUM. " is a label
STAGE_DIRECTION = re.compile(r"\([^)]*\)|\[[^\]]*\]")                           # the reporter's words
SPEAKER_NAME = re.compile(r"\b(m\.|mme|mr\.?|mrs\.?|ms\.?|madame|monsieur)\s+[^\s,.;:!?()]+(\s+[^\s,.;:!?()]+)?")
WORD = re.compile(r"[^\W\d_]{2,}")
WHITESPACE = re.compile(r"\s+")

# Reliability shrinkage: a lexicon mean over n matched words is trusted n / (n + K).
K_COLUMNS = 30.0    # provided lexicon columns, n = all matched words
K_TOKENS = 10.0     # token scorer, n = words outside the neutral band
# Spread of the index term on the type-level scale: on rows the index decides, and inside a typed row's level.
INDEX_SPREAD_VALENCE, INDEX_SPREAD_AROUSAL, SPREAD_WITHIN_TYPE = 0.07, 0.10, 0.03
MAX_EXCLAMATIONS = 4   # perceived arousal saturates with the number of marks


def classify(text, n_words, french, exclaimed):
    """Utterance type of a lower-cased turn."""
    if french and n_words <= MAX_WORDS["floor_giving"] and FLOOR.search(text):
        return "floor_giving"
    if n_words <= MAX_WORDS["procedural"] and PROCEDURE["fr" if french else "en"].search(text):
        return "procedural_exclaimed" if exclaimed else "procedural"
    if n_words <= MAX_WORDS["short_question"] and text.endswith("?"):
        return "short_question"
    if exclaimed and n_words <= MAX_WORDS["exclamation"]:
        for name, pattern in (("approval", APPROVAL), ("disapproval", DISAPPROVAL), ("mild_approval", MILD_APPROVAL)):
            if pattern.search(text):
                return name
        return "short_exclamation"
    return "index"


def scan_texts(csv_path, features, scorer):
    """One pass over the texts. Per row: utterance type, template group, exclamation marks, share of words in
    capitals, and the six outputs of the token scorer. Identical texts (speaker names masked) share a group."""
    n = features.n_rows
    typ = np.zeros(n, dtype=np.int8)
    group = np.zeros(n, dtype=np.int64)
    n_exclamations, capitals, tokens = np.zeros(n), np.zeros(n), np.zeros((n, 6))
    templates = {}
    for i, row in enumerate(read_rows(csv_path)):
        french = bool(features.french[i])
        raw = row[1].strip()
        if features.src[i] == 3:
            raw = US_SPEAKER_PREFIX.sub("", raw, count=1)
        body = STAGE_DIRECTION.sub(" ", raw).strip() or raw
        text = WHITESPACE.sub(" ", body.lower())
        words = WORD.findall(body)
        tokens[i] = scorer.score(text, "fr" if french else "en")
        n_exclamations[i] = body.count("!")
        capitals[i] = sum(w.isupper() for w in words) / len(words) if words else 0.0
        group[i] = templates.setdefault(SPEAKER_NAME.sub(r"\1 <NAME>", text), len(templates))
        typ[i] = TYPE_ID[classify(text, len(text.split()), french, "!" in body)]
    return dict(typ=typ, group=group, n_exclamations=n_exclamations, capitals=capitals, tokens=tokens)


# Columns the propensity model may not see: anything that records punctuation, capitalisation, the native text or
# length. What is left is content, measured on the English translation, so the model transfers to English turns.
FORM_COLUMNS = ("exclam", "punctuation", "question", "ellipsis", "nonascii", "native_", "period_", "comma_",
                "semicolon", "colon_", "dash_", "quotation", "parenthesis", "uppercase", "titlecase",
                "interruption_cue", "numeric_token", "digit")
LENGTH_COLUMNS = ("log_n_characters", "log_n_tokens", "log_n_words", "log_n_sentences", "mean_words_per_sentence",
                  "std_words_per_sentence", "type_token_ratio", "hapax_type_fraction", "nrc_hit_count_log",
                  "mean_word_length", "std_word_length", "median_word_length", "max_word_length")
N_FOLDS = 5


def exclamation_propensity(features, has_exclamation, ridge=30.0, chunk=40000):
    """Self-supervised arousal signal: ridge regression of "this French turn contains '!'" on content columns.

    French rows are scored out-of-fold; English rows by the model fitted on all French rows. The normal equations
    are accumulated in chunks, so the feature matrix never has to fit in memory."""
    X, french, n = features.X, features.french, features.n_rows
    if not french.any():                                         # nothing to learn from: the term is flat
        return np.zeros(n)
    keep = np.array([features.index[c] for c in features.columns
                     if not any(tag in c for tag in FORM_COLUMNS) and c not in LENGTH_COLUMNS])
    p = len(keep) + 1                                            # the last column is the intercept
    chunks = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]

    total, total_sq = np.zeros(len(keep)), np.zeros(len(keep))
    for a, b in chunks:
        block = np.asarray(X[a:b][:, keep], dtype=np.float64)
        total += block.sum(0)
        total_sq += (block * block).sum(0)
    mean = total / n
    sd = np.sqrt(np.maximum(total_sq / n - mean * mean, 1e-12))

    def design(a, b):
        return np.c_[(np.asarray(X[a:b][:, keep], dtype=np.float64) - mean) / sd, np.ones(b - a)]

    fold = np.random.default_rng(0).integers(0, N_FOLDS, n)
    gram, moment = np.zeros((N_FOLDS, p, p)), np.zeros((N_FOLDS, p))
    for a, b in chunks:
        block = design(a, b)
        for k in range(N_FOLDS):
            m = french[a:b] & (fold[a:b] == k)
            gram[k] += block[m].T @ block[m]
            moment[k] += block[m].T @ has_exclamation[a:b][m]
    penalty = ridge * np.eye(p)
    penalty[-1, -1] = 0
    all_french = np.linalg.solve(gram.sum(0) + penalty, moment.sum(0))
    held_out = [np.linalg.solve(gram.sum(0) - gram[k] + penalty, moment.sum(0) - moment[k]) for k in range(N_FOLDS)]

    score = np.zeros(n)
    for a, b in chunks:
        block = design(a, b)
        score[a:b] = block @ all_french
        for k in range(N_FOLDS):
            m = french[a:b] & (fold[a:b] == k)
            score[a:b][m] = block[m] @ held_out[k]
    return score


def auc(score, label):
    """Area under the ROC curve, from ranks."""
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    n_pos = label.sum()
    return (rank[label > 0].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(label) - n_pos))


def valence_index(features, tokens):
    """Two views of a turn's valence, combined 0.7 / 0.3: the token scorer, which sees word order in the original
    language, and the provided lexicon columns. Both are shrunk toward neutral where few words were matched."""
    col = features.col
    z = lambda v: standardise(v, features.french)
    hits = np.exp(col("nrc_hit_count_log")) - 1
    token_view = tokens[:, 0] / np.maximum(tokens[:, 1], 1e-9) * (tokens[:, 2] / (tokens[:, 2] + K_TOKENS))
    v = (z(col("nrc_V_mean")) - 0.5 * z(col("nrc_V_fraction_below_040"))   # negative words count more
         - 0.3 * z(col("ctx_negation_scope_positive_fraction"))            # a negated positive word shifts down
         + 0.2 * z(col("ctx_negation_scope_negative_fraction"))            # a negated negative word shifts up, by less
         + 0.1 * z(col("en_thanks_density")) - 0.1 * z(col("en_confrontation_density")))
    irrealis = 1 - 0.4 * np.clip(col("native_question_sentence_fraction"), 0, 1)   # questions pull toward neutral
    column_view = z(v) * (hits / (hits + K_COLUMNS)) * irrealis
    return 0.7 * z(token_view) + 0.3 * z(column_view)


def arousal_index(features, tokens, n_exclamations, capitals, propensity):
    """Arousal as the intensity of the affective content. The weights rank the drivers by their evidence in the
    literature: valence extremity and exclamation first, then capitals, strong words, negative words; full stops
    and ellipses count against."""
    col, french = features.col, features.french
    z = lambda v: standardise(v, french)
    hits = np.exp(col("nrc_hit_count_log")) - 1
    column_trust = hits / (hits + K_COLUMNS)
    token_trust = tokens[:, 3] / (tokens[:, 3] + K_TOKENS)
    marks = (0.5 * np.minimum(n_exclamations, MAX_EXCLAMATIONS) / MAX_EXCLAMATIONS
             + 0.5 * np.clip(col("native_exclamation_sentence_fraction"), 0, 1))
    exclamation = np.where(french, 0.8 * z(marks) + 0.2 * z(propensity), z(propensity))
    extremity = (0.5 * z(tokens[:, 4] / np.maximum(tokens[:, 3], 1.0)) * token_trust
                 + 0.25 * (z(col("nrc_V_mean_abs_neutral")) + z(col("ctx_lexical_emotional_magnitude_mean")))
                 * column_trust)
    a = (0.35 * extremity + 0.30 * exclamation + 0.15 * z(capitals) + 0.10 * z(tokens[:, 5]) * token_trust
         + 0.10 * z(col("nrc_V_fraction_below_040")) * column_trust
         - 0.10 * z(col("period_density")) - 0.05 * z(col("ellipsis_density")))
    return z(a)


def build_components(csv_path, work, lexicon_dir):
    """Compute and save the components of the prediction for every row of the CSV:

    typ, group          utterance type id and template group
    v_typed, a_typed    type level, as a deviation from the neutral valence / base arousal level
    v_index, a_index    index term, on the same scale"""
    features = Features(work)
    scorer = Scorer(os.path.join(lexicon_dir, "en.txt"), os.path.join(lexicon_dir, "fr.txt"))
    scan = scan_texts(csv_path, features, scorer)
    typ, tokens = scan["typ"], scan["tokens"]
    print(f"  {features.n_rows:,} turns, {scan['group'].max() + 1:,} distinct texts, "
          f"{np.mean(typ != TYPE_ID['index']):.0%} with an utterance type")

    has_exclamation = (scan["n_exclamations"] > 0).astype(np.float64)
    propensity = exclamation_propensity(features, has_exclamation)
    french = features.french
    if 0 < has_exclamation[french].sum() < french.sum():
        print(f"  exclamation propensity: out-of-fold AUC on French turns "
              f"{auc(propensity[french], has_exclamation[french]):.3f}")

    v_level = np.array([NEUTRAL_VALENCE if v is None else v for v, _ in TYPES.values()])[typ]
    a_level = np.array([BASE_AROUSAL if a is None else a for _, a in TYPES.values()])[typ]
    v_free = np.array([v is None for v, _ in TYPES.values()])[typ]
    a_free = np.array([a is None for _, a in TYPES.values()])[typ]

    v_index = valence_index(features, tokens)
    v_index = np.clip((v_index - v_index[v_free].mean()) / v_index[v_free].std(), -3, 3)   # the shrinkage reduced its spread
    a_index = arousal_index(features, tokens, scan["n_exclamations"], scan["capitals"], propensity)

    components = dict(
        typ=typ, group=scan["group"],
        v_typed=v_level - NEUTRAL_VALENCE, v_index=np.where(v_free, INDEX_SPREAD_VALENCE, SPREAD_WITHIN_TYPE) * v_index,
        a_typed=a_level - BASE_AROUSAL, a_index=np.where(a_free, INDEX_SPREAD_AROUSAL, SPREAD_WITHIN_TYPE) * a_index)
    np.savez(os.path.join(work, "components.npz"), **components)
    return components
