"""Token-level valence scorer: a word-norm lexicon plus composition rules, on the original-language text.

Lexicon: NRC VAD v1 (Mohammad 2018), the English file and its French translation file.
Each rule and its constant comes from the literature on lexicon-based sentiment scoring:

  neutral band    words within 0.1 of neutral are not scored (Dodds et al. 2011)
  negativity      negative deviations count 1.5 times (Taboada et al. 2011)
  negation        a negator up to 3 tokens before shifts a positive word down by 0.46, a negative word up by 0.40;
                  negation shifts, it does not flip (Kiritchenko and Mohammad 2016)
  irrealis        questions, modals and conditionals damp the sentence to 0.6 (Taboada et al. 2011)
  modifiers       an intensifier before the word scales it by 1.3, a downtoner by 0.7 (Kiritchenko and Mohammad 2016)
  contrast        words before "but" weigh 0.5, words after it 1.5 (Hutto and Gilbert 2014)
  repetition      the nth occurrence of a word weighs 1/n (Taboada et al. 2011)
"""
import re

import numpy as np

NEUTRAL = 0.5
NEUTRAL_BAND = 0.1
NEGATIVITY = 1.5
NEGATION_SCOPE = 3
NEGATED_POSITIVE_SHIFT, NEGATED_NEGATIVE_SHIFT = 0.46, 0.40
IRREALIS = 0.6
INTENSIFIED, DOWNTONED = 1.3, 0.7
BEFORE_BUT, AFTER_BUT = 0.5, 1.5

TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SENTENCE = re.compile(r"[^.!?…]+[.!?…]*")
APOSTROPHE = re.compile(r"['’]")
FR_CONDITIONAL = ("rait", "raient", "rions", "riez")

NEGATORS = {
    "en": {"not", "no", "never", "neither", "nor", "without", "cannot", "nobody", "nothing", "none"},
    "fr": {"ne", "n", "pas", "jamais", "rien", "aucun", "aucune", "sans", "ni", "non", "guère", "nullement"}}
INTENSIFIERS = {
    "en": {"very", "extremely", "absolutely", "completely", "totally", "deeply", "highly", "really", "utterly",
           "entirely", "particularly", "incredibly", "strongly", "so", "most"},
    "fr": {"très", "extrêmement", "absolument", "totalement", "complètement", "profondément", "vraiment",
           "particulièrement", "tellement", "fort", "trop", "parfaitement", "bien"}}
DOWNTONERS = {
    "en": {"slightly", "somewhat", "rather", "fairly", "barely", "hardly", "partly"},
    "fr": {"peu", "légèrement", "assez", "plutôt", "presque", "quelque"}}
IRREALIS_MARKERS = {
    "en": {"if", "would", "could", "should", "might", "may", "perhaps", "maybe", "unless", "whether"},
    "fr": {"si", "peut-être", "pourrait", "pourraient", "devrait", "devraient", "faudrait", "serait", "seraient",
           "aurait", "auraient", "pourrions", "devrions"}}
CONTRAST = {"en": {"but", "however"}, "fr": {"mais", "cependant", "pourtant", "toutefois"}}

# Function words that collide with lexicon entries, and forms of address, which carry no affect in a chamber.
SKIPPED = {
    "en": {"friend", "friends", "honourable", "hon", "gentleman", "gentlemen", "lady", "right", "speaker",
           "president", "minister", "chairman", "senator", "secretary", "madam", "sir", "lord", "lords", "member",
           "members", "house", "learned", "gentlewoman", "chair", "will", "may", "might", "like", "well", "kind",
           "mean", "just", "yield"},
    "fr": {"président", "présidente", "ministre", "monsieur", "madame", "collègue", "collègues", "cher", "chers",
           "chère", "chères", "rapporteur", "rapporteure", "secrétaire", "garde", "sceaux", "parole", "est", "été",
           "son", "sommes", "a", "la", "avoir", "être", "suis", "as", "ai", "tu", "on", "or", "car", "mes", "ses",
           "tes", "bien", "tout", "plus", "moins", "général", "générale", "délégué", "déléguée", "avis", "voix"}}

# The lexicon holds dictionary forms only. (suffix, replacement) pairs, tried in order, recover inflected forms.
SUFFIXES = {
    "fr": [("euses", "eux"), ("euse", "eux"), ("ives", "if"), ("ive", "if"), ("elles", "el"), ("elle", "el"),
           ("aux", "al"), ("ées", "é"), ("ée", "é"), ("és", "é"), ("es", ""), ("s", ""), ("x", ""), ("e", ""),
           ("ons", "er"), ("ez", "er"), ("ent", "er"), ("aient", "er"), ("ait", "er"), ("ant", "er"), ("é", "er"),
           ("ées", "er"), ("ée", "er"), ("és", "er"), ("e", "er"), ("es", "er"), ("issent", "ir"), ("it", "ir")],
    "en": [("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("ly", "")]}
MIN_LENGTH_FOR_SUFFIX = 5


def _read_tsv(path, n_fields):
    """Yield the tab-separated lines of a lexicon file that have exactly `n_fields` fields."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) == n_fields:
                yield fields


def load_lexicon(en_path, fr_path):
    """Read NRC VAD into {"en": {word: (valence, arousal)}, "fr": {...}}; multi-word entries are left out.

    English lines are (word, valence, arousal, dominance); French lines carry the translation as a fifth field.
    Several English words can share one French translation: their norms are averaged."""
    english, french = {}, {}
    for word, valence, arousal, _ in _read_tsv(en_path, 4):
        if " " not in word:
            try:
                english[word.lower()] = (float(valence), float(arousal))
            except ValueError:          # the header line
                pass
    for _, valence, arousal, _, word in _read_tsv(fr_path, 5):
        if word and " " not in word:
            try:
                french.setdefault(word.lower(), []).append((float(valence), float(arousal)))
            except ValueError:
                pass
    return {"en": english, "fr": {w: tuple(np.mean(norms, axis=0)) for w, norms in french.items()}}


class Scorer:
    """Scores a turn's valence word by word, applying the composition rules of the module docstring."""

    def __init__(self, en_path, fr_path):
        self.lexicon = load_lexicon(en_path, fr_path)
        self._memo = {"en": {}, "fr": {}}

    def lookup(self, word, lang):
        """(valence, arousal) of a word, trying suffix stripping when the form itself is not listed; else None."""
        memo = self._memo[lang]
        if word not in memo:
            lexicon, hit = self.lexicon[lang], None
            if word not in SKIPPED[lang]:
                hit = lexicon.get(word)
                if hit is None and len(word) >= MIN_LENGTH_FOR_SUFFIX:
                    for suffix, replacement in SUFFIXES[lang]:
                        stem = word[:len(word) - len(suffix)] + replacement
                        if word.endswith(suffix) and stem in lexicon:
                            hit = lexicon[stem]
                            break
            memo[word] = hit
        return memo[word]

    def score(self, text, lang):
        """Score a lower-cased text. Returns six numbers:

        deviation sum   weighted sum of the scored words' valence deviations from neutral
        weight sum      the weights of those words (deviation sum / weight sum = the turn's valence deviation)
        scored words    lexicon words outside the neutral band
        hits            all lexicon words
        extremity sum   sum over hits of |valence - neutral| * 2
        arousal tail    90th percentile of the hits' arousal norms (neutral when there is no hit)"""
        deviation_sum = weight_sum = extremity_sum = 0.0
        n_scored = n_hits = 0
        occurrences, arousals = {}, []
        for sentence in SENTENCE.findall(text):
            tokens = []
            for token in TOKEN.findall(sentence):
                tokens.extend(APOSTROPHE.split(token) if lang == "fr" else [token])
            irrealis = sentence.rstrip().endswith("?") or any(
                t in IRREALIS_MARKERS[lang] or (lang == "fr" and len(t) > 6 and t.endswith(FR_CONDITIONAL))
                for t in tokens)
            damping = IRREALIS if irrealis else 1.0
            but_at = max((i for i, t in enumerate(tokens) if t in CONTRAST[lang]), default=-1)
            last_negator = -9
            for i, token in enumerate(tokens):
                if token in NEGATORS[lang] or (lang == "en" and token.endswith(("n't", "n’t"))):
                    last_negator = i
                    continue
                hit = self.lookup(token, lang)
                if hit is None:
                    continue
                valence, arousal = hit
                n_hits += 1
                arousals.append(arousal)
                extremity_sum += abs(valence - NEUTRAL) * 2
                if abs(valence - NEUTRAL) < NEUTRAL_BAND:
                    continue
                if i - last_negator <= NEGATION_SCOPE:
                    valence = (max(0.0, valence - NEGATED_POSITIVE_SHIFT) if valence > NEUTRAL
                               else min(1.0, valence + NEGATED_NEGATIVE_SHIFT))
                deviation = valence - NEUTRAL
                if deviation < 0:
                    deviation *= NEGATIVITY
                deviation *= damping
                if i and tokens[i - 1] in INTENSIFIERS[lang]:
                    deviation *= INTENSIFIED
                elif i and tokens[i - 1] in DOWNTONERS[lang]:
                    deviation *= DOWNTONED
                occurrences[token] = occurrences.get(token, 0) + 1
                weight = (1.0 / occurrences[token]) * (1.0 if but_at < 0 else BEFORE_BUT if i < but_at else AFTER_BUT)
                deviation_sum += weight * deviation
                weight_sum += weight
                n_scored += 1
        arousal_tail = float(np.quantile(arousals, 0.9)) if arousals else NEUTRAL
        return deviation_sum, weight_sum, n_scored, n_hits, extremity_sum, arousal_tail
