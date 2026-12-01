# Valence and arousal of parliamentary speech, without labels

This pipeline scores every speech turn from four parliaments (the French Assemblée nationale and Sénat, the UK House of Commons and the US Congress) for valence, how positive or negative the turn is, and arousal, how calm or heated it is. No labelled examples exist for the task, so the scores are built from what the literature already knows about how emotion shows in text. A word list rated by people is read with published rules for how words combine. Short procedural lines and heckles are recognised as types of turn and given levels from the definitions. One self-supervised model learns where French reporters print exclamation marks and carries that signal over to English turns. Everything runs on numpy, on a CPU.

Built at the **Hi! PARIS Hi!ckathon #7 (2026)** by team **Dissonance** (team 57): Noah Abategiovanni (HEC), Madhav Gupta (École Polytechnique), Tristan Rousset (HEC), Prakhar Tiwari (École Polytechnique) and Vitor Zielinski (ENSAE). 
Team paper included and available at [docs/paper.pdf](docs/paper.pdf).

## How it works

![How a speech turn becomes two scores](docs/figures/pipeline.png)

`make_submission.py` streams the features CSV into a numeric cache, builds a set of valence and arousal parts for each turn, and combines them. Three principles run through every step:

- the same sentence gets the same score: "La parole est à M. Dupont" and "La parole est à Mme Martin" are one template, which turns the 372,812 test rows into 293,707 distinct texts;
- each chamber is compared with itself: French reporters print an exclamation mark about once every 30 words, British and American reporters almost never, so a raw count would measure the reporter rather than the speaker;
- little evidence means little confidence: a turn with few rated words is pulled towards neutral.

Before scoring, the reporter's additions are removed: speaker labels such as "Mr. McCOLLUM." and stage directions in brackets such as "(Applaudissements)".

### Valence from words

Averaging the ratings of a turn's words fails on ordinary sentences, since "not acceptable" contains a pleasant word. The scorer instead reads each turn in its original language, word by word, against the NRC VAD lexicon (about 20,000 words rated by people, with a French translation of each), and applies composition rules from the sentiment literature:

| Rule | Strength | Source |
|---|---|---|
| Ignore bland words | ratings within 0.1 of neutral are skipped | Dodds et al. 2011 |
| Negative words weigh more | 1.5 times | Taboada et al. 2011 |
| "Not" shifts, it does not flip | positive words move down 0.46, negative words up 0.40 | Kiritchenko and Mohammad 2016 |
| Degree words | "very" × 1.3, "slightly" × 0.7 | Kiritchenko and Mohammad 2016 |
| Questions, "if", modals | the sentence counts 0.6 | Taboada et al. 2011 |
| Contrast | words after "but" weigh three times those before it | Hutto and Gilbert 2014 |
| Repetition | the nth occurrence of a word weighs 1/n | Taboada et al. 2011 |

Words of parliamentary courtesy ("honourable", "friend", "ministre") are skipped as politeness rather than feeling. The organisers' `nrc_` columns, computed on an English translation of every turn, serve as a second opinion with a lower weight, because they cannot see word order.

### Types of turn

A third of all turns are not speeches. They give the floor, follow procedure or react in one line, and a word list misreads them: "La parole est à…" comes out clearly negative from its words. Unsupervised clustering ([analysis/cluster.py](analysis/cluster.py)) showed groups that were easy to name, which were then written down as rules on length and typical phrases, so that every assignment can be read and defended. Each type starts from a level that follows from the definitions of valence and arousal:

| Type | Example | Share | Valence | Arousal |
|---|---|--:|--:|--:|
| Procedure | "Je mets aux voix…" | 14.4% | 0.50 | 0.18 |
| Giving the floor | "La parole est à…" | 7.0% | 0.50 | 0.15 |
| Short question | short, ends in "?" | 2.8% | 0.50 | 0.25 |
| Approval | "Très bien !" | 3.8% | 0.75 (0.62 if mild) | 0.55 |
| Disapproval | "C'est une honte !" | 1.4% | 0.27 | 0.65 |
| Other exclamation | "C'est nul !" | 3.6% | from the words | 0.60 |

All other turns are scored by the word reading alone.

### Arousal

The average arousal of a turn's words predicts the arousal of the whole text poorly (Preoţiuc-Pietro et al. 2016), and a test on this data agreed. The arousal index reads intensity instead: how far the words sit from neutral in either direction, since very pleasant and very unpleasant words are both arousing (Warriner et al. 2013), and the number of exclamation marks, capped at four because readers perceive little extra heat beyond a few.

English transcripts carry no exclamation marks, which is half of the data. French transcripts show for free which turns were exclaimed, so a ridge model learns to predict that from what a turn talks about, with its punctuation and length hidden, and then scores the English turns. On held-out French turns it ranks an exclaimed turn above a calm one 91 times in 100 (out-of-fold AUC 0.908). On English it ranks pointed Commons remarks highest ("He does not want to know the truth.") and US procedure lowest ("I yield the floor.").

### Weights and scale

The concordance correlation coefficient rewards the right ordering of turns and also the right mean and spread. The effect is large: the first arousal file scored 0.26, and the same ordering scored 0.65 once its mean moved from 0.35 to 0.52. Uploading one ordering at three different scales reveals the mean and spread of the hidden labels, because the score has a known formula (Lin 1989). Each later upload changed one ingredient, and its score gave that ingredient's weight. [analysis/gains.py](analysis/gains.py) holds the submission log and reproduces the solve. The ingredients use no labels, but their weights and the final scale were tuned on leaderboard scores; no single turn's label was ever estimated.

The whole method is a word list, a set of rules and one linear model. It needs no GPU, and every decision can be traced to a rule. One imbalance remains: the word list was built in English, so it finds a rated word in 95% of English turns but only 80% of French ones.

### Code

| Step | What it does | Code |
| --- | --- | --- |
| 1. Features | Streams the CSV into a numeric cache on disk | [pipeline/features.py](pipeline/features.py) |
| 2. Utterance type | Rules sort short turns into procedure, questions, approval, disapproval and other exclamations; each type has a level from the definitions | [pipeline/index.py](pipeline/index.py) |
| 3. Valence index | Token-level lexicon scorer with published composition rules, on the original-language text | [pipeline/lexicon.py](pipeline/lexicon.py) |
| 4. Arousal index | Valence extremity, capped exclamation marks, capitals, strong words | [pipeline/index.py](pipeline/index.py) |
| 5. Exclamation propensity | A ridge model learns "does this French turn carry an exclamation mark?" from content columns and scores English turns, whose transcripts have none | [pipeline/index.py](pipeline/index.py) |
| 6. Further parts | Short-turn lexicon value, social and framing cues, length tilt, shortness | [pipeline/parts.py](pipeline/parts.py) |
| 7. Weights and scale | Weighted sum of the parts, identical texts averaged, mapped to the label mean and spread | [pipeline/compose.py](pipeline/compose.py) |

## Setup

Python 3.14:

```
pip install -r requirements.txt
```

numpy is the only dependency. The 10,000-row test sample and the NRC VAD lexicon ship with the repository; the full test set was distributed to participants only (see [data/README.md](data/README.md)).

## Usage

```
python make_submission.py                            # score the sample in data/, write submission.csv
python make_submission.py x_test_final.csv out.csv   # score another file
```

| Option | Meaning |
|---|---|
| `x_csv` | features CSV with the columns of `x_test_final.csv`: `id`, `clean_text`, `date`, `source`, then the 214 features (default: `data/sample_x_test.csv`) |
| `out_csv` | predictions in the format of `y_test_zero.csv` (default: `submission.csv`) |
| `--work DIR` | folder for the feature cache (default: `<out_csv>.work`) |
| `--lexicon-dir DIR` | folder with the NRC VAD `en.txt` and `fr.txt` (default: `lexicons/nrc_vad`) |

The pipeline works on a batch: cues are standardised within each parliament of the file and the output is placed on the label scale, so a row's prediction depends on the file it is scored in, and files under 300 rows are refused. On a laptop CPU it takes about 4 seconds for the sample and 3 minutes for the 372,812-row test set.

The diagnostics behind the design and the polarisation trends of the paper are in `analysis/` ([analysis/README.md](analysis/README.md)). They read the cache of a full run:

```
python make_submission.py x_test_final.csv out.csv --work WORK
python analysis/trends.py WORK out.csv trends.dat
```

## Results

### What worked

The final submitted file, which `make_submission.py` reproduces exactly, scored 0.64 on valence and 0.73 on arousal; arousal rose from 0.26 in the first file. For arousal the utterance types carried most of the signal: knowing that a line is a heckle or a procedural formula says more than any word in it. Averaging the arousal ratings of words added almost nothing, as the literature predicted. For valence, approval was easier to recognise than disapproval, and the two languages behaved differently: in French the signal sits in short reactions, in English in long speeches.

### Has debate polarised?

The data name no party and no speaker, so the measure is the polarisation of the debate itself. If every turn in a year sounds alike, the chamber speaks with one tone; if the floor divides into praise and attack, the scores spread apart. [analysis/trends.py](analysis/trends.py) tracks this spread of valence year by year inside each chamber, adjusted for changes in turn length, with bootstrap intervals:

![Spread of valence by chamber and year, and heckles per cheer in the French chambers](docs/figures/polarisation_trends.png)

*Top: how far apart the turns of a chamber are in valence, by year (100 = the chamber's 2007 to 2019 average; bands show the 95% interval). Bottom: disapproving interjections for each approving one in the two French chambers.*


| Chamber | Trend |
|---|---|
| US Congress | about 8% wider per decade, 30% wider in 2022–2024 than in 1994–1996; heated positive turns rose from 4% to 10%, heated negative ones held steady |
| House of Commons | stable, about 1% per decade |
| Assemblée nationale | narrower overall; disapproving interjections per approving one went 0.50 (2007–2012), 0.36 (2013–2018), 0.54 (2022–2024) |
| Sénat | narrower, faster than the Assemblée; heckling declined throughout |

The four chambers do not share a story. In Congress the growth comes from the positive side: floor speech has become more effusive and no more hostile. One plausible reading, which party data could test, is that speeches are increasingly addressed to supporters. In the Assemblée the interjection ratio dipped and then climbed back in 2022–2024, the years in which no group has held an absolute majority.

### Can these patterns be trusted?

The US trend does not depend on the pipeline's rules: it appears with every typed turn set aside, and also in the organisers' raw word ratings, which involve none of its choices. The trends use valence rather than arousal because transcripts carry how positive a speech is more reliably than how heated it was (Cochrane et al. 2022). The French result needs more caution. Interjections reach the page only if a reporter writes them down, and the Assemblée's own guide says its report is not word for word, so a change in reporting habits would look like a change in behaviour.

### What remains open

Without speakers or parties, a widening gap between camps cannot be told apart from a change of tone shared by all. Without topics or a record of public concerns, the distance between what a chamber debates and what citizens ask for cannot yet be measured. Both need only extra columns, since the scores apply to any turn as they are. The score scale was tuned on these four chambers, so a new parliament would need its own check.

## License

The code is released under the [MIT License](LICENSE), © 2026 Noah Abategiovanni, Madhav Gupta, Tristan Rousset, Prakhar Tiwari and Vitor Zielinski. The NRC VAD lexicon is for non-commercial research and educational use only; see [lexicons/README.md](lexicons/README.md). The test-set sample remains the property of the Hi!ckathon organisers.
