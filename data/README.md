# Data

## In this repository

`sample_x_test.csv`: 10,000 rows of the test set, as provided by the Hi!ckathon #7 organisers. `make_submission.py` scores it when run with no arguments.

Columns: `id`, `clean_text` (the speech turn in its original language), `date` (YYYY-MM-DD), `source` (one of `assemblee`, `senat`, `uk_commons`, `us_congress`), then the 214 companion features. The organisers' feature dictionary describes those features. The `nrc_` features come from the NRC VAD lexicon, the same word norms found in [../lexicons](../lexicons/README.md).

## Not in this repository

| File | Size | What it is |
| --- | --- | --- |
| `x_test_final.csv` | 857 MB, 372,812 rows | The full test set, same columns as the sample |
| `y_test_zero.csv` | 4 MB | The submission template: `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean` |
| `x_Italia.csv` | 953 MB | An Italian corpus with a different column layout; the pipeline does not use it |

These files were distributed to participants on the HFactory platform and are too large for GitHub. There are no training labels: the task was label-free.

## Generated

`make_submission.py` writes a feature cache next to its output (`<out.csv>.work/`: `X.npy`, `ids.npy`, `src.npy`, `year.npy`, `cols.json`, `components.npz`). The scripts in `analysis/` read it. It is gitignored and rebuilt on every run.

## Terms

The data belong to the Hi!ckathon organisers. They are not covered by this repository's MIT license.
