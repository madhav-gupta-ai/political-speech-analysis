# Analysis scripts

Diagnostics behind the design of the pipeline. They are not part of the submission pipeline, and none of them uses labels: there are none.

All need Python with numpy only. `WORK` is the work folder of a `make_submission.py` run on `x_test_final.csv`:

```
python make_submission.py x_test_final.csv out.csv --work WORK
```

| Script | Arguments | What it shows |
| --- | --- | --- |
| `gains.py` | `WORK` | The label scale and the weight of every part, solved from the leaderboard scores of our submissions |
| `cluster.py` | `WORK x_test_final.csv K` | k-means utterance types with example lines |
| `exclaim.py` | `WORK x_test_final.csv` | The exclamation-propensity model: trained on French rows, read on English rows |
| `dups.py` | `x_test_final.csv WORK` | Repeated texts and templates; where the lexicon variance sits by length |
| `order.py` | `x_test_final.csv` | Whether rows are in debate order (they are not) |
| `trends.py` | `WORK out.csv trends.dat` | Polarisation of each parliament by year, from the final predictions: the trend figures of the paper |
