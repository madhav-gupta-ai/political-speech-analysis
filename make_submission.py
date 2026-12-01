"""Task 1: generate a submission. Features CSV in, predictions CSV out.

    python make_submission.py [x.csv] [out.csv]

  x.csv     same columns as x_test_final.csv (id, clean_text, date, source, 214 features)
            (default: data/sample_x_test.csv, the 10,000-row sample)
  out.csv   predictions in the format of y_test_zero.csv (default: submission.csv)

Preprocessing and inference, numpy only, on a CPU. Nothing is trained on labels (there are none) and nothing
pretrained is loaded. The three steps, each a module of pipeline/:

  1. features.py   stream the CSV into a numeric cache
  2. index.py      utterance types, valence and arousal indices, exclamation-propensity model
  3. compose.py    weight the parts and put the result on the label scale

Everything it needs is in this repository: the sample in data/ and the NRC VAD word norms in lexicons/nrc_vad/.
"""
import argparse
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))

from compose import compose, write_submission
from features import Features, build_cache
from index import build_components

SAMPLE = os.path.join(ROOT, "data", "sample_x_test.csv")
MIN_ROWS = 300   # cues are standardised within each parliament of the file


def check_input(x_csv):
    """Stop with a clear message unless x_csv starts with the columns of x_test_final.csv."""
    if not os.path.isfile(x_csv):
        sys.exit(f"error: {x_csv} not found")
    with open(x_csv, encoding="utf-8", newline="") as f:
        header = next(csv.reader(f), [])
    if header[:4] != ["id", "clean_text", "date", "source"]:
        sys.exit(f"error: {x_csv} must have the columns of x_test_final.csv: id, clean_text, date, source, "
                 "then the 214 features")


def main(x_csv=SAMPLE, out_csv="submission.csv", work=None, lexicon_dir=None):
    """Run the pipeline. `work` holds the feature cache; `lexicon_dir` holds en.txt and fr.txt of NRC VAD v1."""
    check_input(x_csv)
    work = work or out_csv + ".work"
    lexicon_dir = lexicon_dir or os.path.join(ROOT, "lexicons", "nrc_vad")
    start = time.time()
    print("1/3 reading features")
    build_cache(x_csv, work)
    n_rows = Features(work).n_rows
    if n_rows < MIN_ROWS:
        sys.exit(f"error: {x_csv} has {n_rows} rows; the pipeline works on a batch and needs {MIN_ROWS} or more")
    print("2/3 building the index")
    components = build_components(x_csv, work, lexicon_dir)
    print("3/3 weighting and scaling")
    features = Features(work)
    valence, arousal = compose(features, components)
    write_submission(out_csv, features.ids, valence, arousal)
    for name, x in (("valence", valence), ("arousal", arousal)):
        print(f"  {name}: mean {x.mean():.3f}, spread {x.std():.3f}, range {x.min():.3f} to {x.max():.3f}")
    print(f"wrote {out_csv} ({features.n_rows:,} rows, {time.time() - start:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("x_csv", nargs="?", default=SAMPLE)
    parser.add_argument("out_csv", nargs="?", default="submission.csv")
    parser.add_argument("--work", help="folder for the feature cache (default: <out_csv>.work)")
    parser.add_argument("--lexicon-dir", help="folder with en.txt and fr.txt (default: lexicons/nrc_vad)")
    args = parser.parse_args()
    main(args.x_csv, args.out_csv, args.work, args.lexicon_dir)
