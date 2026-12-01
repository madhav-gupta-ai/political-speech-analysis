"""Loading the challenge CSV: a numeric feature cache on disk, plus a reader for the texts.

The full test file is 858 MB and 372,812 rows. To stay within a laptop's memory the 214 numeric features are streamed
once into a float32 array on disk and memory-mapped afterwards; texts are read row by row when needed.
"""
import csv
import json
import os

import numpy as np

SOURCES = ("assemblee", "senat", "uk_commons", "us_congress")   # the two French chambers come first
N_META = 4                                                      # id, clean_text, date, source

csv.field_size_limit(10**9)


def read_rows(csv_path):
    """Yield the rows of the challenge CSV as lists of strings, header skipped."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        yield from reader


def build_cache(csv_path, work):
    """Stream the CSV into `work`: X.npy (features), ids.npy, src.npy (index into SOURCES), year.npy and cols.json."""
    os.makedirs(work, exist_ok=True)
    with open(csv_path, encoding="utf-8", newline="") as f:
        columns = next(csv.reader(f))[N_META:]
    n_rows = sum(1 for _ in read_rows(csv_path))
    X = np.lib.format.open_memmap(os.path.join(work, "X.npy"), mode="w+", dtype=np.float32,
                                  shape=(n_rows, len(columns)))
    ids = np.zeros(n_rows, dtype=np.int64)
    src = np.zeros(n_rows, dtype=np.int8)
    year = np.zeros(n_rows, dtype=np.int16)
    for i, row in enumerate(read_rows(csv_path)):
        ids[i] = int(row[0])
        src[i] = SOURCES.index(row[3])
        year[i] = int(row[2][:4])
        X[i] = np.array(row[N_META:], dtype=np.float32)
    X.flush()
    np.save(os.path.join(work, "ids.npy"), ids)
    np.save(os.path.join(work, "src.npy"), src)
    np.save(os.path.join(work, "year.npy"), year)
    with open(os.path.join(work, "cols.json"), "w") as f:
        json.dump(columns, f)


class Features:
    """The cached features of one CSV: columns by name, row ids, and the parliament and language of each row."""

    def __init__(self, work):
        self.X = np.load(os.path.join(work, "X.npy"), mmap_mode="r")
        with open(os.path.join(work, "cols.json")) as f:
            self.columns = json.load(f)
        self.index = {name: j for j, name in enumerate(self.columns)}
        self.ids = np.load(os.path.join(work, "ids.npy"))
        self.src = np.load(os.path.join(work, "src.npy"))
        self.french = self.src < 2
        self.n_rows = len(self.src)

    def col(self, name):
        """One feature column as float64."""
        return np.asarray(self.X[:, self.index[name]], dtype=np.float64)

    def words(self):
        """Word count of each turn, recovered from the log(1 + n) column."""
        return np.expm1(self.col("log_n_words"))


def standardise(v, groups, clip=3.0):
    """Z-score `v` inside each group (language or parliament), clipped to +-clip.

    Transcription and translation conventions differ between chambers, so a cue is only compared with other turns
    of the same group."""
    out = np.empty(len(v))
    for g in np.unique(groups):
        m = groups == g
        sd = v[m].std()
        out[m] = (v[m] - v[m].mean()) / (sd if sd > 0 else 1.0)
    return np.clip(out, -clip, clip)
