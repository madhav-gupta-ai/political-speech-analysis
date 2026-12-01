"""Coverage of repeated texts in the test set, and where the lexicon variance sits by length."""
import csv, sys, os, re, json, collections
import numpy as np

path, cache = sys.argv[1], sys.argv[2]
csv.field_size_limit(10**9)
norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())
mask_names = lambda t: re.sub(r"\b(m\.|mme|mr\.?|mrs\.?|ms\.?|madame|monsieur)\s+[^\s,.;:!?()]+(\s+[^\s,.;:!?()]+)?", r"\1 <NAME>", t)

cnt = collections.Counter(); cnt_m = collections.Counter(); by_src = collections.defaultdict(collections.Counter)
n = 0
with open(path, encoding="utf-8", newline="") as f:
    r = csv.reader(f); next(r)
    for row in r:
        n += 1
        t = norm(row[1])
        cnt[t] += 1
        cnt_m[mask_names(t)] += 1
        by_src[row[3]][t] += 1

def cover(c, label):
    vals = sorted(c.values(), reverse=True)
    tot = sum(vals)
    cum = np.cumsum(vals)
    rep = sum(v for v in vals if v > 1)
    print(f"{label}: distinct={len(vals):,}  rows in repeated texts={rep/tot:.1%}  "
          + "  ".join(f"top{k}={cum[min(k, len(cum)) - 1]/tot:.1%}" for k in (50, 200, 500, 1000, 3000, 10000)))

print("rows:", n)
cover(cnt, "exact (case/space-normalised)")
cover(cnt_m, "with speaker names masked   ")
for s, c in by_src.items():
    cover(c, f"  {s:11s}")
print("--- 25 most frequent texts")
for t, v in cnt.most_common(25):
    print(f"  {v:6d}  {t[:90]}")
print("--- 15 most frequent name-masked templates")
for t, v in cnt_m.most_common(15):
    print(f"  {v:6d}  {t[:90]}")

# where does the lexicon variance sit?
X = np.load(os.path.join(cache, "X.npy"), mmap_mode="r")
cols = json.load(open(os.path.join(cache, "cols.json"))); ix = {c: i for i, c in enumerate(cols)}
col = lambda c: np.asarray(X[:, ix[c]], dtype=np.float64)
words = np.exp(col("log_n_words")) - 1
print("--- share of rows and of total pooled lexicon variance by word count")
for nm in ("nrc_V_mean", "nrc_A_mean"):
    v = col(nm); d2 = (v - v.mean()) ** 2
    print("  ", nm, " ".join(f"<= {k}w: rows {np.mean(words <= k):.0%} var {d2[words <= k].sum()/d2.sum():.0%}" for k in (3, 5, 10, 20, 50)))
