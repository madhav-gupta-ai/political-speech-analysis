"""k-means on standardised features (numpy only) to see which utterance types emerge."""
import csv, json, os, sys
import numpy as np

cache, csv_path, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
X = np.load(os.path.join(cache, "X.npy"), mmap_mode="r")
cols = json.load(open(os.path.join(cache, "cols.json")))
ix = {c: i for i, c in enumerate(cols)}
src = np.load(os.path.join(cache, "src.npy"))
N = len(src)
names = ["assemblee", "senat", "uk", "us"]
# cluster on everything except the raw GloVe coordinates being over-weighted: scale GloVe block down
fi = np.arange(len(cols))
is_glove = np.array([c.startswith("glove_") for c in cols])
rng = np.random.default_rng(1)
samp = np.sort(rng.choice(N, 90000, replace=False))
S = np.asarray(X[samp], dtype=np.float64)
mu, sd = S.mean(0), S.std(0); sd[sd < 1e-9] = 1
w = np.where(is_glove, 0.5, 1.0)
Z = np.clip((S - mu) / sd, -6, 6) * w

# k-means++ style init, then Lloyd iterations
C = [Z[rng.integers(len(Z))]]
d2 = ((Z - C[0]) ** 2).sum(1)
for _ in range(K - 1):
    C.append(Z[rng.choice(len(Z), p=d2 / d2.sum())])
    d2 = np.minimum(d2, ((Z - C[-1]) ** 2).sum(1))
C = np.array(C)
def assign(A):
    return np.argmin((A * A).sum(1)[:, None] - 2 * A @ C.T + (C * C).sum(1)[None, :], axis=1)
for it in range(25):
    a = assign(Z)
    C = np.array([Z[a == k].mean(0) if (a == k).any() else C[k] for k in range(K)])

lab = np.zeros(N, dtype=np.int16)
for s in range(0, N, 40000):
    B = np.clip((np.asarray(X[s:s + 40000], dtype=np.float64) - mu) / sd, -6, 6) * w
    lab[s:s + 40000] = assign(B)
np.save(os.path.join(cache, f"kmeans{K}.npy"), lab)

col = lambda c: np.asarray(X[:, ix[c]], dtype=np.float64)
words = np.exp(col("log_n_words")) - 1
show = ["exclamation_present", "question_present", "nrc_V_mean", "nrc_A_mean", "nrc_word_coverage", "negation_word_fraction"]
vals = {c: col(c) for c in show}
order = np.argsort([np.median(words[lab == k]) if (lab == k).any() else 0 for k in range(K)])
pick = {}
for k in order:
    idx = np.where(lab == k)[0]
    for i in rng.choice(idx, min(4, len(idx)), replace=False):
        pick[int(i)] = k
csv.field_size_limit(10**9)
txt = {}
with open(csv_path, encoding="utf-8", newline="") as f:
    r = csv.reader(f); next(r)
    for i, row in enumerate(r):
        if i in pick:
            txt[i] = row[1]
print(f"k={K}; between-cluster share of variance: nrc_V_mean "
      f"{1 - sum(((vals['nrc_V_mean'][lab == k] - vals['nrc_V_mean'][lab == k].mean()) ** 2).sum() for k in range(K)) / ((vals['nrc_V_mean'] - vals['nrc_V_mean'].mean()) ** 2).sum():.2f}, "
      f"exclamation_present {1 - sum(((vals['exclamation_present'][lab == k] - vals['exclamation_present'][lab == k].mean()) ** 2).sum() for k in range(K)) / ((vals['exclamation_present'] - vals['exclamation_present'].mean()) ** 2).sum():.2f}")
for k in order:
    m = lab == k
    if not m.any():
        continue
    sh = " ".join(f"{names[j]} {np.mean(src[m] == j):.0%}" for j in range(4))
    print(f"--- cluster {k}: {m.mean():.1%} of rows | median words {np.median(words[m]):.0f} | {sh}")
    print("    " + " ".join(f"{c.replace('_present','').replace('nrc_','').replace('_word_fraction','')}={vals[c][m].mean():.2f}" for c in show))
    for i, kk in pick.items():
        if kk == k:
            print("      · " + txt[i][:120])
