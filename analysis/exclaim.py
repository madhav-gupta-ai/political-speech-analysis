"""Pretext task: predict 'this French turn contains !' from language-neutral (English-translation-based) features,
then score English turns, whose transcripts carry no exclamation marks. numpy only, chunked, cross-fitted."""
import csv, json, os, sys
import numpy as np

cache, csv_path = sys.argv[1], sys.argv[2]
X = np.load(os.path.join(cache, "X.npy"), mmap_mode="r")
cols = json.load(open(os.path.join(cache, "cols.json")))
ix = {c: i for i, c in enumerate(cols)}
src = np.load(os.path.join(cache, "src.npy"))
N = len(src)
col = lambda c: np.asarray(X[:, ix[c]], dtype=np.float64)
fr = src < 2; en = ~fr
y = (col("exclamation_present") > 0).astype(np.float64)
words = np.exp(col("log_n_words")) - 1

banned = ("exclam", "punctuation", "question", "ellipsis", "nonascii", "native_", "period_", "comma_", "semicolon", "colon_",
          "dash_", "quotation", "parenthesis", "uppercase", "titlecase", "interruption_cue", "numeric_token", "digit")
def build(with_length):
    keep = []
    for c in cols:
        if any(b in c for b in banned):
            continue
        is_len = c in ("log_n_characters", "log_n_tokens", "log_n_words", "log_n_sentences", "mean_words_per_sentence",
                       "std_words_per_sentence", "type_token_ratio", "hapax_type_fraction", "nrc_hit_count_log",
                       "mean_word_length", "std_word_length", "median_word_length", "max_word_length")
        if is_len and not with_length:
            continue
        keep.append(c)
    return keep

CH = 40000
rng = np.random.default_rng(0)
fold = rng.integers(0, 5, N)

def auc(score, lab):
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def run(keep, lam=30.0):
    fi = np.array([ix[c] for c in keep]); p = len(fi) + 1
    s1 = np.zeros(len(fi)); s2 = np.zeros(len(fi)); n = 0
    for a in range(0, N, CH):
        B = np.asarray(X[a:a + CH][:, fi], dtype=np.float64)
        s1 += B.sum(0); s2 += (B * B).sum(0)
    mu = s1 / N; sd = np.sqrt(np.maximum(s2 / N - mu * mu, 1e-12))
    blk = lambda a, b: np.c_[(np.asarray(X[a:b][:, fi], dtype=np.float64) - mu) / sd, np.ones(b - a)]
    G = np.zeros((5, p, p)); g = np.zeros((5, p))
    for a in range(0, N, CH):
        b = min(a + CH, N); B = blk(a, b); m_fr = fr[a:b]
        for k in range(5):
            m = m_fr & (fold[a:b] == k)
            if m.any():
                G[k] += B[m].T @ B[m]; g[k] += B[m].T @ y[a:b][m]
    R = lam * np.eye(p); R[-1, -1] = 0
    Gt, gt = G.sum(0), g.sum(0)
    coefs = [np.linalg.solve(Gt - G[k] + R, gt - g[k]) for k in range(5)]
    full = np.linalg.solve(Gt + R, gt)
    out = np.zeros(N)
    for a in range(0, N, CH):
        b = min(a + CH, N); B = blk(a, b)
        out[a:b] = B @ full                       # English rows: model trained on all French rows
        for k in range(5):
            m = fr[a:b] & (fold[a:b] == k)
            if m.any():
                out[a:b][m] = B[m] @ coefs[k]       # French rows: out-of-fold
    return out, full, keep

for with_length in (True, False):
    keep = build(with_length)
    s, coef, keep = run(keep)
    print("=" * 10, f"features={len(keep)} length features included={with_length}")
    print("French out-of-fold AUC for '!' present: %.3f" % auc(s[fr], y[fr]))
    for lo, hi in ((0, 4), (4, 8), (8, 15), (15, 30), (30, 60), (60, 10000)):
        k = fr & (words >= lo) & (words < hi)
        print(f"   words [{lo},{hi}): n={k.sum():6d} share with '!'={y[k].mean():.2f} AUC={auc(s[k], y[k]):.3f}")
    top = np.argsort(-np.abs(coef[:-1]))[:14]
    print("largest weights:", ", ".join(f"{keep[j]}:{coef[j]:+.3f}" for j in top))
    print("English rows: corr(score, nrc_A_mean)=%.3f  corr(score, log words)=%.3f  corr(score, |V-0.5|)=%.3f  corr(score, nrc_V_mean)=%.3f"
          % tuple(np.corrcoef(s[en], col(c)[en])[0, 1] for c in ("nrc_A_mean", "log_n_words", "nrc_V_mean_abs_neutral", "nrc_V_mean")))
    if not with_length:
        np.save(os.path.join(cache, "exclaim_score_nolen.npy"), s.astype(np.float32))
        s_keep = s

# face validity on English rows of 8 to 60 words, using the no-length model
cand = np.where(en & (words >= 8) & (words <= 60))[0]
order = cand[np.argsort(s_keep[cand])]
pick = {int(i): "LOW" for i in order[:12]}
pick.update({int(i): "HIGH" for i in order[-18:]})
csv.field_size_limit(10**9)
got = {}
with open(csv_path, encoding="utf-8", newline="") as f:
    r = csv.reader(f); next(r)
    for i, row in enumerate(r):
        if i in pick:
            got[i] = row[1]
for tag in ("HIGH", "LOW"):
    print(f"--- English turns with {tag} predicted exclamation propensity (8 to 60 words)")
    for i in (order[-18:][::-1] if tag == "HIGH" else order[:12]):
        print(f"  {s_keep[i]:+.3f} | {got[int(i)][:170]}")
