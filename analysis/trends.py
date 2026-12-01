"""Polarisation of each parliament over time, from the final predictions. No labels are used.

    python analysis/trends.py <work_dir> <submission.csv> <out.dat>

Per parliament and year:
  sd       spread (standard deviation) of predicted valence across turns, with every year
           re-weighted to the parliament's overall mix of turn lengths
  sd_raw   the same without re-weighting
  sd_idx   the same on untyped turns only (no interjections, no procedure)
  neg/pos  share of turns that are high-arousal (top fifth of the parliament) and in the
           bottom / top fifth of the parliament's valence
  ratio    French chambers: disapproval interjections per approval interjection
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from features import SOURCES, Features  # noqa: E402
from index import TYPE_ID  # noqa: E402

MIN_TURNS = 500
N_BOOT = 300
COMMON = (2007, 2019)              # years covered by all four parliaments
LENGTH_EDGES = (10, 40)            # short / medium / long turns, in words


def weighted_sd(x, w):
    m = np.sum(w * x) / np.sum(w)
    return np.sqrt(np.sum(w * (x - m) ** 2) / np.sum(w))


def slope_per_decade(years, values):
    return 10 * np.polyfit(years, values, 1)[0]


def main(work, submission, out):
    rng = np.random.default_rng(0)
    f = Features(work)
    year = np.load(os.path.join(work, "year.npy"))
    typ = np.load(os.path.join(work, "components.npz"))["typ"]
    pred = np.loadtxt(submission, delimiter=",", skiprows=1)
    assert np.array_equal(pred[:, 0].astype(np.int64), f.ids)
    valence, arousal = pred[:, 1], pred[:, 2]
    stratum = np.digitize(f.words(), LENGTH_EDGES, right=True)

    rows = []
    for p, name in enumerate(SOURCES):
        in_p = f.src == p
        mix = np.bincount(stratum[in_p], minlength=3) / in_p.sum()
        hot = arousal >= np.quantile(arousal[in_p], 0.8)
        low, high = np.quantile(valence[in_p], [0.2, 0.8])
        series = {k: [] for k in ("year", "sd", "boot", "sd_raw", "sd_idx", "neg", "pos", "ratio")}
        for y in np.unique(year[in_p]):
            sel = np.flatnonzero(in_p & (year == y))
            if len(sel) < MIN_TURNS:
                continue
            v, s = valence[sel], stratum[sel]
            w = (mix / np.maximum(np.bincount(s, minlength=3) / len(sel), 1e-9))[s]
            boot = []
            for _ in range(N_BOOT):
                b = rng.integers(0, len(sel), len(sel))
                boot.append(weighted_sd(v[b], w[b]))
            t = typ[sel]
            n_app = np.sum((t == TYPE_ID["approval"]) | (t == TYPE_ID["mild_approval"]))
            series["year"].append(int(y))
            series["sd"].append(weighted_sd(v, w))
            series["boot"].append(boot)
            series["sd_raw"].append(v.std())
            series["sd_idx"].append(v[t == TYPE_ID["index"]].std())
            series["neg"].append(np.sum(w * (hot[sel] & (v <= low))) / w.sum())
            series["pos"].append(np.sum(w * (hot[sel] & (v >= high))) / w.sum())
            series["ratio"].append(np.sum(t == TYPE_ID["disapproval"]) / max(n_app, 1))

        yrs = np.array(series["year"])
        boot = np.array(series["boot"])                      # years x resamples
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=1)
        for i, y in enumerate(yrs):
            rows.append((name, y, series["sd"][i], lo[i], hi[i], series["sd_raw"][i], series["sd_idx"][i],
                         series["neg"][i], series["pos"][i], series["ratio"][i]))

        print(f"\n{name}: {yrs[0]} to {yrs[-1]}, mean spread {np.mean(series['sd']):.4f}")
        for label, window in (("all years", (yrs[0], yrs[-1])), ("common years", COMMON)):
            k = (yrs >= window[0]) & (yrs <= window[1])
            base = np.mean(np.array(series["sd"])[k])
            b = [slope_per_decade(yrs[k], boot[k, j]) for j in range(N_BOOT)]
            ci = np.percentile(b, [2.5, 97.5]) / base * 100
            line = f"  {label:13s} {window[0]}-{window[1]}:"
            for key in ("sd", "sd_raw", "sd_idx", "neg", "pos", "ratio"):
                val = np.array(series[key])[k]
                line += f"  {key} {slope_per_decade(yrs[k], val) / val.mean() * 100:+.1f}%"
            print(line + f"  per decade (sd 95% interval {ci[0]:+.1f}% to {ci[1]:+.1f}%)")
        for key in ("neg", "pos", "ratio"):
            val = np.array(series[key])
            k = (yrs >= COMMON[0]) & (yrs <= COMMON[1])
            print(f"  {key}: first three common years {val[k][:3].mean():.3f}, last three {val[k][-3:].mean():.3f}")

    with open(out, "w") as fh:
        fh.write("source year sd lo hi sd_raw sd_idx neg pos ratio\n")
        for r in rows:
            fh.write(f"{r[0]} {r[1]} " + " ".join(f"{x:.5f}" for x in r[2:]) + "\n")

    # One file per parliament for the figure: spread as an index, 100 = its mean over the common years.
    for name in SOURCES:
        mine = [r for r in rows if r[0] == name]
        base = np.mean([r[2] for r in mine if COMMON[0] <= r[1] <= COMMON[1]]) / 100
        with open(f"{os.path.splitext(out)[0]}_{name}.dat", "w") as fh:
            fh.write("year idx lo hi neg pos ratio\n")
            for r in mine:
                fh.write(f"{r[1]} {r[2] / base:.2f} {r[3] / base:.2f} {r[4] / base:.2f} {r[7]:.4f} {r[8]:.4f} {r[9]:.4f}\n")

    # Pooled periods, with bootstrap intervals.
    def pooled(source, period, stat):
        sel = np.flatnonzero((f.src == SOURCES.index(source)) & (year >= period[0]) & (year <= period[1]))
        boot = [stat(sel[rng.integers(0, len(sel), len(sel))]) for _ in range(N_BOOT)]
        return stat(sel), *np.percentile(boot, [2.5, 97.5])

    def ratio(sel):
        t = typ[sel]
        return np.sum(t == TYPE_ID["disapproval"]) / np.sum((t == TYPE_ID["approval"]) | (t == TYPE_ID["mild_approval"]))

    print("\npooled periods (value, 95% interval)")
    for period in ((2007, 2012), (2013, 2018), (2019, 2021), (2022, 2024)):
        print("  assemblee disapproval per approval", period, "%.2f (%.2f to %.2f)" % pooled("assemblee", period, ratio))
    for period in ((1996, 2006), (2007, 2016), (2017, 2026)):
        print("  senat disapproval per approval", period, "%.2f (%.2f to %.2f)" % pooled("senat", period, ratio))
    for source in ("us_congress", "uk_commons"):
        for period in ((1994, 1996), (2017, 2019), (2022, 2024)):
            if source == "uk_commons" and period[0] == 2022:
                continue
            print(f"  {source} valence spread", period, "%.4f (%.4f to %.4f)" % pooled(source, period, lambda sel: valence[sel].std()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
