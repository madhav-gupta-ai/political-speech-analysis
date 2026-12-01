"""Are test rows in debate order? Do reaction lines follow the speech they react to?"""
import csv, sys, re, collections

path = sys.argv[1]
csv.field_size_limit(10**9)
rows = []
with open(path, encoding="utf-8", newline="") as f:
    r = csv.reader(f); next(r)
    for row in r:
        rows.append((int(row[0]), row[1], row[2], row[3]))
print("rows", len(rows))

by = collections.defaultdict(list)
for i, (_, t, d, s) in enumerate(rows):
    by[s].append(i)
for s, idx in by.items():
    dates = [rows[i][2] for i in idx]
    inc = sum(1 for a, b in zip(dates, dates[1:]) if b >= a)
    same = sum(1 for a, b in zip(dates, dates[1:]) if b == a)
    print(f"{s:12s} rows {len(idx):6d}  ids {rows[idx[0]][0]}..{rows[idx[-1]][0]}  date non-decreasing {inc/(len(idx)-1):.3f}  "
          f"same date as previous {same/(len(idx)-1):.3f}  distinct dates {len(set(dates))}  first {dates[0]} last {dates[-1]}")

def show(s, start, n=22):
    idx = by[s]
    print(f"--- {s}, {n} consecutive rows from position {start}")
    for i in idx[start:start + n]:
        print(f"  {rows[i][0]} {rows[i][2]} | {rows[i][1][:110]}")

show("assemblee", 30000)
show("senat", 50000, 14)
show("uk_commons", 40000, 14)
show("us_congress", 20000, 10)

# reaction lines: what precedes them?
norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())
react_pos = {"très bien !", "bravo !", "exactement !", "il a raison !", "elle a raison !", "eh oui !", "absolument !", "tout à fait !", "excellent !"}
react_neg = {"c'est faux !", "mais non !", "c'est scandaleux !", "n'importe quoi !", "c'est honteux !", "pas du tout !", "c'est une honte !", "quelle honte !", "oh !"}
for s in ("assemblee", "senat"):
    idx = by[s]
    for name, rs in (("approval", react_pos), ("disapproval", react_neg)):
        n = 0; prev_long = 0; prev_same_date = 0; prev_len = []
        for a, b in zip(idx, idx[1:]):
            if norm(rows[b][1]) in rs:
                n += 1
                L = len(rows[a][1].split())
                prev_len.append(L)
                prev_long += L >= 30
                prev_same_date += rows[a][2] == rows[b][2]
        if n:
            prev_len.sort()
            print(f"{s} {name}: {n} reaction rows; previous row same date {prev_same_date/n:.2f}; previous row >=30 words {prev_long/n:.2f}; median previous length {prev_len[len(prev_len)//2]} words")
    L_all = sorted(len(rows[i][1].split()) for i in idx)
    print(f"{s} baseline: share of rows >=30 words {sum(1 for x in L_all if x >= 30)/len(L_all):.2f}; median length {L_all[len(L_all)//2]}")

# stage directions inside texts
pat = re.compile(r"\((applaudissements|rires|protestations|exclamations|sourires|murmures|applause|laughter|interruption|applausi)[^)]*\)", re.I)
c = collections.Counter(); has = collections.Counter()
for _, t, d, s in rows:
    m = pat.findall(t)
    if m:
        has[s] += 1
        for x in m:
            c[(s, x.lower())] += 1
print("rows with an in-text stage direction:", dict(has))
print("most common:", c.most_common(12))
