#!/usr/bin/env python3
"""Merge NC_ROUTE_DUMP profiles (28 MoE layers x 512 experts) into one route profile.

Usage:
  merge-route-profiles.py OUT.txt OLD.txt NEW1.txt [NEW2.txt ...] [--new-weight 0.35]

Each input row is normalized to sum 1 per layer before weighting, so a short live dump
with a few thousand hits is not drowned out by an older multi-million-hit profile.
Old profile weight = 1 - new_weight_total; each NEW profile gets new_weight / len(NEWs).
Output is written in the integer format the engine reads (header `28 512`, then rows).
"""
import sys
from pathlib import Path

def load(path):
    toks = Path(path).read_text().split()
    if len(toks) < 2:
        raise ValueError(f"bad profile: {path}")
    nm, ne = int(toks[0]), int(toks[1])
    vals = [int(x) for x in toks[2:]]
    if len(vals) != nm * ne:
        raise ValueError(f"{path}: expected {nm*ne} values, got {len(vals)}")
    rows = [vals[i*ne:(i+1)*ne] for i in range(nm)]
    return nm, ne, rows

def norm_rows(rows):
    out = []
    for r in rows:
        s = float(sum(r))
        out.append([x / s if s > 0 else 0.0 for x in r])
    return out

def main(argv):
    args = [a for a in argv[1:]]
    new_weight = 0.35
    if "--new-weight" in args:
        i = args.index("--new-weight")
        new_weight = float(args[i + 1])
        del args[i:i+2]
    if len(args) < 3:
        print(__doc__)
        return 2
    out, old = args[0], args[1]
    news = args[2:]
    nm, ne, old_rows = load(old)
    old_n = norm_rows(old_rows)
    new_norm = []
    for p in news:
        n2, e2, rows = load(p)
        if (n2, e2) != (nm, ne):
            raise SystemExit(f"{p}: shape {n2}x{e2} != {nm}x{ne}")
        new_norm.append(norm_rows(rows))
    new_weight = max(0.0, min(1.0, new_weight))
    old_w = 1.0 - new_weight
    per_new = new_weight / len(new_norm) if new_norm else 0.0
    out_rows = []
    for l in range(nm):
        row = [old_n[l][e] * old_w for e in range(ne)]
        for nr in new_norm:
            for e in range(ne):
                row[e] += nr[l][e] * per_new
        tot = sum(row)
        scale = 4_000_000.0 / tot if tot > 0 else 0.0
        out_rows.append([max(0, int(round(x * scale))) for x in row])
    with open(out, "w") as f:
        f.write(f"{nm} {ne}\n")
        for r in out_rows:
            f.write(" ".join(map(str, r)) + "\n")
    print(f"wrote {out} ({nm} x {ne}, old={old_w:.2f}, new={new_weight:.2f} over {len(new_norm)} dump(s))")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
