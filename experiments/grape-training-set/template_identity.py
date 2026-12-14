"""Pairwise sequence identity of the founders' amplicon templates at every marker.

  template_identity.py OUT.npy [--calib CALIB_DIR] [--workers 8]

identity[m, i, j] = 1 - edit_distance(t_i, t_j) / max(len t_i, len t_j) (global Levenshtein, Myers/Hyyro
bit-parallel), float16; -1 where either founder has no template at marker m. Identical templates -> 1.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np

CALIB = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration")
K = 61


def edit_distance(a, b):
    """Global Levenshtein distance, bit-parallel over pattern a (Hyyro 2001)."""
    m = len(a)
    if m == 0:
        return len(b)
    peq = {}
    for i, c in enumerate(a):
        peq[c] = peq.get(c, 0) | (1 << i)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for c in b:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def load_templates(calib=CALIB):
    seqs = {}
    with open(calib / "amplicons.fa") as fh:
        name = None
        for line in fh:
            if line[0] == ">":
                name = line[1:].split()[0]
            else:
                m, g = name.split(":"); seqs[(int(m[1:]), int(g[1:]))] = line.strip().upper()
    M = max(m for m, _ in seqs) + 1
    return [[seqs.get((m, g)) for g in range(K)] for m in range(M)]


def one_marker(tm):
    out = np.full((K, K), -1.0, np.float32)
    uniq = {}
    for g, s in enumerate(tm):
        if s is not None:
            uniq.setdefault(s, []).append(g)
    keys = list(uniq)
    for i, s in enumerate(keys):
        for j in range(i, len(keys)):
            t = keys[j]
            idt = 1.0 if i == j else 1.0 - edit_distance(s, t) / max(len(s), len(t))
            for a in uniq[s]:
                for b in uniq[t]:
                    out[a, b] = out[b, a] = idt
    return out.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    T = load_templates()
    with Pool(a.workers) as p:
        res = p.map(one_marker, T, chunksize=16)
    np.save(a.out, np.stack(res))


if __name__ == "__main__":
    main()
