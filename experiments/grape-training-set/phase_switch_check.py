"""Are a model's extra parents-only switches on the real F2-35 x DVIT2027 progeny the mapped assembly phase-switch
points (pilot1_batch2/phase_map.tsv, 42 points)?

  phase_switch_check.py NAME=PARENTS4_DIR [NAME=DIR ...]     DIR = <eval>/real/parents4 (calls.tsv per library)

Per library (30 plants: the second wells T20_18_H04 and T20_19_C05 left out) and parent: a called switch is a change
of that parent's haplotype between consecutive calls on a chromosome (as analyze.py counts them); it is AT a mapped
point if the interval between the two calls overlaps the point's [left, right] interval (+-MARGIN bp) on that
chromosome for that parent. Reports the share of switches at mapped points, how many of the 42 points are called in
>= half of the progeny, and switches per chromosome per parent excluding those at mapped points. Also by
phase_split.tsv split (discovery = libraries used to find the points; heldout = not).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

B2 = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/pilot1_batch2")
A, Bp = "Vvini-F235", "Vpias-DVIT2027"
MARGIN = 0
P = pd.read_csv(B2 / "phase_map.tsv", sep="\t")
S = pd.read_csv(B2 / "phase_split.tsv", sep="\t")
split = dict(zip(S["name"], S["split"]))
libs = [n for n in pd.read_csv(B2 / "samples.tsv", sep="\t", header=None)[1] if n.startswith("T") and n not in ("T20_18_H04", "T20_19_C05")]


def switches(c, p):
    c = c.sort_values(["contig", "pos", "src_row"])
    f = np.where(c.parent1.str.startswith(p), c.parent1, np.where(c.parent2.str.startswith(p), c.parent2, ""))
    c = c.assign(f=f)[f != ""]
    out = []
    for ch, x in c.groupby("contig"):
        v, pos = x.f.to_numpy(), x.pos.to_numpy()
        for i in np.flatnonzero(v[1:] != v[:-1]):
            out.append((ch, pos[i], pos[i + 1]))
    return out


rows, hits = [], []
for arg in sys.argv[1:]:
    name, d = arg.split("=", 1)
    for lib in libs:
        f = Path(d) / lib / "calls.tsv"
        if not f.exists():
            continue
        c = pd.read_csv(f, sep="\t")
        for p in (A, Bp):
            pts = P[P.parent == p].reset_index(drop=True)
            sw = switches(c, p)
            at = np.zeros(len(sw), bool); called = np.zeros(len(pts), bool)
            for k, (ch, lo, hi) in enumerate(sw):
                m = (pts.chrom == ch) & (pts.left - MARGIN <= hi) & (pts.right + MARGIN >= lo)
                if m.any():
                    at[k] = True; called |= m.to_numpy()
            rows.append(dict(model=name, lib=lib, split=split.get(lib, "?"), parent=p, sw=len(sw), sw_at=int(at.sum()),
                             sw_other=int((~at).sum())))
            hits += [dict(model=name, lib=lib, parent=p, point=f"{p}|{r.chrom}|{r.pos}", called=bool(called[i])) for i, r in pts.iterrows()]
D = pd.DataFrame(rows); H = pd.DataFrame(hits)
for (m, sp), x in list(D.groupby(["model", "split"])) + [((m, "all"), x) for m, x in D.groupby("model")]:
    g = x.groupby("lib")[["sw", "sw_at", "sw_other"]].sum()
    h = H[(H.model == m) & H.lib.isin(x.lib.unique())].groupby("point").called.mean()
    print(f"{m:10s} {sp:9s} libs {x.lib.nunique():2d}: switches/chr/parent {g.sw.median() / 38:.2f} (median lib); at mapped points "
          f"{100 * x.sw_at.sum() / max(1, x.sw.sum()):.1f}% of switches; excluding them {g.sw_other.median() / 38:.2f}; "
          f"mapped points called in >=50% of progeny: {(h >= .5).sum()} of {len(h)} (>=25%: {(h >= .25).sum()})")
D.to_csv(sys.stdout if False else "/dev/null")
