"""Out-of-panel variant: hide one carried accession in a random share of individuals (post-processing).

  hide_accession.py --specs specs.tsv --inds-dir individuals --identity identity.npy --out heldout_plan.tsv
                    [--frac 0.3] [--seed 7] [--workers 16]

For a random --frac of the individuals of EACH split (seeded), one accession the individual carries (one of its
parental accessions, never the reference PN40024-T2T, which is the coordinate system of the index) is hidden:
  * evidence: both of its haplotype columns get the padding-founder encoding of decode_sample.py pad_founders
    (ternary 0, distance -1, count 0). Rows that now have the same (contig, bin, remaining founder set) are merged
    (counts and provenance summed; ternary/distance/labels/marker from the merged row with most reads); rows whose
    reads matched only the hidden founders are dropped. This approximates an index without that accession: blanked
    AFTER alignment, so reads that matched only the hidden haplotypes are lost instead of re-placed, and reads
    whose best exact core was in the hidden haplotypes keep a founder set computed with them present.
  * labels: a row whose true founder is hidden is relabelled to the closest VISIBLE founder at the row's marker:
    highest template identity to the hidden haplotype's own template (identity.npy, template_identity.py),
    ties -> a founder that MATCHes the row, then lowest index. Without a hidden template at that marker:
    the lowest-index visible founder that MATCHes the row, else the lowest-index visible founder with a template.
  * ood: per row, bit 0 / bit 1 = hap A's / hap B's true founder is hidden (as heldout_augment_v2.py).
Writes <ind>/matrix_heldout.npz (matrix.npz fields + ood int8, hidden_cols int16, orig_row int32) and
--out (one line per individual: hidden accession or empty, plus statistics of the transformation).
"""
import argparse, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

K = 61
REF = "PN40024-T2T"
CALIB = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration")
NAMES = pd.read_csv(CALIB / "founders.tsv", sep="\t").sort_values("index").founder.tolist()
group = lambda n: n.split("-")[0]
IDT = None
TLEN = None


def init(identity_path):
    global IDT, TLEN
    IDT = np.load(identity_path, mmap_mode="r")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from template_identity import load_templates
    TLEN = np.array([[len(s) if s is not None else 0 for s in tm] for tm in load_templates()], np.int32)


def hide(job):
    sample, d, acc = job
    d = Path(d)
    z = dict(np.load(d / "matrix.npz"))
    hid = np.array([NAMES.index(acc + "-hap1"), NAMES.index(acc + "-hap2")])
    vis = np.setdiff1d(np.arange(K), hid)
    cnt = z["counts"].astype(np.int64); n0 = len(cnt)
    reads0 = int(cnt.max(1).sum())
    cnt[:, hid] = 0
    tern = z["tern"].copy(); tern[:, hid] = 0
    dist = z["dist"].copy(); dist[:, hid] = -1
    nz = cnt > 0
    keep = nz.any(1)
    rmax = cnt.max(1)
    reads_dropped = int(z["counts"].max(1)[~keep].sum())
    # approximation check: a dropped row's reads come from a hidden haplotype's template; if some visible founder's
    # template is within 1 edit of it, a real index without the accession would probably still have placed them
    # (refmap keeps reads within --err-max-events=1), so those reads are lost here but not in reality
    reads_dropped_near = 0
    for r in np.flatnonzero(~keep):
        m = int(z["marker"][r])
        if m < 0:
            continue
        src = z["labels"][r, 1] if z["n_hapB"][r] > z["n_hapA"][r] else z["labels"][r, 0]
        if src not in hid:
            continue
        idt = np.asarray(IDT[m, src, vis], dtype=np.float32)
        ok = idt >= 0
        if ok.any():
            j = np.argmax(np.where(ok, idt, -2))
            edits = (1.0 - idt[j]) * max(TLEN[m, src], TLEN[m, vis[j]])
            if edits <= 1.5:
                reads_dropped_near += int(z["n_reads"][r])
    # merge rows with identical (contig, bin, remaining set)
    key = pd.DataFrame({"c": z["contig"], "b": z["bin"], "s": [r.tobytes() for r in np.packbits(nz, axis=1)]})
    idx = np.flatnonzero(keep)
    k = key.iloc[idx]
    grp = k.groupby(["c", "b", "s"], sort=False).ngroup().to_numpy()
    ng = grp.max() + 1 if len(grp) else 0
    # representative = member with most reads (ties: first row)
    rep = np.full(ng, -1)
    best = np.full(ng, -1)
    for r, g in zip(idx, grp):
        if z["n_reads"][r] > best[g]:
            best[g] = z["n_reads"][r]; rep[g] = r
    first = np.full(ng, np.iinfo(np.int64).max)
    np.minimum.at(first, grp, idx)
    gorder = np.argsort(first, kind="stable")                    # groups in original row order
    out = {}
    newcnt = np.zeros((ng, K), np.int64); np.add.at(newcnt, grp, cnt[idx])
    out["counts"] = np.clip(newcnt[gorder], 0, 65535).astype(np.uint16)
    R = rep[gorder]
    out["tern"] = tern[R]; out["dist"] = dist[R]
    out["tern"][:, :] = np.where(out["counts"] > 0, 1, np.where(out["tern"] == 1, 0, out["tern"]))
    out["labels"] = z["labels"][R].copy()
    for f in ["contig", "bin", "marker"]:
        out[f] = z[f][R]
    out["contigs"] = z["contigs"]
    for f in ["n_reads", "n_clean", "n_seqerr", "n_private", "n_hop", "n_chim", "n_offsite", "n_hapA", "n_hapB", "n_replaced"]:
        s = np.zeros(ng, np.int64); np.add.at(s, grp, z[f][idx]); out[f] = s[gorder].astype(np.int32)
    out["orig_row"] = R.astype(np.int32)
    assert np.array_equal(out["counts"].max(1), out["n_reads"]), "merged counts disagree with merged provenance"
    # relabel rows whose true founder is hidden
    lab = out["labels"].astype(np.int64)
    ood = np.zeros(ng, np.int8)
    n_rel = n_same_group = n_fallback = 0
    t = out["tern"]
    for c in range(2):
        h = lab[:, c]
        is_h = np.isin(h, hid)
        ood |= (is_h.astype(np.int8) << c)
        for r in np.flatnonzero(is_h):
            m = int(out["marker"][r]); hh = int(h[r])
            idt = np.asarray(IDT[m, hh, vis], dtype=np.float32) if m >= 0 else np.full(len(vis), -1.0, np.float32)
            if (idt >= 0).any():
                top = np.flatnonzero(np.isclose(idt, idt.max()))
                pick = vis[top[np.argmax((t[r, vis[top]] == 1))]] if len(top) > 1 else vis[top[0]]
            else:
                n_fallback += 1
                mt = vis[t[r, vis] == 1]
                pick = mt[0] if len(mt) else vis[0]
            lab[r, c] = pick
            n_rel += 1
            n_same_group += group(NAMES[pick]) == group(acc)
    out["labels"] = lab.astype(np.int8)
    out["ood"] = ood
    out["hidden_cols"] = hid.astype(np.int16)
    np.savez_compressed(d / "matrix_heldout.npz", **out)
    labcells = int((z["labels"] >= 0).sum())
    return dict(sample=sample, hidden=acc, rows_before=n0, rows_after=ng, rows_dropped=int((~keep).sum()),
                rows_merged=int(keep.sum() - ng), reads_before=reads0, reads_dropped=reads_dropped, reads_dropped_within1edit=reads_dropped_near,
                label_cells_relabelled=n_rel, label_cells=int((out["labels"] >= 0).sum()),
                relabel_same_group=n_same_group, relabel_no_hidden_template=n_fallback,
                rows_with_hidden_label=int((ood > 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True); ap.add_argument("--inds-dir", required=True)
    ap.add_argument("--identity", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.3); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    sp = pd.read_csv(a.specs, sep="\t")
    rng = np.random.default_rng(a.seed)
    plan = []
    for split, x in sp.groupby("split", sort=False):
        n = int(round(a.frac * len(x)))
        chosen = set(rng.choice(x["sample"].to_numpy(), n, replace=False))
        for s, par in zip(x["sample"], x["parents"]):
            if s in chosen:
                accs = [p for p in dict.fromkeys(par.split(",")) if p != REF]
                plan.append((s, str(Path(a.inds_dir) / s), str(rng.choice(accs))))
    with Pool(a.workers, initializer=init, initargs=(a.identity,)) as p:
        res = p.map(hide, plan, chunksize=4)
    df = sp[["sample", "split", "cross", "parents"]].merge(pd.DataFrame(res), on="sample", how="left")
    df.to_csv(a.out, sep="\t", index=False)
    h = df[df.hidden.notna()]
    print(f"hidden: {len(h)} of {len(df)} individuals; per split {h.groupby('split').size().to_dict()}")
    print(f"rows dropped {h.rows_dropped.sum() / h.rows_before.sum():.4f}, merged {h.rows_merged.sum() / h.rows_before.sum():.4f}, "
          f"reads dropped {h.reads_dropped.sum() / h.reads_before.sum():.4f} (of which hidden template within 1 edit of a visible "
          f"one: {h.reads_dropped_within1edit.sum() / max(1, h.reads_dropped.sum()):.4f}); label cells relabelled "
          f"{h.label_cells_relabelled.sum() / h.label_cells.sum():.4f}; same species group "
          f"{h.relabel_same_group.sum() / max(1, h.label_cells_relabelled.sum()):.4f}; no hidden template "
          f"{h.relabel_no_hidden_template.sum() / max(1, h.label_cells_relabelled.sum()):.4f}")


if __name__ == "__main__":
    main()
