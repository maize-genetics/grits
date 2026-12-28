"""Score any grape checkpoint (maize K=25 or grape K=61) on simulated training_full individuals.

  eval_k61.py OUT_DIR IND_DIR [IND_DIR ...] --ckpt CKPT [--repo REPO] [--modes all,parents] [--matrix matrix.npz] [--gpu 0]

Modes (inputs built as eval_model.py does, grape_prepare.py + ropebwt_npy_to_matrix.py, mirror512 windows):
  chrom    reference + 24 best-supported founders per chromosome (the maize model's 25-founder select-down)
  all      all 61 founders in index order, no select-down (a K=61 model)
  parents  only the individual's parental haplotypes; the decoder pads the other founder columns with no evidence
Decoding: pilot1_decode/scripts/grape_decode.py (the run-sample call: route, homoroute, placedfix_hetdel_hs_peel)
with --repo/--ckpt. Scoring against the row labels of MATRIX (matrix_heldout.npz = relabelled hidden-accession truth):
  hap_acc / pair_exact          per-haplotype accuracy / both haplotypes right, by founder name
  hap_ibd / pair_ibd            the same, counting a founder whose amplicon template at the row's marker is identical
                                to the true founder's as right (template_identity.npy == 1)
  acc_hap                       per-haplotype accuracy at accession level (hap1/hap2 of one accession are one)
  sw_called / sw_true           founder-pair changes along each chromosome's original rows, per chromosome per parent
                                (called; labels), as eval_model.py counts switches
  repeat_exact                  call on a mirror copy == call on its original row
  ood rows                      for matrix_heldout: hap_acc_ood / hap_ibd_ood on rows with a relabelled haplotype
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

GRAPE = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
SCRIPTS = GRAPE / "pilot1_decode" / "scripts"
PY = "/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python"
N2M_REPO = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/realdata-wt")
K = 61
acc = lambda n: n.rsplit("-hap", 1)[0]
NAMES = pd.read_csv(GRAPE / "training_pilot/calibration/founders.tsv", sep="\t").sort_values("index").founder.tolist()
TID = None


def unpack(ind, out, matrix):
    ind = Path(ind); d = out / ind.name
    if not (d / "map" / "true_labels.npy").exists():
        (d / "map").mkdir(parents=True, exist_ok=True); (d / "sim").mkdir(parents=True, exist_ok=True)
        z = np.load(ind / matrix)
        raw = np.concatenate([z["counts"].astype(np.int32), z["tern"].astype(np.int32), z["dist"].astype(np.int32),
                              z["labels"].astype(np.int32)], axis=1)
        np.save(d / "map" / "reads.npy", raw)
        np.save(d / "map" / "marker.npy", z["marker"].astype(np.int64))
        np.save(d / "map" / "ood.npy", z["ood"] if "ood" in z.files else np.zeros(len(raw), np.int8))
        tl = np.load(ind / "matrix.npz")["labels"][z["orig_row"]] if "orig_row" in z.files else z["labels"]
        np.save(d / "map" / "true_labels.npy", tl.astype(np.int64))      # unhidden truth (hidden founder itself)
        pd.DataFrame({"row": np.arange(len(raw)), "contig": z["contigs"][z["contig"]], "bin": z["bin"]}) \
            .to_csv(d / "map" / "reads.npy.bins.tsv", sep="\t", index=False)
        pd.DataFrame({"gameteIndex": range(K), "sampleName": NAMES}).to_csv(d / "map" / "reads.npy.gametes.tsv", sep="\t", index=False)
        (d / "sim" / "sim.json").write_text((ind / "sim.json").read_text())
    return d / "map"


def parent_haps(sim_json):
    s = json.load(open(sim_json)); haps = []
    for p in s["parents"]:
        haps += [p] if p == "PN40024-T2T" else [p + "-hap1", p + "-hap2"]
    return list(dict.fromkeys(h for h in haps if h in NAMES))


def prepare(map_dir, d, mode):
    d.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(SCRIPTS / "grape_prepare.py"), str(map_dir), str(d)]
    cmd += {"chrom": ["--select", "chrom"], "all": ["--only", ",".join(NAMES)],
            "parents": ["--only", ",".join(parent_haps(map_dir.parent / "sim" / "sim.json"))]}[mode]
    log = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    n2m = subprocess.run([PY, str(N2M_REPO / "src/python/crf/ropebwt_npy_to_matrix.py"), "--anchor-dist-npy", "--emit-read-counts",
                          "--npy", str(d / "raw.npy"), "--bins", str(d / "raw.npy.bins.tsv"), "--gametes", str(d / "raw.npy.gametes.tsv"),
                          "--window-size", "512", "--out", str(d / "windowed.npy")], check=True, capture_output=True, text=True).stdout
    (d / "n2m.log").write_text(n2m); (d / "prepare.log").write_text(log)


def score(map_dir, d, mode):
    raw = np.load(map_dir / "reads.npy"); marker = np.load(map_dir / "marker.npy"); ood = np.load(map_dir / "ood.npy")
    names = [l.strip() for l in open(d / "all_founders.txt")]; gi = {n: i for i, n in enumerate(NAMES)}
    c = pd.read_csv(d / "calls.tsv", sep="\t").sort_values(["contig", "pos", "src_row"])
    r = c.src_row.to_numpy(); la, lb = raw[r, 3 * K], raw[r, 3 * K + 1]
    g = (la >= 0) & (lb >= 0) & (la < K) & (lb < K); c = c[g].copy(); r = r[g]
    ta = np.array([gi[names[i]] for i in la[g]]); tb = np.array([gi[names[i]] for i in lb[g]])
    pa = np.array([gi.get(x, -1) for x in c.parent1]); pb = np.array([gi.get(x, -1) for x in c.parent2])
    mk = marker[r]
    def same(f, t):                       # identical template at the row's marker (or the same founder)
        ok = (f == t) & (t >= 0)
        v = (f >= 0) & (mk >= 0) & (t >= 0)
        ok[v] |= TID[mk[v], f[v], t[v]] >= 1.0
        return ok
    hs = np.maximum((pa == ta).astype(int) + (pb == tb), (pa == tb).astype(int) + (pb == ta))
    hi = np.maximum(same(pa, ta).astype(int) + same(pb, tb), same(pa, tb).astype(int) + same(pb, ta))
    A = lambda v: np.array([acc(NAMES[i]) if i >= 0 else "NA" for i in v])
    aa, ab, at, bt = A(pa), A(pb), A(ta), A(tb)
    ha = np.maximum((aa == at).astype(int) + (ab == bt), (aa == bt).astype(int) + (ab == at))
    ct = c.contig.to_numpy(); nchr = len(set(ct))
    def sw(x, y):
        p = np.minimum(x, y) * 1000 + np.maximum(x, y)
        return int(((p[1:] != p[:-1]) & (ct[1:] == ct[:-1])).sum())
    m = pd.read_csv(d / "map_calls.tsv", sep="\t"); m["ex"] = ["|".join(sorted([x, y])) for x, y in zip(m.f1, m.f2)]
    uu = m[m.use == 1].drop_duplicates("src_row").set_index("src_row"); dd = m[m.use == 0]
    rep = float((dd.ex.to_numpy() == uu.ex.reindex(dd.src_row).to_numpy()).mean()) if len(dd) else np.nan
    sj = json.load(open(map_dir.parent / "sim" / "sim.json"))
    o = ood[r] > 0
    tl = np.load(map_dir / "true_labels.npy")[r] if (map_dir / "true_labels.npy").exists() else None
    if tl is not None:                    # identical template to the TRUE (possibly hidden) founder: relabel-independent
        hu = np.maximum(same(pa, tl[:, 0]).astype(int) + same(pb, tl[:, 1]), same(pa, tl[:, 1]).astype(int) + same(pb, tl[:, 0]))
    route = open(d / "decode_summary.txt").readline().strip()
    return dict(mode=mode, sample=map_dir.parent.name, cross=sj["cross"], rows=len(c), hap_acc=100 * hs.mean() / 2, pair_exact=100 * (hs == 2).mean(),
                hap_ibd=100 * hi.mean() / 2, pair_ibd=100 * (hi == 2).mean(), acc_hap=100 * ha.mean() / 2,
                sw_called=sw(pa, pb) / nchr / 2, sw_true=sw(ta, tb) / nchr / 2, true_xo_sim=sj["crossovers"], repeat_exact=100 * rep,
                ood_rows=int(o.sum()), hap_acc_ood=100 * hs[o].mean() / 2 if o.any() else np.nan,
                hap_ibd_ood=100 * hi[o].mean() / 2 if o.any() else np.nan,
                hap_acc_vis=100 * hs[~o].mean() / 2 if (~o).any() else np.nan,
                hap_ibd_truefounder=100 * hu.mean() / 2 if tl is not None else np.nan,
                hap_ibd_truefounder_ood=100 * hu[o].mean() / 2 if tl is not None and o.any() else np.nan, uncalled=int((pa < 0).sum() + (pb < 0).sum()), route=route)


def main():
    global TID
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("inds", nargs="+")
    ap.add_argument("--ckpt"); ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--gpu", default="0"); ap.add_argument("--modes", default="all,parents")
    ap.add_argument("--matrix", default="matrix.npz"); ap.add_argument("--unpacked", default=None,
                    help="shared unpack dir (default OUT/unpacked)")
    ap.add_argument("--prep", default=None, help="shared dir of prepared (model-independent) inputs, default OUT")
    ap.add_argument("--jobs", type=int, default=12, help="parallel input preparations (CPU)")
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--scores-name", default="scores.tsv", help="e.g. scores_smooth.tsv to rescore existing calls "
                    "against another truth (--matrix matrix_heldout_s.npz with its own --unpacked dir)")
    a = ap.parse_args()
    out = Path(a.out); modes = a.modes.split(","); out.mkdir(parents=True, exist_ok=True)
    TID = np.load(GRAPE / "training_full/template_identity.npy").astype(np.float32)
    up = Path(a.unpacked) if a.unpacked else out / "unpacked"
    maps = [unpack(i, up, a.matrix) for i in a.inds]
    prep = Path(a.prep) if a.prep else out
    jobs = [(mp, prep / mode / mp.parent.name, mode) for mp in maps for mode in modes]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda j: prepare(*j), [j for j in jobs if not (j[1] / "windowed.npy").exists()]))
    if a.prep_only:
        return
    dirs = []
    for mp, p, mode in jobs:
        d = out / mode / mp.parent.name
        if d != p:
            d.mkdir(parents=True, exist_ok=True)
            for f in ("windowed.npy", "map.tsv", "all_founders.txt", "window_founders.npy"):
                if not (d / f).exists():
                    (d / f).symlink_to(p / f)
        dirs.append((mp, d, mode))
    todo = [str(d) for _, d, _ in dirs if not (d / "calls.tsv").exists()]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
    if todo:
        subprocess.run([PY, str(SCRIPTS / "grape_decode.py"), a.repo, a.ckpt] + todo, check=True, env=env)
    res = pd.DataFrame([score(mp, d, mode) for mp, d, mode in dirs])
    res.to_csv(out / a.scores_name, sep="\t", index=False, float_format="%.3f")
    cols = ["hap_acc", "pair_exact", "hap_ibd", "pair_ibd", "acc_hap", "sw_called", "sw_true", "repeat_exact", "hap_acc_ood", "hap_ibd_ood",
            "hap_ibd_truefounder", "hap_ibd_truefounder_ood"]
    pd.set_option("display.width", 250)
    print(res.groupby("mode")[cols].mean().round(2).T.to_string())
    print(res.groupby(["mode", "cross"])[["hap_acc", "hap_ibd", "pair_exact"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
