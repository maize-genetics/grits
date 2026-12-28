"""Current-model check on simulated grape individuals, exactly as grape/training_pilot_eval was run.

  eval_model.py OUT_DIR MAP_DIR [MAP_DIR ...] [--gpu 0] [--modes chrom,parents]

Per individual and mode:
  chrom    grape_prepare.py --select chrom            (reference + 24 best-supported founders per chromosome)
  parents  grape_prepare.py --only <true parental haplotypes>   (the individual's 2-4 parental haplotypes)
then ropebwt_npy_to_matrix.py --anchor-dist-npy --emit-read-counts, grape_decode.py with the released checkpoint,
and the scoring of training_pilot_eval/score.py (hap_acc = per-haplotype accuracy against the row labels) plus
the mirror-copy agreement ("repeat", as pilot1_decode/scripts/grape_compare.py) and decoded switches per
chromosome per parent.
MAP_DIR is <individual>/map with ../sim/sim.json (parents) next to it, or a packaged individual directory
(matrix.npz + sim.json), which is first unpacked to OUT_DIR/unpacked/<individual>/{map,sim}.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

GRAPE = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
SCRIPTS = GRAPE / "pilot1_decode" / "scripts"
REPO = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/realdata-wt")
CKPT = "/workdir/shared_files/grits_model/v6cfullfe-stage2B/last.ckpt"
PY = "/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python"
K = 61
acc = lambda n: n.rsplit("-hap", 1)[0]


def parent_haps(sim_json, names):
    s = json.load(open(sim_json))
    haps = []
    for p in s["parents"]:
        haps += [p] if p == "PN40024-T2T" else [p + "-hap1", p + "-hap2"]
    return list(dict.fromkeys(h for h in haps if h in names))


def prepare(map_dir, d, mode):
    d.mkdir(parents=True, exist_ok=True)
    names = pd.read_csv(map_dir / "reads.npy.gametes.tsv", sep="\t").sampleName.tolist()
    cmd = [PY, str(SCRIPTS / "grape_prepare.py"), str(map_dir), str(d)]
    cmd += ["--select", "chrom"] if mode == "chrom" else ["--only", ",".join(parent_haps(map_dir.parent / "sim" / "sim.json", names))]
    log = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    n2m = subprocess.run([PY, str(REPO / "src/python/crf/ropebwt_npy_to_matrix.py"), "--anchor-dist-npy", "--emit-read-counts",
                          "--npy", str(d / "raw.npy"), "--bins", str(d / "raw.npy.bins.tsv"), "--gametes", str(d / "raw.npy.gametes.tsv"),
                          "--window-size", "512", "--out", str(d / "windowed.npy")], check=True, capture_output=True, text=True).stdout
    (d / "n2m.log").write_text(n2m); (d / "prepare.log").write_text(log)


def score(map_dir, d, mode):
    raw = np.load(map_dir / "reads.npy")
    names = [l.strip() for l in open(d / "all_founders.txt")]
    c = pd.read_csv(d / "calls.tsv", sep="\t"); r = c.src_row.to_numpy(); la, lb = raw[r, 3 * K], raw[r, 3 * K + 1]
    g = (la >= 0) & (lb >= 0); c = c[g].copy(); ta = [names[i] for i in la[g]]; tb = [names[i] for i in lb[g]]
    p1, p2 = c.parent1.tolist(), c.parent2.tolist()
    hap = np.array([(2 if sorted([a, b]) == sorted([x, y]) else (1 if (a in (x, y) or b in (x, y)) else 0)) for a, b, x, y in zip(p1, p2, ta, tb)])
    ac = np.array([(2 if sorted([acc(a), acc(b)]) == sorted([acc(x), acc(y)]) else (1 if (acc(a) in (acc(x), acc(y)) or acc(b) in (acc(x), acc(y))) else 0))
                   for a, b, x, y in zip(p1, p2, ta, tb)])
    wf = np.load(d / "window_founders.npy"); kept = set(names[i] for i in wf.ravel())
    ceil = np.mean([(x in kept) + (y in kept) for x, y in zip(ta, tb)]) / 2
    cs = c.sort_values(["contig", "pos", "src_row"]); pr = (cs.parent1 + "|" + cs.parent2).to_numpy(); ct = cs.contig.to_numpy()
    sw = int(((pr[1:] != pr[:-1]) & (ct[1:] == ct[:-1])).sum())
    m = pd.read_csv(d / "map_calls.tsv", sep="\t")
    m["ap"] = ["|".join(sorted([acc(x), acc(y)])) for x, y in zip(m.f1, m.f2)]
    m["ex"] = ["|".join(sorted([x, y])) for x, y in zip(m.f1, m.f2)]
    uu = m[m.use == 1].drop_duplicates("src_row").set_index("src_row"); dd = m[m.use == 0]
    repeat = float((dd.ap.to_numpy() == uu.ap.reindex(dd.src_row).to_numpy()).mean()) if len(dd) else np.nan
    repeat_ex = float((dd.ex.to_numpy() == uu.ex.reindex(dd.src_row).to_numpy()).mean()) if len(dd) else np.nan
    route = open(d / "decode_summary.txt").readline().strip()
    sj = json.load(open(map_dir.parent / "sim" / "sim.json"))
    nchr = c.contig.nunique()
    return dict(mode=mode, sample=map_dir.parent.name, cross=sj["cross"], rows=len(c), pair_exact=100 * (hap == 2).mean(),
                hap_acc=100 * hap.mean() / 2, acc_pair=100 * (ac == 2).mean(), acc_hap=100 * ac.mean() / 2, truth_in_kept=100 * ceil,
                switches=sw, sw_per_chr_per_parent=sw / max(1, nchr) / 2, true_xo=sj["crossovers"], repeat_acc=100 * repeat, repeat_exact=100 * repeat_ex,
                inpanel="in_panel=True" in route)


MATRIX = "matrix.npz"


def unpack(ind, out):
    """Packaged individual (matrix.npz, sim.json) -> out/<ind>/map/reads.npy(+bins, gametes) and out/<ind>/sim/sim.json."""
    import shutil
    ind = Path(ind); d = out / ind.name
    if not (d / "map" / "reads.npy").exists():
        (d / "map").mkdir(parents=True, exist_ok=True); (d / "sim").mkdir(parents=True, exist_ok=True)
        z = np.load(ind / MATRIX)
        raw = np.concatenate([z["counts"].astype(np.int32), z["tern"].astype(np.int32), z["dist"].astype(np.int32),
                              z["labels"].astype(np.int32)], axis=1)
        np.save(d / "map" / "reads.npy", raw)
        pd.DataFrame({"row": np.arange(len(raw)), "contig": z["contigs"][z["contig"]], "bin": z["bin"]}) \
            .to_csv(d / "map" / "reads.npy.bins.tsv", sep="\t", index=False)
        names = pd.read_csv(GRAPE / "training_pilot/calibration/founders.tsv", sep="\t").sort_values("index").founder
        pd.DataFrame({"gameteIndex": range(K), "sampleName": names}).to_csv(d / "map" / "reads.npy.gametes.tsv", sep="\t", index=False)
        shutil.copy(ind / "sim.json", d / "sim" / "sim.json")
    return d / "map"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("maps", nargs="+")
    ap.add_argument("--gpu", default="0"); ap.add_argument("--modes", default="chrom,parents")
    ap.add_argument("--matrix", default="matrix.npz", help="matrix_heldout.npz: score the out-of-panel variant "
                    "against its relabelled truth (hidden founders carry no evidence)")
    a = ap.parse_args()
    global MATRIX
    MATRIX = a.matrix
    out = Path(a.out); modes = a.modes.split(",")
    dirs = []
    maps = [unpack(m, out / "unpacked") if (Path(m) / a.matrix).exists() else Path(m) for m in a.maps]
    for mp in maps:
        for mode in modes:
            d = out / mode / mp.parent.name
            if not (d / "windowed.npy").exists():
                prepare(mp, d, mode)
            dirs.append((mp, d, mode))
    todo = [str(d) for _, d, _ in dirs if not (d / "calls.tsv").exists()]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
    if todo:
        subprocess.run([PY, str(SCRIPTS / "grape_decode.py"), str(REPO), CKPT] + todo, check=True, env=env)
    res = pd.DataFrame([score(mp, d, mode) for mp, d, mode in dirs])
    res.to_csv(out / "scores.tsv", sep="\t", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(res.groupby("mode")[["pair_exact", "hap_acc", "acc_hap", "truth_in_kept", "repeat_acc", "repeat_exact", "sw_per_chr_per_parent", "switches", "true_xo"]]
          .agg(["mean", "min", "max"]).round(2).T.to_string())


if __name__ == "__main__":
    main()
