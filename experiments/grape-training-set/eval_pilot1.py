"""Decode the pilot1 F2-35 x DVIT2027 progeny (32 real libraries, 20 simulated F1s; list = pilot1_batch2/samples.tsv)
with a grape checkpoint and score them exactly as pilot1_batch2 (analyze.py, ibd_rescore.py).

  eval_pilot1.py OUT_DIR --ckpt CKPT [--repo REPO] [--gpu 0] [--broad all61]

Modes: parents4 (the 4 parental haplotypes; inputs reused from pilot1_batch2/<kind>/parents4, the decoder pads the
rest) and the broad mode: all61 (all 61 founders, no select-down, prepared once under model_eval/prep_pilot1) or
chrom (the maize 25-founder select-down, inputs reused from pilot1_batch2).
"""
import argparse, os, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

GRAPE = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
B2 = GRAPE / "pilot1_batch2"; SCRIPTS = GRAPE / "pilot1_decode" / "scripts"; HERE = Path(__file__).resolve().parent
PY = "/local/workdir/zrm22/HackathonJun2026/test_crf_relatedness/.pixi/envs/default/bin/python"
N2M_REPO = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/realdata-wt")
NAMES = pd.read_csv(GRAPE / "training_pilot/calibration/founders.tsv", sep="\t").sort_values("index").founder.tolist()
INPUTS = ("windowed.npy", "map.tsv", "all_founders.txt", "window_founders.npy")


def prep_all61(src, d):
    d.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([PY, str(SCRIPTS / "grape_prepare.py"), str(src), str(d), "--only", ",".join(NAMES)],
                       capture_output=True, text=True)
    if r.returncode:            # e.g. sim00018: no chromosome with >= 64 rows (failed for the maize run too)
        (d / "prepare.err").write_text(r.stderr); return
    log = subprocess.run([PY, str(SCRIPTS / "grape_prepare.py"), str(src), str(d), "--only", ",".join(NAMES)],
                         check=True, capture_output=True, text=True).stdout
    n2m = subprocess.run([PY, str(N2M_REPO / "src/python/crf/ropebwt_npy_to_matrix.py"), "--anchor-dist-npy", "--emit-read-counts",
                          "--npy", str(d / "raw.npy"), "--bins", str(d / "raw.npy.bins.tsv"), "--gametes", str(d / "raw.npy.gametes.tsv"),
                          "--window-size", "512", "--out", str(d / "windowed.npy")], check=True, capture_output=True, text=True).stdout
    (d / "prepare.log").write_text(log); (d / "n2m.log").write_text(n2m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--repo", default=str(HERE.parents[1])); ap.add_argument("--gpu", default="0")
    ap.add_argument("--broad", default="all61", choices=["all61", "chrom"]); ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(B2 / "samples.tsv", sep="\t", header=None, names=["kind", "name", "src"])
    S["src"] = [str((B2 / s).resolve()) for s in S.src]
    S.to_csv(out / "samples.tsv", sep="\t", header=False, index=False)
    prep = GRAPE / "model_eval" / "prep_pilot1"
    todo = [(Path(r.src), prep / r.kind / "all61" / r["name"]) for _, r in S.iterrows()]
    if a.broad == "all61":
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda j: prep_all61(*j), [j for j in todo if not (j[1] / "windowed.npy").exists()
                                                  and not (j[1] / "prepare.err").exists()]))
    dirs = []
    for _, r in S.iterrows():
        for mode in ("parents4", a.broad):
            p = (prep / r.kind / "all61" / r["name"]) if mode == "all61" else (B2 / r.kind / mode / r["name"])
            if not (p / "windowed.npy").exists():
                continue            # input preparation failed (also for the maize run): no calls, skipped by the analysis
            d = out / r.kind / mode / r["name"]; d.mkdir(parents=True, exist_ok=True)
            for f in INPUTS:
                if not (d / f).exists():
                    (d / f).symlink_to(p / f)
            if not (d / "calls.tsv").exists():
                dirs.append(str(d))
    if dirs:
        subprocess.run([PY, str(SCRIPTS / "grape_decode.py"), a.repo, a.ckpt] + dirs, check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu))
    for s in ("pilot1_analyze.py", "pilot1_ibd_rescore.py"):
        r = subprocess.run([PY, str(HERE / s), a.broad], cwd=out, capture_output=True, text=True)
        (out / (s[:-3] + ".log")).write_text(r.stdout + r.stderr)
        print(r.stdout[-4000:], r.stderr[-2000:])


if __name__ == "__main__":
    main()
