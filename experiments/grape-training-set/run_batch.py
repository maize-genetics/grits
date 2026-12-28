"""Simulate + refmap a batch of individuals with a worker pool; resumable via per-individual done markers.

  run_batch.py --specs specs.tsv --params params.json --out OUT_DIR [--workers 8] [--threads 4] [--keep-reads]
               [--post package]   (run package_one.py's per-individual compaction after mapping)

specs.tsv columns: sample seed cross parents(comma list) profile total_reads
Per individual OUT_DIR/<sample>/: sim/ (truth.bed, marker_truth.tsv, sim.json), map/ (refmap outputs), DONE.
A log line per individual goes to OUT_DIR/progress.tsv (sample, seconds sim, seconds refmap, reads).
"""
import argparse, json, os, subprocess, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simulate_grape as sg

CAL, EFF, PAR, ARGS = None, None, None, None


def init(calib_dir, params, args):
    global CAL, EFF, PAR, ARGS
    CAL = sg.Calib(calib_dir, args.min_profile_reads, args.min_profile_markers)
    p = dict(sg.DEFAULT_PARAMS); p.update(params)
    EFF = CAL.efficiency(p)
    PAR, ARGS = params, args


def one(spec):
    out = Path(ARGS.out) / spec["sample"]
    if (out / "DONE").exists():
        return spec["sample"], "skip", 0, 0, 0
    while ARGS.pause_file and Path(ARGS.pause_file).exists():
        time.sleep(30)
    try:
        t0 = time.time()
        params = dict(PAR)
        if spec.get("total_reads") and spec["total_reads"] > 0:
            params["total_reads"] = int(spec["total_reads"])
        if "cm_per_mb" in spec and spec["cm_per_mb"] == spec["cm_per_mb"]:
            params["cm_per_mb"] = float(spec["cm_per_mb"])
        s = sg.sim_individual(CAL, EFF, dict(sample=spec["sample"], seed=int(spec["seed"]), cross=spec["cross"],
                                             parents=spec["parents"].split(","), profile=int(spec["profile"])),
                              params, out / "sim")
        t1 = time.time()
        env = dict(os.environ, PERREAD="1")
        subprocess.run([str(HERE / "refmap_one.sh"), str(out / "sim" / "reads.fa"), str(out / "sim" / "truth.bed"),
                        str(out / "map"), str(ARGS.threads)], check=True, env=env)
        t2 = time.time()
        if ARGS.post:
            subprocess.run([sys.executable, str(HERE / "package_one.py"), str(out)], check=True)
        t3 = time.time()
        if not ARGS.keep_reads:
            (out / "sim" / "reads.fa").unlink(missing_ok=True)
        (out / "DONE").write_text(json.dumps(dict(sim_s=t1 - t0, refmap_s=t2 - t1, post_s=t3 - t2, reads=s["n_reads"])))
        return spec["sample"], "ok", t1 - t0, t2 - t1, s["n_reads"]
    except Exception:
        (out).mkdir(parents=True, exist_ok=True)
        (out / "FAILED").write_text(traceback.format_exc())
        return spec["sample"], "FAILED", 0, 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True); ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default="/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape/training_pilot/calibration")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--keep-reads", action="store_true"); ap.add_argument("--post", default=None)
    ap.add_argument("--min-profile-reads", type=int, default=20000)
    ap.add_argument("--min-profile-markers", type=int, default=1500)
    ap.add_argument("--pause-file", default=None, help="while this file exists, workers wait before starting a new individual")
    a = ap.parse_args()
    specs = pd.read_csv(a.specs, sep="\t").to_dict("records")
    params = json.load(open(a.params))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    todo = [s for s in specs if not (Path(a.out) / s["sample"] / "DONE").exists()]
    print(f"{len(specs)} specs, {len(todo)} to do, workers={a.workers} threads={a.threads}", flush=True)
    log = open(Path(a.out) / "progress.tsv", "a")
    with Pool(a.workers, initializer=init, initargs=(a.calib, params, a)) as pool:
        for r in pool.imap_unordered(one, todo):
            log.write("\t".join(map(str, r + (time.strftime("%H:%M:%S"),))) + "\n"); log.flush()
            if r[1] == "FAILED":
                print("FAILED", r[0], flush=True)
    print("batch finished", flush=True)


if __name__ == "__main__":
    main()
