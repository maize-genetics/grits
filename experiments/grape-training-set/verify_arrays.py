"""Verify the packaged arrays.

  verify_arrays.py OUT_DIR [--n 3]

1. For --n random individuals per split and variant, rebuild the individual's windows independently through
   pilot1_decode/scripts/grape_prepare.py (--only all 61 founders) + src/python/crf/ropebwt_npy_to_matrix.py and
   require byte equality with the packaged windows, the use mask and the row index.
2. Sidecar shapes/dtypes/value ranges; ood == 0 for in-panel; hidden columns carry pad encoding in heldout30.
3. Smoke test with train_diploid_indel.py's own classes: IndelDiploidAffinityDataset (G=1) items, then one
   tie-aware training step of a small GRITSCRFDiploidIndel(num_parents=61) on CPU (loss must be finite).
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
GRAPE = Path("/local/workdir/zrm22/HackathonJun2026/grits_workdir/grape")
K, W = 61, 512


def rebuild(npz, names, td):
    z = np.load(npz)
    raw = np.concatenate([z["counts"].astype(np.int32), z["tern"].astype(np.int32), z["dist"].astype(np.int32),
                          z["labels"].astype(np.int32)], axis=1)
    m = td / "map"; m.mkdir(parents=True, exist_ok=True)
    np.save(m / "reads.npy", raw)
    pd.DataFrame({"row": np.arange(len(raw)), "contig": z["contigs"][z["contig"]], "bin": z["bin"]}).to_csv(m / "reads.npy.bins.tsv", sep="\t", index=False)
    pd.DataFrame({"gameteIndex": range(K), "sampleName": names}).to_csv(m / "reads.npy.gametes.tsv", sep="\t", index=False)
    subprocess.run([sys.executable, str(GRAPE / "pilot1_decode/scripts/grape_prepare.py"), str(m), str(td / "p"), "--only", ",".join(names)],
                   check=True, capture_output=True)
    subprocess.run([sys.executable, str(REPO / "src/python/crf/ropebwt_npy_to_matrix.py"), "--anchor-dist-npy", "--emit-read-counts",
                    "--npy", str(td / "p/raw.npy"), "--bins", str(td / "p/raw.npy.bins.tsv"), "--gametes", str(td / "p/raw.npy.gametes.tsv"),
                    "--window-size", "512", "--out", str(td / "p/w.npy")], check=True, capture_output=True)
    return np.load(td / "p/w.npy"), pd.read_csv(td / "p/map.tsv", sep="\t")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out); arr = out / "arrays"
    names = pd.read_csv(GRAPE / "training_pilot/calibration/founders.tsv", sep="\t").sort_values("index").founder.tolist()
    rng = np.random.default_rng(0)
    hp = pd.read_csv(out / "heldout_plan.tsv", sep="\t").set_index("sample")
    report = {}
    for variant in ["inpanel", "heldout30"]:
        for split in ["train", "validation", "test"]:
            name = f"grape_rhampseq_{variant}_{split}"
            X = np.load(arr / f"{name}.npy", mmap_mode="r")
            inds = pd.read_csv(arr / f"{name}.individuals.tsv", sep="\t")
            sc = {s: np.load(arr / f"{name}.{s}.npy", mmap_mode="r") for s in ["orig", "use", "rowidx", "prov", "lin", "ood", "ind"]}
            N = len(X)
            assert X.dtype == np.int8 and X.shape[1:] == (W, 3 * K + 2), X.shape
            for s, v in sc.items():
                assert len(v) == N, (name, s)
            assert inds.windows.sum() == N and np.array_equal(np.asarray(sc["ind"]), np.repeat(np.arange(len(inds)), inds.windows))
            # pick individuals: for heldout30 prefer hidden ones
            cand = inds.index.to_numpy()
            if variant == "heldout30":
                hid = inds["sample"].map(hp.hidden).notna().to_numpy()
                cand = cand[hid]
            picks = rng.choice(cand, min(a.n, len(cand)), replace=False)
            ok = []
            for i in picks:
                smp = inds["sample"][i]; d = out / "individuals" / smp
                npz = d / ("matrix_heldout.npz" if variant == "heldout30" and (d / "matrix_heldout.npz").exists() else "matrix.npz")
                w0, nw = int(inds.first_window[i]), int(inds.windows[i])
                (out / ".verify_tmp").mkdir(exist_ok=True)
                with tempfile.TemporaryDirectory(dir=out / ".verify_tmp") as td:
                    ref, mp = rebuild(npz, names, Path(td))
                eq = np.array_equal(ref, np.asarray(X[w0:w0 + nw]))
                eq_use = np.array_equal(mp.use.to_numpy().astype(bool), np.asarray(sc["use"][w0:w0 + nw]).ravel())
                eq_row = np.array_equal(mp.src_row.to_numpy(), np.asarray(sc["rowidx"][w0:w0 + nw]).ravel())
                extra = True
                if variant == "heldout30":
                    hc = np.load(npz)["hidden_cols"]
                    x = np.asarray(X[w0:w0 + nw])
                    extra = bool((x[..., hc] == 0).all() and (x[..., K + 2 + hc] == -1).all() and (x[..., 2 * K + 2 + hc] == 0).all()
                                 and not np.isin(x[..., K:K + 2], hc).any() and (np.asarray(sc["ood"][w0:w0 + nw]) > 0).any())
                ok.append(bool(eq and eq_use and eq_row and extra))
            if variant == "inpanel":
                assert int(np.asarray(sc["ood"]).max()) == 0
            report[name] = dict(windows=N, individuals=len(inds), checked=[str(inds["sample"][i]) for i in picks], all_equal=all(ok),
                                label_unknown_share=float((np.asarray(X[:2000, :, K:K + 2]) == K).mean()),
                                ood_rows_share=float((np.asarray(sc["ood"]) > 0).mean()), orig_share=float(np.asarray(sc["orig"]).mean()))
            print(name, report[name], flush=True)
            assert all(ok), name
    # smoke test with the training code
    sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO))
    import torch
    from python.crf.train_diploid_indel import IndelDiploidAffinityDataset, GRITSCRFDiploidIndel, individual_affinity_target
    name = "grape_rhampseq_heldout30_validation"
    X = np.load(arr / f"{name}.npy", mmap_mode="r"); L = np.load(arr / f"{name}.lin.npy", mmap_mode="r")
    P = np.load(arr / f"{name}.prov.npy", mmap_mode="r"); O = np.load(arr / f"{name}.ood.npy", mmap_mode="r")
    sel = np.arange(8)
    ds = IndelDiploidAffinityDataset(np.asarray(X[sel]), K, 1, np.asarray(L[sel]), prov=np.asarray(P[sel]), ood=np.asarray(O[sel]))
    batch = {k: torch.stack([ds[i][k] for i in range(4)]) for k in ds[0]}
    torch.manual_seed(0)
    model = GRITSCRFDiploidIndel(num_parents=K, d_model=32, n_heads=4, n_layers=1, founder_affinity=True, tie_aware_loss=True)
    loss, crf, *_ = model._step(batch)
    print("smoke: item keys", sorted(ds[0].keys()), "| tie-aware loss on 4 windows:", float(loss), flush=True)
    assert np.isfinite(float(loss))
    report["smoke_loss"] = float(loss)
    json.dump(report, open(out / "verify_report.json", "w"), indent=1)
    (out / ".verify_tmp").rmdir()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
