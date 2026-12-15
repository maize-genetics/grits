"""Grape read log-likelihood table for the likelihood emission (maize supervised-heads lik_table.py, --rows all,
3-state part), and optionally a copy of a checkpoint with it as tern_loglik (maize make_ckpt_A.py, emission part).

  lik_table_grape.py --data ARRAYS/grape_rhampseq_inpanel_train.npy --out lik.json [--ckpt IN --ckpt-out OUT]

l[state] = log P(state | founder is the row's source) - log P(state | not the source), state = DEL/DIV/MATCH,
over every labelled, original (non-mirror, .orig) row of a random sample of training windows. 'Source' = the
founders sharing the lineage (.lin) of the true founder of the haplotype the row's reads mostly came from
(.prov kind, odd = hap B). Add-one smoothing.
"""
import argparse, json
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--windows", type=int, default=20000); ap.add_argument("--k", type=int, default=61)
ap.add_argument("--ckpt"); ap.add_argument("--ckpt-out")
a = ap.parse_args()
K = a.k; base = a.data[:-4]
data = np.load(a.data, mmap_mode="r"); lin = np.load(base + ".lin.npy", mmap_mode="r")
prov = np.load(base + ".prov.npy", mmap_mode="r"); orig = np.load(base + ".orig.npy", mmap_mode="r")
rows = np.sort(np.random.default_rng(0).choice(len(data), min(a.windows, len(data)), replace=False))
src_c = np.zeros(3); non_c = np.zeros(3)
for s in range(0, len(rows), 1000):
    r = rows[s:s + 1000]
    X = np.asarray(data[r]); L = np.asarray(lin[r]).astype(np.int64); P = np.asarray(prov[r]).astype(np.int64)
    ok = (P >= 0) & np.asarray(orig[r])
    hap2 = (P & 7) % 2 == 1
    h = np.where(hap2, X[..., K + 1], X[..., K]).astype(np.int64)
    ok &= (h >= 0) & (h < K)
    lsrc = np.take_along_axis(L, np.clip(h, 0, K - 1)[..., None], -1)
    st = np.clip(X[..., :K].astype(np.int64), -1, 1) + 1
    is_src = (L == lsrc) & ok[..., None]; is_non = (L != lsrc) & ok[..., None]
    src_c += np.bincount(st[is_src], minlength=3); non_c += np.bincount(st[is_non], minlength=3)
s3, n3 = src_c + 1, non_c + 1
lr3 = np.log(s3 / s3.sum()) - np.log(n3 / n3.sum())
json.dump({"tern_loglik": lr3.tolist(), "counts_src": src_c.tolist(), "counts_non": non_c.tolist(),
           "windows": len(rows), "data": a.data, "rows": "DEL/DIV/MATCH"}, open(a.out, "w"), indent=1)
print("tern_loglik DEL/DIV/MATCH:", lr3.round(3), " P(state|src)", (src_c / src_c.sum()).round(4),
      " P(state|non)", (non_c / non_c.sum()).round(4))
if a.ckpt:
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    old = ck["state_dict"]["tern_loglik"].tolist()
    ck["state_dict"]["tern_loglik"] = torch.tensor(lr3, dtype=torch.float32)
    torch.save(ck, a.ckpt_out)
    print(f"{a.ckpt_out}: tern_loglik {np.round(old, 3)} -> {lr3.round(3)}")
