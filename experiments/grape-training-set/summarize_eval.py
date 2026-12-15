"""Side-by-side tables for grape model evaluations.

  summarize_eval.py EVAL_ROOT TAG [TAG ...]    -> EVAL_ROOT/summary.md (and prints it)

Each TAG dir holds test_inpanel/scores.tsv, test_hidden/scores.tsv (eval_k61.py) and pilot1/ (eval_pilot1.py:
per_sample.tsv, ibd_rescore.tsv, replicates.json). Missing parts are skipped.
Statistics as the earlier reports: test split = means over individuals; real libraries = medians over the 32;
simulated F1s = means over the 17 with >= 2000 rows (ibd_rescore), switches = medians (analyze).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

root = Path(sys.argv[1]); tags = sys.argv[2:]
out = []
def md(df):
    f = lambda v: f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])
T1, T2, T3, T4 = [], [], [], []
for t in tags:
    d = root / t
    f = d / "test_inpanel" / "scores.tsv"
    if f.exists():
        s = pd.read_csv(f, sep="\t")
        for mode, x in s.groupby("mode"):
            r = dict(model=t, mode=mode, n=len(x), hap_acc=x.hap_acc.mean(), pair_exact=x.pair_exact.mean(),
                     hap_ibd=x.hap_ibd.mean(), pair_ibd=x.pair_ibd.mean())
            for c in ("f1", "bc", "threeway", "self"):
                r[f"hap_{c}"] = x[x.cross == c].hap_acc.mean()
            r.update(sw_called=x.sw_called.mean(), sw_true=x.sw_true.mean(), repeat=x.repeat_exact.mean())
            T1.append(r)
    f = d / "test_hidden" / "scores.tsv"
    if f.exists():
        s = pd.read_csv(f, sep="\t")
        for mode, x in s.groupby("mode"):
            T2.append(dict(model=t, mode=mode, n=len(x), hap_acc=x.hap_acc.mean(), hap_ibd=x.hap_ibd.mean(),
                           pair_exact=x.pair_exact.mean(), hap_acc_visible_rows=x.hap_acc_vis.mean(),
                           hap_acc_hidden_rows=x.hap_acc_ood.mean(), hap_ibd_hidden_rows=x.hap_ibd_ood.mean(),
                           sw_called=x.sw_called.mean(), sw_true=x.sw_true.mean()))
    p = d / "pilot1"
    if (p / "per_sample.tsv").exists():
        D = pd.read_csv(p / "per_sample.tsv", sep="\t"); I = pd.read_csv(p / "ibd_rescore.tsv", sep="\t")
        R = json.load(open(p / "replicates.json"))
        for mode, x in D[D.kind == "real"].groupby("mode"):
            i = I[(I.kind == "real") & (I["mode"] == mode)]
            T3.append(dict(model=t, mode=mode, n=len(x), cross_by_name=x.cross.median(),
                           cross_identical_seq=i.cross_ibd.median() if len(i) else np.nan,
                           sw_F235=x.swa.median(), sw_DVIT=x.swb.median(), repeat=x.rep.median(),
                           wells_T20_18=R[f"{mode}|T20_18_A05"][3], wells_T20_19=R[f"{mode}|T20_19_B05"][3],
                           unrelated_pairs=R[f"{mode}|unrel"][2], cabernet_share=x.shCS.median()))
        for mode, x in D[D.kind == "sim"].groupby("mode"):
            i = I[(I.kind == "sim") & (I["mode"] == mode) & (I.rows >= 2000)]
            T4.append(dict(model=t, mode=mode, n=len(i), hap_acc=i.hap_strict.mean(), hap_identical_seq=i.hap_ibd.mean(),
                           pair_exact=i.pair_strict.mean(), sw_called=(x.swa.median() + x.swb.median()) / 2,
                           sw_true=x.true_sw.median()))
txt = []
for name, T in (("Test split, in-panel individuals", T1), ("Test split, hidden-accession individuals (relabelled truth)", T2),
                ("Real F2-35 x DVIT2027 libraries (medians over 32)", T3), ("Simulated F2-35 x DVIT2027 F1s (17 usable)", T4)):
    if T:
        txt += [f"## {name}", "", md(pd.DataFrame(T)), ""]
(root / "summary.md").write_text("\n".join(txt))
print("\n".join(txt))
