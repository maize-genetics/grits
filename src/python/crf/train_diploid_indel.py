"""
Indel-aware diploid training — ternary+distance ("2K+2") input format.

New model line, not an upgrade of GRITSCRFDiploid: the input representation
is materially different (2 channels per cell instead of 1, with different
semantics — see experiments/simulator-indels/TRAINING_PLAN.md §1), so this
gets its own training script, its own LightningModule (GRITSCRFDiploidIndel),
and its own checkpoint lineage. diploid-affinity-sim512-h3 stays deployed and
untouched — a comparison target, not a checkpoint this script ever loads.

Data layout (experiments/simulator-indels/PLAN.md §2.3), width 2K+2:
    cols 0:K      ternary read-sharing state per founder, {-1,0,1} =
                  deletion/diverged/match relative to reference (producer may
                  also emit TERN_PAD=-2 on the rare short-window edge case)
    col  K        H1 founder label (0..K-1, or LABEL_PAD=-1 if unlabeled)
    col  K+1      H2 founder label (0..K-1, or LABEL_PAD=-1 if unlabeled)
    cols K+2:2K+2 distance to nearest reference anchor per founder, int8
                  log-coded (DIST_PAD=-1 = no anchor, else 0..DIST_SAT-1)

The TERN_*/DIST_*/LABEL_PAD constants below are literal copies of the
producer's contract (simulate_alleles.py, branch simulator-indel-modeling),
not an import from that file: this script's worktree branches off that
file's last-committed state, which predates those constants landing there —
importing them would create a runtime dependency on a file that is actively
being edited by a parallel effort. Keep these values in sync with
simulate_alleles.py's own TERN_DEL/TERN_DIV/TERN_MATCH/TERN_PAD/DIST_PAD/
DIST_SAT/LABEL_PAD/DIST_LOG_SCALE block once both land on the same branch.

Usage:
    pixi run -- python src/python/crf/train_diploid_indel.py \
        --data /workdir/esb33/data/training/sim_diploid_indel.npy \
        --time-local-emis --lr 1e-4 --warmup-steps 500 --precision bf16-mixed \
        --max-epochs 5 --run-name diploid-indel-pair
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

torch.set_float32_matmul_precision("medium")
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import Dataset, DataLoader

from python.crf.train_crf import IndelFounderPathEncoder
from python.crf.crf_kernels import _dcrf_marginal, _dcrf_nll, _dcrf_viterbi, build_pair_tables
from python.crf.train_diploid import _estimate_inbreeding_coef_batch, _founder_affinity, homo_scale_from_affinity
from python.crf.callbacks import EMACallback
from python.crf import wholechrom_fast as _wcf

try:                                   # row loops of whole-chromosome decodes (millions of rows): compiled on CPU
    import numba as _numba
except ImportError:                    # pragma: no cover
    _numba = None

LONG_ROWS = 4096                       # sequences longer than this run the integer row loops below on the CPU


def _np_backtrace(bp, last):
    """[B,T] int64 Viterbi path from backpointers bp [T-1,B,S] (numpy int) and last-row states last [B]."""
    T1, B, _S = bp.shape
    out = np.empty((B, T1 + 1), np.int64)
    for b in range(B):
        cur = last[b]
        out[b, T1] = cur
        for t in range(T1 - 1, -1, -1):
            cur = bp[t, b, cur]
            out[b, t] = cur
    return out


def _np_phase(lo, hi):
    """phase_pair_path on numpy [B,T] arrays (same rule, integer only)."""
    B, T = lo.shape
    a = np.empty_like(lo); b = np.empty_like(hi)
    for i in range(B):
        a[i, 0] = lo[i, 0]; b[i, 0] = hi[i, 0]
        for t in range(1, T):
            l, h, pa, pb = lo[i, t], hi[i, t], a[i, t - 1], b[i, t - 1]
            if not (l == pa or h == pb) and (h == pa or l == pb):
                a[i, t] = h; b[i, t] = l
            else:
                a[i, t] = l; b[i, t] = h
    return a, b


if _numba is not None:
    _np_backtrace = _numba.njit(cache=False)(_np_backtrace)
    _np_phase = _numba.njit(cache=False)(_np_phase)

# --- Indel-mode sentinels, mirroring simulate_alleles.py's contract -------
TERN_DEL, TERN_DIV, TERN_MATCH, TERN_PAD = -1, 0, 1, -2
DIST_PAD = -1
DIST_SAT = 127
LABEL_PAD = -1


# --------------------------------------------------------------------------- #
#  Dataset                                                                     #
# --------------------------------------------------------------------------- #

class IndelDiploidDataset(Dataset):
    """(N,T,2K+2 or 3K+2): cols 0:K ternary, col K=H1, col K+1=H2, cols
    K+2:2K+2 distance, optional cols 2K+2:3K+2 real per-cell read-support
    count (experiments/depth-confidence-fix/ -- --emit-read-counts on
    either producer). Width is checked per-item from the data itself, not
    a constructor flag, so old (2K+2) and new (3K+2) files are both
    transparently supported -- "count" is simply absent from the returned
    dict for old data, and GRITSCRFDiploidIndel.forward already treats a
    missing count as "no signal" (matches its zero-initialized count_proj).
    Returns the (ternary,distance[,count]) feature window plus the two
    haplotype labels. Unlike PreWindowedDiploidDataset's np.clip(label,0,K)
    (which wrongly maps LABEL_PAD=-1 onto founder 0), unlabeled positions are
    explicitly remapped to the null-founder index K, matching the convention
    ropebwt_npy_to_matrix.py already uses for real data (gA[gA<0]=K)."""
    def __init__(self, data, num_parents=24, lin=None):
        self.data = data
        self.K = num_parents
        self.lin = lin          # [N,T,K] ancestral lineage per founder at each row (--tie-aware-loss)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        K = self.K
        tern = row[:, :K].astype(np.float32)
        dist = row[:, K + 2:2 * K + 2].astype(np.float32)
        feats = torch.tensor(np.stack([tern, dist], axis=-1), dtype=torch.float32)  # [T,K,2]
        h1_raw = row[:, K].astype(np.int64)
        h2_raw = row[:, K + 1].astype(np.int64)
        h1 = np.where(h1_raw < 0, K, h1_raw)
        h2 = np.where(h2_raw < 0, K, h2_raw)
        out = {"input_embeds": feats,
               "h1": torch.tensor(h1, dtype=torch.long),
               "h2": torch.tensor(h2, dtype=torch.long)}
        if row.shape[-1] >= 3 * K + 2:
            count = row[:, 2 * K + 2:3 * K + 2].astype(np.float32)
            out["count"] = torch.tensor(count, dtype=torch.float32)
        if self.lin is not None:
            out["lin"] = torch.tensor(np.asarray(self.lin[idx], dtype=np.int64))
        return out


def _check_width(path, data, num_parents):
    K = num_parents
    if data.shape[-1] not in (2 * K + 2, 3 * K + 2):
        raise ValueError(f"{path}: expected width {2 * K + 2} (2K+2) or "
                         f"{3 * K + 2} (3K+2, with read-support counts) for "
                         f"K={K}, got {data.shape[-1]}")


def make_indel_diploid_splits(path, num_parents, val_frac, test_frac, limit_n=0):
    """Same deterministic head-slice split as train_diploid.make_diploid_splits,
    applied to the 2K+2 layout."""
    data = np.load(path, allow_pickle=True, mmap_mode="r")
    _check_width(path, data, num_parents)
    if limit_n and limit_n < len(data):
        data = data[:limit_n]
    N = len(data)
    n_test = int(N * test_frac)
    n_val = int(N * val_frac)
    n_tr = N - n_val - n_test
    mk = lambda a: IndelDiploidDataset(a, num_parents)
    print(f"IndelDiploid {Path(path).name}: N={N:,} cols={data.shape[-1]}  "
          f"train={n_tr:,} val={n_val:,} test={n_test:,}")
    return mk(data[:n_tr]), mk(data[n_tr:n_tr + n_val]), mk(data[n_tr + n_val:])


def _het_scale_indel(feats_block, het_inbred, het_outbred):
    """Same Jaccard-of-adjacent-match-sets proxy as train_diploid._het_scale,
    computed over the MATCH view (ternary==1) — bit-identical arithmetic to
    the existing binary path, since ternary==1 IS today's binary presence
    (verified against PHG-Ropewalk's rb3_lift_ternary_state). Only the two
    calibration endpoints are parameterized rather than hardcoded: the
    simulator now models coverage/deletions, which shifts this proxy's
    distribution even though the definition of "supported" hasn't changed."""
    a, b = feats_block[:, :-1], feats_block[:, 1:]
    inter = (a * b).sum(-1)
    uni = ((a + b) > 0).sum(-1)
    jac = np.where(uni > 0, inter / np.maximum(uni, 1), 1.0)
    het = float((1.0 - jac).mean())
    return float(np.clip((het - het_inbred) / (het_outbred - het_inbred), 0.0, 1.0))


class IndelDiploidIndividualDataset(IndelDiploidDataset):
    """IndelDiploidDataset + a per-individual adaptive homozygous-penalty
    scale, from the genome-wide het proxy over the MATCH view (ternary==1).
    Windows grouped in blocks of G, mirroring DiploidIndividualDataset."""
    def __init__(self, data, num_parents, windows_per_individual,
                 het_inbred=0.23, het_outbred=0.50, lin=None):
        super().__init__(data, num_parents, lin)
        G = windows_per_individual
        if len(data) % G:
            raise ValueError(f"rows {len(data)} not divisible by windows/ind {G}")
        self.G = G
        tern = np.asarray(data[:, :, :num_parents])
        M = (tern == TERN_MATCH).astype(np.float32).reshape(
            len(data) // G, G, data.shape[1], num_parents)
        self.scale = np.array(
            [_het_scale_indel(M[i], het_inbred, het_outbred) for i in range(len(M))],
            dtype=np.float32)
        print(f"IndelDiploid(individual) het_scale: mean={self.scale.mean():.4f} "
              f"std={self.scale.std():.4f} min={self.scale.min():.4f} "
              f"max={self.scale.max():.4f}  (het_inbred={het_inbred}, "
              f"het_outbred={het_outbred} — recalibrate once real indel-mode "
              f"data's distribution is known, TRAINING_PLAN.md §3)")

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        out["homo_scale"] = torch.tensor(self.scale[idx // self.G], dtype=torch.float32)
        return out


def individual_split_rows(n_ind, G, val_frac, test_frac, seed=0, legacy_tail=False):
    """Row indices (train, val, test) for an individual-aligned split. Whole
    individuals (blocks of G windows) go to one split. Seeded shuffle by
    default: every training .npy is a file-order concatenation of inbred and
    outbred blocks, so the old tail split (legacy_tail=True) gave val/test a
    single individual type -- 100% het for lowrate/regionfix, 100%
    homozygous for heldout_augment -- making val_pair_acc (and checkpoint
    selection) one-class. Indices are sorted within each split so memmap
    reads stay sequential."""
    n_test = int(n_ind * test_frac)
    n_val = int(n_ind * val_frac)
    n_tr = n_ind - n_val - n_test
    order = (np.arange(n_ind) if legacy_tail
             else np.random.default_rng(seed).permutation(n_ind))
    to_rows = lambda ids: (np.sort(ids)[:, None] * G + np.arange(G)).ravel()
    return (to_rows(order[:n_tr]), to_rows(order[n_tr:n_tr + n_val]),
            to_rows(order[n_tr + n_val:]))


def _load_lineage(lin_path, data):
    if lin_path is None:
        return None
    lin = np.load(lin_path, mmap_mode="r")
    if lin.shape[1] != data.shape[1] or len(lin) < len(data):
        raise ValueError(f"{lin_path}: shape {lin.shape} does not match data rows {data.shape[:2]}")
    return lin[:len(data)]


def make_indel_diploid_individual_splits(path, num_parents, val_frac, test_frac, G,
                                         het_inbred=0.23, het_outbred=0.50, limit_n=0,
                                         split_seed=0, legacy_tail_split=False, lin_path=None):
    data = np.load(path, allow_pickle=True, mmap_mode="r")
    _check_width(path, data, num_parents)
    if limit_n:
        data = data[:(limit_n // G) * G]
    N = len(data)
    n_ind = N // G
    splits = individual_split_rows(n_ind, G, val_frac, test_frac, split_seed, legacy_tail_split)
    lin = _load_lineage(lin_path, data)
    mk = lambda rows: IndelDiploidIndividualDataset(data[rows], num_parents, G,
                                                    het_inbred, het_outbred,
                                                    None if lin is None else lin[rows])
    print(f"IndelDiploid(individual) {Path(path).name}: N={N:,} individuals={n_ind} "
          f"train={len(splits[0]):,} val={len(splits[1]):,} test={len(splits[2]):,} "
          f"split={'legacy-tail' if legacy_tail_split else f'shuffled(seed={split_seed})'}")
    return tuple(mk(r) for r in splits)


class IndelDiploidAffinityDataset(IndelDiploidDataset):
    """IndelDiploidDataset + a per-individual founder-affinity ext_emb [K,2],
    from train_diploid._founder_affinity (reused verbatim, bit-identical — it
    has no calibration constants to shift, just mean/centered-mean over the
    MATCH view) attached to every window of the individual."""
    def __init__(self, data, num_parents, windows_per_individual, lin=None,
                 train_homo_scale=False, prov=None, aff_target=None, aff_pred=None, ood=None,
                 rmask=None):
        super().__init__(data, num_parents, lin)
        self.rmask = rmask                # [N,T] bool loss row mask (--row-mask), None = all rows
        self.prov = prov                  # [N,T] int8 row provenance (--supervised-heads)
        self.ood = ood                    # [N,T] int8 held-out sidecar (bit 0/1: hap1/hap2 hidden)
        self.aff_target = aff_target      # [N/G,K] per-individual or [N,K] per-window affinity
        self.aff_pred = aff_pred          # [N/G,K] pooled affinity-head prediction (stage2)
        G = windows_per_individual
        if len(data) % G:
            raise ValueError(f"rows {len(data)} not divisible by windows/ind {G}")
        self.G = G
        tern = np.asarray(data[:, :, :num_parents])
        M = (tern == TERN_MATCH).astype(np.float32).reshape(
            len(data) // G, G, data.shape[1], num_parents)
        self.affinity = np.stack(
            [_founder_affinity(M[i]) for i in range(len(M))]).astype(np.float32)
        # --train-homo-scale: the individual's true kind as its homozygous-penalty scale
        # (0 = inbred, every labelled row h1==h2; 1 = hybrid), the same 0/1 the router
        # applies at inference. Without it the full homo_penalty hits inbreds too.
        self.homo_scale = None
        if train_homo_scale:
            h = np.asarray(data[:, :, num_parents:num_parents + 2]).reshape(len(M), -1, 2)
            lab = (h[..., 0] >= 0) & (h[..., 1] >= 0)
            het = ((h[..., 0] != h[..., 1]) & lab).any(1)
            self.homo_scale = het.astype(np.float32)

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        out["ext_emb"] = torch.tensor(self.affinity[idx // self.G], dtype=torch.float32)
        if self.homo_scale is not None:
            out["homo_scale"] = torch.tensor(self.homo_scale[idx // self.G], dtype=torch.float32)
        if self.prov is not None:
            out["prov"] = torch.tensor(np.asarray(self.prov[idx], dtype=np.int64))
        if self.ood is not None:
            out["ood"] = torch.tensor(np.asarray(self.ood[idx], dtype=np.int64))
        if self.rmask is not None:
            out["rmask"] = torch.tensor(np.asarray(self.rmask[idx], dtype=bool))
        if self.aff_target is not None:
            j = idx if len(self.aff_target) == len(self.data) else idx // self.G
            out["aff_target"] = torch.tensor(self.aff_target[j], dtype=torch.float32)
        if self.aff_pred is not None:
            out["aff_pred"] = torch.tensor(self.aff_pred[idx // self.G], dtype=torch.float32)
        return out


def individual_affinity_target(data, lin, num_parents, G):
    """[N/G,K] float32: per individual, the fraction of its labelled rows where founder f is
    lineage-equivalent (same ancestral lineage at the row) to one of the two true founders."""
    K = num_parents
    n_ind = len(data) // G
    out = np.zeros((n_ind, K), dtype=np.float32)
    for i in range(n_ind):
        lab = np.asarray(data[i * G:(i + 1) * G, :, K:K + 2]).astype(np.int64)    # [G,T,2]
        L = np.asarray(lin[i * G:(i + 1) * G]).astype(np.int64)                  # [G,T,K]
        real = (lab[..., 0] >= 0) & (lab[..., 1] >= 0)
        h1, h2 = np.clip(lab[..., 0], 0, K - 1), np.clip(lab[..., 1], 0, K - 1)
        l1 = np.take_along_axis(L, h1[..., None], -1)
        l2 = np.take_along_axis(L, h2[..., None], -1)
        mem = ((L == l1) | (L == l2)) & real[..., None]
        out[i] = mem.sum((0, 1)) / max(1, real.sum())
    return out


def make_indel_diploid_affinity_splits(path, num_parents, val_frac, test_frac, G, limit_n=0,
                                       split_seed=0, legacy_tail_split=False, lin_path=None,
                                       train_homo_scale=False, prov_path=None, aff_targets=False,
                                       aff_pred_path=None, aff_target_scope="individual", ood_path=None,
                                       rmask_path=None):
    """Individual-aligned split, same boundaries as
    make_indel_diploid_individual_splits (mirrors train_diploid.py's
    make_diploid_affinity_splits intent)."""
    data = np.load(path, allow_pickle=True, mmap_mode="r")
    _check_width(path, data, num_parents)
    if limit_n:
        data = data[:(limit_n // G) * G]
    N = len(data)
    n_ind = N // G
    splits = individual_split_rows(n_ind, G, val_frac, test_frac, split_seed, legacy_tail_split)
    lin = _load_lineage(lin_path, data)
    prov = None if prov_path is None else np.load(prov_path, mmap_mode="r")[:N]
    aff_pred = None if aff_pred_path is None else np.load(aff_pred_path)[:n_ind]
    ood = None if ood_path is None else np.load(ood_path, mmap_mode="r")[:N]
    rmask = None if rmask_path is None else np.load(rmask_path, mmap_mode="r")[:N]

    def mk(rows):
        ids = rows[::G] // G
        lr = None if lin is None else lin[rows]
        dr = data[rows]
        return IndelDiploidAffinityDataset(
            dr, num_parents, G, lr, train_homo_scale=train_homo_scale,
            prov=None if prov is None else prov[rows],
            # window scope: each window's own founder fractions -- all a window can see; their mean
            # over the individual's (equal-length) windows is the individual target exactly
            aff_target=(individual_affinity_target(dr, lr, num_parents,
                                                   1 if aff_target_scope == "window" else G)
                        if aff_targets else None),
            aff_pred=None if aff_pred is None else aff_pred[ids],
            ood=None if ood is None else ood[rows],
            rmask=None if rmask is None else np.asarray(rmask[rows], dtype=bool))
    print(f"IndelDiploid(affinity) {Path(path).name}: N={N:,} individuals={n_ind} "
          f"train={len(splits[0]):,} val={len(splits[1]):,} test={len(splits[2]):,} "
          f"split={'legacy-tail' if legacy_tail_split else f'shuffled(seed={split_seed})'}")
    return tuple(mk(r) for r in splits)


# --------------------------------------------------------------------------- #
#  Lightning module                                                            #
# --------------------------------------------------------------------------- #

def _dcrf_nll_tied(emis, c, nsw, stay_bonus, allowed):
    """Pair-state CRF NLL crediting every path whose pair state at each row is in
    `allowed` [B,T,P] (--tie-aware-loss): log Z - log Z_allowed, the second forward
    pass run with disallowed states masked out. With `allowed` one-hot on the label
    this equals _dcrf_nll."""
    emis = emis.float()
    c = c.float()
    nsw = nsw.float()
    stay_bonus = stay_bonus.float()
    stay_mask = (nsw == 0).float()
    neg = torch.tensor(-1e9, dtype=emis.dtype, device=emis.device)
    emis_a = torch.where(allowed, emis, neg)
    a, b = emis[:, 0], emis_a[:, 0]
    for t in range(1, emis.shape[1]):
        tr_t = -c[:, t, None, None] * nsw[None] + stay_bonus * stay_mask[None]
        a = emis[:, t] + torch.logsumexp(a.unsqueeze(2) + tr_t, dim=1)
        b = emis_a[:, t] + torch.logsumexp(b.unsqueeze(2) + tr_t, dim=1)
    return (torch.logsumexp(a, dim=1) - torch.logsumexp(b, dim=1)).mean()


def _new_founder_tables(pi, pj, nsw):
    """[P,P] long x2: the founder(s) newly entered on the transition p -> q (multiset
    q minus p; K = none). nsw=1 -> one new founder, nsw=2 -> two, nsw=0 -> none."""
    from collections import Counter
    P = pi.numel()
    K = int(max(pi.max(), pj.max())) + 1
    n1 = torch.full((P, P), K, dtype=torch.long)
    n2 = torch.full((P, P), K, dtype=torch.long)
    pairs = list(zip(pi.tolist(), pj.tolist()))
    for a, pa in enumerate(pairs):
        cp = Counter(pa)
        for b, qb in enumerate(pairs):
            new = list((Counter(qb) - cp).elements())
            if nsw[a, b] == 0:
                continue
            new = new[:int(nsw[a, b])]
            if len(new) > 0:
                n1[a, b] = new[0]
            if len(new) > 1:
                n2[a, b] = new[1]
    return n1, n2


def _prior_trans(c_t, nsw, stay_bonus, trans_prior, seg_t=None):
    """seg_t [B,P]: a per-destination log-prior paid only on entering a new pair state (a
    founder change), i.e. once per segment (--het-prior segment)."""
    stay_mask = (nsw == 0).float()
    tr = -c_t[:, None, None] * nsw[None] + stay_bonus * stay_mask[None] + trans_prior
    if seg_t is not None:
        tr = tr + (1.0 - stay_mask)[None] * seg_t[:, None, :]
    return tr


def crf_nll_prior(emis, c, nsw, stay_bonus, allowed, trans_prior, init_prior, seg=None):
    """Tie-aware pair CRF NLL (as _dcrf_nll_tied) with a per-sample transition prior
    trans_prior [B,P,P] (added to every p->q step) and initial prior init_prior [B,P];
    seg [B,T,P] optional per-segment log-prior (paid at row 0 and on each state change)."""
    emis = emis.float(); c = c.float(); nsw = nsw.float()
    sb = stay_bonus.float(); tp = trans_prior.float()
    neg = torch.tensor(-1e9, dtype=emis.dtype, device=emis.device)
    emis_a = torch.where(allowed, emis, neg)
    ip = init_prior.float() + (seg[:, 0].float() if seg is not None else 0.0)
    a = emis[:, 0] + ip
    b = emis_a[:, 0] + ip
    for t in range(1, emis.shape[1]):
        tr = _prior_trans(c[:, t], nsw, sb, tp, None if seg is None else seg[:, t].float())
        a = emis[:, t] + torch.logsumexp(a.unsqueeze(2) + tr, dim=1)
        b = emis_a[:, t] + torch.logsumexp(b.unsqueeze(2) + tr, dim=1)
    return (torch.logsumexp(a, dim=1) - torch.logsumexp(b, dim=1)).mean()


@torch.no_grad()
def crf_viterbi_prior(emis, c, nsw, stay_bonus, trans_prior, init_prior, seg=None):
    emis = emis.float(); c = c.float(); nsw = nsw.float()
    sb = stay_bonus.float(); tp = trans_prior.float()
    B, T, P = emis.shape
    delta = emis[:, 0] + init_prior.float() + (seg[:, 0].float() if seg is not None else 0.0)
    bp = torch.zeros(T - 1, B, P, dtype=torch.long, device=emis.device)
    for t in range(1, T):
        best, idx = (delta.unsqueeze(2) + _prior_trans(
            c[:, t], nsw, sb, tp, None if seg is None else seg[:, t].float())).max(dim=1)
        delta = emis[:, t] + best
        bp[t - 1] = idx
    path = torch.zeros(B, T, dtype=torch.long, device=emis.device)
    path[:, T - 1] = delta.argmax(dim=1)
    for t in range(T - 2, -1, -1):
        path[:, t] = bp[t].gather(1, path[:, t + 1].unsqueeze(1)).squeeze(1)
    return path


@torch.no_grad()
def crf_forward_backward_prior(emis, c, nsw, stay_bonus, trans_prior, init_prior, seg=None):
    """Exact forward-backward (sum-product twin of crf_viterbi_prior) over the SAME pair lattice: row emission
    emis [B,T,P], transition into row t = -c[:,t]*nsw + stay_bonus (stays) + trans_prior [B,P,P] (+ the
    per-segment prior seg[:,t] on a state change), initial prior init_prior [B,P] (+ seg[:,0]).
    Returns (log_alpha [B,T,P], log_beta [B,T,P], log_z [B]), float32; the posterior marginal of pair state p at
    row t is exp(log_alpha + log_beta - log_z)."""
    emis = emis.float(); c = c.float(); nsw = nsw.float()
    sb = stay_bonus.float(); tp = trans_prior.float()
    B, T, P = emis.shape
    la = torch.empty(B, T, P, device=emis.device)
    lb = torch.zeros(B, T, P, device=emis.device)
    la[:, 0] = emis[:, 0] + init_prior.float() + (seg[:, 0].float() if seg is not None else 0.0)
    for t in range(1, T):
        tr = _prior_trans(c[:, t], nsw, sb, tp, None if seg is None else seg[:, t].float())
        la[:, t] = emis[:, t] + torch.logsumexp(la[:, t - 1].unsqueeze(2) + tr, dim=1)
    for t in range(T - 2, -1, -1):
        tr = _prior_trans(c[:, t + 1], nsw, sb, tp, None if seg is None else seg[:, t + 1].float())
        lb[:, t] = torch.logsumexp(tr + (emis[:, t + 1] + lb[:, t + 1]).unsqueeze(1), dim=2)
    return la, lb, torch.logsumexp(la[:, T - 1], dim=1)


@torch.no_grad()
def crf_interval_log_prob(emis, c, nsw, stay_bonus, trans_prior, log_alpha, log_beta, log_z, s, e, allowed,
                          seg=None):
    """log P(the pair state is in `allowed` at EVERY row s..e) under the forward-backward posterior of ONE
    window (crf_forward_backward_prior's lattice). emis [T,P], c [T], trans_prior [P,P], log_alpha/log_beta
    [T,P], log_z scalar, seg [T,P] or None; allowed [M,P] bool = M state sets scored at once. Returns [M].
    s == e gives the marginal mass of the set at that row."""
    emis = emis.float(); nsw = nsw.float(); sb = stay_bonus.float(); tp = trans_prior.float()
    ninf = torch.tensor(float("-inf"), device=emis.device)
    a = torch.where(allowed, log_alpha[s].unsqueeze(0), ninf)                         # [M,P]
    for t in range(s + 1, e + 1):
        tr = _prior_trans(c[t].float().view(1), nsw, sb, tp.unsqueeze(0),
                          None if seg is None else seg[t].float().unsqueeze(0))[0]      # [P,P]
        a = torch.where(allowed, emis[t].unsqueeze(0) + torch.logsumexp(a.unsqueeze(2) + tr.unsqueeze(0), dim=1),
                        ninf)
    return torch.logsumexp(a + log_beta[e].unsqueeze(0), dim=1) - log_z


class GRITSCRFDiploidIndel(pl.LightningModule):
    """Mirrors GRITSCRFDiploid's structure exactly — same loss, same CRF
    kernels (imported from crf_kernels.py), same training-loop glue.
    TRAINING_PLAN.md §2: EMACallback and the Trainer/ModelCheckpoint/
    EarlyStopping wiring are reusable AS WRITTEN, duplicated here as
    boilerplate rather than imported, matching that document's
    recommendation for a fully independent training script. Only the encoder
    class and the null-founder pad value (§3) differ from GRITSCRFDiploid."""
    def __init__(self, num_parents=24, d_model=256, n_heads=8, n_layers=6,
                 lr=1e-4, weight_decay=1e-5, gate_reg=0.05, time_local_emis=False,
                 warmup_steps=0, homo_penalty=0.0,
                 cosine_decay=False, spike_skip=False, spike_mult=8.0,
                 loss_spike_mult=5.0,
                 learned_het=False, founder_affinity=False, fast_cells=False,
                 tie_aware_loss=False, pair_emission="sum", emission="learned",
                 supervised_heads="off", xo_placement=False, het_prior="row", no_distance=False,
                 aff_source="head", gate_target="prov", extra_heads=False, no_null=False, freeze_emission=False,
                 del_rho_fit=None, del_win=16, pair_tables=True):
        super().__init__()
        self.save_hyperparameters()
        self.tie_aware_loss = tie_aware_loss
        self.no_distance = no_distance
        # CRF founder prior: "head" = pooled supervised affinity head; "reads" = the sample's
        # own genome-wide founder match rate (_founder_affinity, diploid-affinity's ext_emb),
        # with no affinity head trained in stage 1
        if aff_source not in ("head", "reads"):
            raise ValueError(f"aff_source must be head/reads, got {aff_source!r}")
        self.aff_source = aff_source
        # gate head target: "prov" = simulator provenance (collinear or insertion read, or a
        # replacement read at its own site, not on a bad site); "support" = the row matches the
        # true founder of the haplotype it was read from (an off-site replacement read that still
        # carries that founder's signal counts as trustworthy; a corrupted read that happens to
        # match it too is harmless)
        if gate_target not in ("prov", "support"):
            raise ValueError(f"gate_target must be prov/support, got {gate_target!r}")
        self.gate_target = gate_target
        if pair_emission not in ("sum", "mixture"):
            raise ValueError(f"pair_emission must be 'sum' or 'mixture', got {pair_emission!r}")
        self.pair_emission = pair_emission
        if emission not in ("learned", "likelihood", "likelihood_dist"):
            raise ValueError(f"emission must be 'learned', 'likelihood' or 'likelihood_dist', got {emission!r}")
        self.emission = emission
        # --emission likelihood: the CRF emission is a read likelihood computed from the input,
        # not an encoder founder score. One learned log-likelihood per ternary state, shared by
        # every founder (deleted / present-no-match / match); init ~ log(1e-3), log(1e-2), 0.
        # The encoder then only supplies the per-row gate g (site weight) and switch cost c.
        self.tern_loglik = nn.Parameter(torch.tensor([-6.9, -4.6, 0.0]))
        # --emission likelihood_dist: one log-likelihood per (ternary state, anchor-distance band),
        # still shared by every founder. Bands over the log distance code round(8*log2(1+bp)):
        # 0 | 1-40 (<30bp) | 41-56 | 57-72 | 73-80 | 81-88 (1-2kb) | 89-104 (2-8kb) | >=105 | -1 none.
        # Initialised to the per-state values so training starts where 'likelihood' does.
        self.register_buffer("dist_band_edges", torch.tensor([0.5, 40.5, 56.5, 72.5, 80.5, 88.5, 104.5]))
        self.tern_dist_loglik = nn.Parameter(
            torch.tensor([-6.9, -4.6, 0.0]).unsqueeze(1).repeat(1, 9))
        self.num_parents = num_parents
        self.lr = lr
        self.weight_decay = weight_decay
        self.gate_reg = gate_reg
        self.warmup_steps = warmup_steps
        self.homo_penalty = homo_penalty
        self.cosine_decay = cosine_decay
        self.spike_skip = spike_skip
        self.spike_mult = spike_mult
        self._gnorm_ema = -1.0
        self._gnorm_seen = 0
        self._n_skipped = 0
        self.loss_spike_mult = loss_spike_mult
        self._loss_ema = -1.0
        self._loss_seen = 0
        self._loss_spike = False
        self.learned_het = learned_het
        self.founder_affinity = founder_affinity
        ext_dim = 2 if founder_affinity else 0

        K = num_parents + 1                          # +1 unknown, matches encoder
        self.encoder = IndelFounderPathEncoder(
            d_model, n_heads, n_layers, ext_dim=ext_dim,
            time_local_emis=time_local_emis, learned_het=learned_het,
            fast_cells=fast_cells)
        self.stay_bonus = nn.Parameter(torch.tensor(2.0))

        # pair_tables=False (pair-free per-haplotype decode only, e.g. very large panels): skip the
        # O(P^2) pair tables; the pair decode and pair training are then unavailable
        self.P = None
        if pair_tables:
            pi, pj, pair_table, nsw = build_pair_tables(K)
            self.register_buffer("pi", pi)
            self.register_buffer("pj", pj)
            self.register_buffer("pair_table", pair_table)
            self.register_buffer("nsw_pair", nsw)
            self.register_buffer("homo_mask", (pi == pj).float())
            self.P = pi.numel()
        # --supervised-heads (experiments/supervised-heads/): the encoder is trained DIRECTLY
        # on simulator-truth targets (stage1) -- gate g = P(row clean), switch p = sigmoid(-c),
        # het h = P(true founders are distinct lineages), per-founder affinity a = fraction of
        # the individual's rows where the founder is a true (lineage-equivalent) founder -- and
        # then (stage2) only the CRF scalars below are fitted with the encoder frozen.
        # Created last so that flags-off models keep their exact init RNG stream.
        if supervised_heads not in ("off", "stage1", "stage2"):
            raise ValueError(f"supervised_heads must be off/stage1/stage2, got {supervised_heads!r}")
        self.supervised_heads = supervised_heads
        if supervised_heads != "off":
            if emission not in ("likelihood", "likelihood_dist"):
                raise ValueError("--supervised-heads needs --emission likelihood or likelihood_dist")
            self.sup_het_head = nn.Linear(d_model, 1)
            self.sup_aff_head = nn.Linear(d_model, 1)
            # window-level crossover count: lambda_w = softplus(xo_head(mean_t H)); the CRF's
            # per-row switch probability spreads lambda_w over the window's T-1 transitions
            # (uniformly, or with --xo-placement in proportion to the per-row switch head)
            self.sup_xo_head = nn.Linear(d_model, 1)
            self.xo_placement = xo_placement
            # --extra-heads: per-row deletion dosage (0/1/2 haplotypes lacking the B73 sequence)
            # and per-row out-of-panel probability (the row's true founder is not in the panel).
            # CRF use, weights 0 in (A) and fitted in stage 2 (B): dosage adds
            # dos_w * g * log P(dosage = #founders of the pair reading -1) per row; the window's
            # mean out-of-panel score scales the switch probability by exp(ood_w * score)
            self.extra_heads = extra_heads
            if extra_heads:
                self.sup_dos_head = nn.Linear(d_model, 3)
                self.sup_ood_head = nn.Linear(d_model, 1)
                self.dos_w = nn.Parameter(torch.tensor(0.0))
                self.ood_w = nn.Parameter(torch.tensor(0.0))
                # founder prior only for the in-panel share of the window: aff_w * max(0, 1 - s*ood);
                # a sample-wide affinity prior pins hybrids to their two parents but penalises the
                # locally right, genome-wide rare founders of an out-of-panel mosaic (sh5 fit B with
                # the prior off: hybrids +0.5-0.7pp, OUT inbred/RIL -0.6-0.7pp). s = 1 in (A), fitted in B
                self.aff_ood_s = nn.Parameter(torch.tensor(1.0))
            # het-head prior: "row" adds w_het*log(h | 1-h) to every row's emission (summed over
            # the window it can swamp the reads when the head is off on real data); "segment"
            # pays it once per segment (row 0 and each state change); "off" drops it
            if het_prior not in ("row", "segment", "off"):
                raise ValueError(f"het_prior must be row/segment/off, got {het_prior!r}")
            self.het_prior = het_prior
            self._seg_prior = None
            # CRF scalars in the heads model, at their simulator-derived values ("A"):
            # emission = log(g*mean(exp(l_i), exp(l_j)) + 1-g) with l a log-LR table;
            # het prior w_het*log(h | 1-h); transitions stay 0 / switch -c per founder change
            # with c = c_scale*c_head + c_offset (c_head = -logit p), plus w_aff*log(a_x/sum a)
            # for each newly entered founder x and at the first row.
            self.het_w = nn.Parameter(torch.tensor(1.0))
            self.aff_w = nn.Parameter(torch.tensor(1.0))
            self.c_scale = nn.Parameter(torch.tensor(1.0))      # unused since the xo head
            self.c_offset = nn.Parameter(torch.tensor(math.log(2.0)))
            # window crossover calibration, fitted in log space: a raw scale can cross 0, where
            # p = xo_scale*lambda/(T-1) hits its clamp and the gradient dies (sh3 fit B: -0.19)
            self.log_xo_scale = nn.Parameter(torch.tensor(0.0))
            with torch.no_grad():
                self.stay_bonus.fill_(0.0)
            if pair_tables:
                nf1, nf2 = _new_founder_tables(pi, pj, nsw)
                self.register_buffer("newf1", nf1)
                self.register_buffer("newf2", nf2)
            # presence-aware pair emission (_presence_mix), fitted read-yield ratio of a deleted
            # haplotype; del_rho_fit = its initial value (None: plain mixture, or the decode-time
            # attribute self.del_rho)
            self.del_win = del_win
            if del_rho_fit is not None:
                self.log_del_rho = nn.Parameter(torch.tensor(math.log(del_rho_fit)))
            if supervised_heads == "stage2":
                # stay_bonus stays at 0: a bonus on every stay is (up to multi-founder
                # changes) the same as a higher switch cost, so fitting both is degenerate
                keep = {"tern_loglik", "tern_dist_loglik", "het_w", "aff_w", "log_xo_scale",
                        "dos_w", "ood_w", "aff_ood_s", "log_del_rho"}
                if freeze_emission:     # keep the warm-start checkpoint's read log-likelihoods
                    keep -= {"tern_loglik", "tern_dist_loglik"}
                for n_, q in self.named_parameters():
                    q.requires_grad_(n_ in keep)
        self._heads = None
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"GRITSCRFDiploidIndel: K={K} states, P={self.P} pair-states, "
              f"{n_params:,} params")

    def forward(self, X, homo_scale=None, ext_emb=None, count=None, aff_pred=None, het_pred=None):
        if getattr(self, "no_distance", False):      # ablation: the ternary array alone
            X = torch.stack([X[..., 0], torch.zeros_like(X[..., 1])], dim=-1)
        B, T, K_feat, _ = X.shape
        K = self.num_parents + 1
        # Null-founder pad: (TERN_DIV, DIST_PAD), not zeros — DIST_PAD=-1 is
        # the genuine "no anchor" sentinel, and TERN_DIV=0 is the closest
        # analogue to today's "no read support". founder_mask does NOT
        # exclude this column (all-ones, matching GRITSCRFDiploid), so it IS
        # a live decode state and the pad value matters numerically —
        # TRAINING_PLAN.md §3.
        pad = torch.empty(B, T, 1, 2, device=X.device, dtype=X.dtype)
        pad[..., 0] = TERN_DIV
        pad[..., 1] = DIST_PAD
        X_pad = torch.cat([X, pad], dim=2)
        founder_mask = torch.ones(B, K, device=X.device)
        if ext_emb is not None:                                  # pad the null founder
            ext_emb = torch.cat(
                [ext_emb, torch.zeros(B, 1, ext_emb.shape[-1], device=X.device)], dim=1)
        if count is not None:                                    # 0 = no read support, neutral
            count = torch.cat(
                [count, torch.zeros(B, T, 1, device=X.device, dtype=count.dtype)], dim=2)
        sup = self.supervised_heads != "off"
        if self.learned_het:
            emis_f, g, c, het = self.encoder(X_pad, founder_mask, ext_emb=ext_emb,
                                             emit_het=True, count=count)
        elif sup:
            emis_f, g, c, H, cells = self.encoder(X_pad, founder_mask, ext_emb=ext_emb,
                                                  count=count, return_hidden=True)
            Kf = self.num_parents
            gate_logit = self.encoder.gate_head(H).squeeze(-1)                  # [B,T]
            het_logit = self.sup_het_head(H).squeeze(-1)                       # [B,T]
            pooled = (cells[:, :, :Kf, :] * H.unsqueeze(2)).mean(1)            # [B,Kf,d]
            aff_logit = self.sup_aff_head(pooled).squeeze(-1)                  # [B,Kf]
            xo_lam = F.softplus(self.sup_xo_head(H.float().mean(1)).squeeze(-1))   # [B]
            self._heads = dict(gate_logit=gate_logit, het_logit=het_logit,
                               aff_logit=aff_logit, c=c, xo_lam=xo_lam)
            if getattr(self, "extra_heads", False):
                self._heads["dos_logit"] = self.sup_dos_head(H).float()           # [B,T,3]
                self._heads["ood_logit"] = self.sup_ood_head(H).squeeze(-1)       # [B,T]
        else:
            emis_f, g, c = self.encoder(X_pad, founder_mask, ext_emb=ext_emb,
                                        count=count)  # [B,T,K]
        if self.emission == "likelihood":
            tern_idx = (X_pad[..., 0].round().clamp(-1, 1) + 1).long()          # -1/0/1 -> 0/1/2
            emis_f = g.unsqueeze(-1) * self.tern_loglik[tern_idx]            # [B,T,K]
        elif self.emission == "likelihood_dist":
            tern_idx = (X_pad[..., 0].round().clamp(-1, 1) + 1).long()
            d = X_pad[..., 1]
            band = torch.bucketize(d, self.dist_band_edges)                      # 0..7
            band = torch.where(d < 0, torch.full_like(band, 8), band)            # no anchor -> 8
            emis_f = g.unsqueeze(-1) * self.tern_dist_loglik[tern_idx, band]
        if sup:
            if getattr(self, "_pairfree", False):
                return self._heads_crf_pairfree(X_pad, g, c, het_logit, aff_logit, aff_pred, ext_emb, het_pred)
            return self._heads_crf(X_pad, g, c, het_logit, aff_logit, aff_pred, ext_emb, het_pred)
        if self.pair_emission == "mixture":
            # each row comes from one haplotype or the other: a het pair is credited when
            # EITHER founder explains the row, so two founders explaining different reads
            # beat two relatives explaining the same ones; homozygous (i,i) scores emis_f[i]
            emis_p = (torch.logaddexp(emis_f[..., self.pi], emis_f[..., self.pj])
                      - math.log(2.0))                               # [B,T,P]
        else:
            emis_p = emis_f[..., self.pi] + emis_f[..., self.pj]     # [B,T,P]
        if self.learned_het:
            het_pen = F.softplus(het).unsqueeze(-1)              # [B,T,1] >= 0
            emis_p = emis_p - het_pen * self.homo_mask
        elif self.homo_penalty != 0.0:
            pen = self.homo_penalty
            if homo_scale is not None:
                pen = pen * homo_scale.view(B, 1, 1)
            emis_p = emis_p - pen * self.homo_mask
        return emis_p, g, c

    @property
    def xo_scale(self):
        return self.log_xo_scale.exp()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from before the log-space parameterization store a raw xo_scale
        k = prefix + "xo_scale"
        if k in state_dict:
            state_dict[prefix + "log_xo_scale"] = torch.log(state_dict.pop(k).float().clamp_min(1e-6))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _heads_crf(self, X_pad, g, c_head, het_logit, aff_logit, aff_pred, ext_emb=None, het_pred=None):
        """Supervised-heads CRF inputs. Returns (emis_p [B,T,P], g, c [B,T]) and stores the
        transition prior self._trans_prior [B,P,P] and initial prior self._init_prior [B,P]
        (consumed by crf_nll_prior / crf_viterbi_prior). homo_scale is not used."""
        B, T = g.shape
        Kf = self.num_parents
        tern_idx = (X_pad[..., 0].round().clamp(-1, 1) + 1).long()
        if self.emission == "likelihood_dist":
            d = X_pad[..., 1]
            band = torch.bucketize(d, self.dist_band_edges)
            band = torch.where(d < 0, torch.full_like(band, 8), band)
            ll = self.tern_dist_loglik[tern_idx, band].float()                  # [B,T,K] log-LR
        else:
            ll = self.tern_loglik[tern_idx].float()
        # null founder: log-LR 0 (uninformative) -- it is never a row's source in the simulator
        ll = torch.cat([ll[..., :Kf], torch.zeros_like(ll[..., :1])], -1)
        rho = getattr(self, "del_rho", None)            # decode-time override
        if rho is not None and float(rho) != 1.0:
            mix = self._presence_mix(X_pad, ll, math.log(float(rho)), int(getattr(self, "del_win", 16)))
        elif rho is None and hasattr(self, "log_del_rho"):
            mix = self._presence_mix(X_pad, ll, self.log_del_rho.float(), int(self.del_win))
        else:
            mix = torch.logaddexp(ll[..., self.pi], ll[..., self.pj]) - math.log(2.0)   # [B,T,P]
        knock = getattr(self, "_knock", None) or {}      # decode-time knockouts (diagnostics)
        if knock.get("gate") == "one":
            g = torch.ones_like(g)
        elif knock.get("gate") == "mean":
            g = g.float().mean(1, keepdim=True).expand_as(g)
        gf = g.float().clamp(1e-6, 1 - 1e-6).unsqueeze(-1)
        emis_p = torch.logaddexp(torch.log(gf) + mix, torch.log1p(-gf))
        h = torch.sigmoid(het_logit.float()).clamp(1e-4, 1 - 1e-4).unsqueeze(-1)
        if het_pred is not None:            # a pooled (window / chromosome / sample) het rate per window
            h = het_pred.float().clamp(1e-4, 1 - 1e-4).view(-1, 1, 1).expand_as(h)
        lq = self.het_w * (self.homo_mask * torch.log1p(-h) + (1 - self.homo_mask) * torch.log(h))
        self._seg_prior = None
        hp = getattr(self, "het_prior", "row")
        if hp == "row":
            emis_p = emis_p + lq
        elif hp == "segment":
            self._seg_prior = lq                                                 # [B,T,P]
        if getattr(self, "aff_source", "head") == "reads":
            if ext_emb is None:
                raise ValueError("aff_source='reads' needs ext_emb (the genome-wide match rate)")
            a = ext_emb[:, :Kf, 0].float()                                     # raw match rate
        else:
            a = aff_pred if aff_pred is not None else torch.sigmoid(aff_logit.float())
        a = torch.cat([a.float().clamp(1e-3, 1.0), torch.full_like(a[:, :1], 1e-3)], 1)
        la = torch.log(a / a[:, :Kf].sum(1, keepdim=True))                     # [B,K]
        la0 = torch.cat([la, torch.zeros_like(la[:, :1])], 1)                   # index K = none
        aw = self.aff_w * torch.ones(la.shape[0], device=la.device)             # [B]
        if getattr(self, "extra_heads", False):
            ood_score = torch.sigmoid(self._heads["ood_logit"].float()).mean(1)  # [B] window score
            if knock.get("ood0"):
                ood_score = torch.zeros_like(ood_score)
            aw = aw * (1.0 - self.aff_ood_s * ood_score).clamp(0.0, 1.0)
        self._trans_prior = aw.view(-1, 1, 1) * (la0[:, self.newf1] + la0[:, self.newf2])   # [B,P,P]
        self._trans_vec = aw.view(-1, 1) * la0      # [B,K+1]: _trans_prior = v[newf1] + v[newf2]
        self._init_prior = aw.view(-1, 1) * (la[:, self.pi] + la[:, self.pj])  # [B,P]
        # switch probability per transition t-1 -> t (t >= 1) from the window crossover count
        lam = self.xo_scale * self._heads["xo_lam"].float()                  # [B]
        if knock.get("xo") is not None:                 # one crossover estimate for every window
            lam = self.xo_scale * torch.full_like(lam, float(knock["xo"]))
        if getattr(self, "extra_heads", False):
            ood_w = torch.sigmoid(self._heads["ood_logit"].float()).mean(1)     # [B] window score
            if knock.get("ood0"):
                ood_w = torch.zeros_like(ood_w)
            lam = lam * torch.exp(self.ood_w * ood_w)
            deleted = (X_pad[..., 0].round() == -1).long()                      # [B,T,K]
            dos_obs = deleted[..., self.pi] + deleted[..., self.pj]             # [B,T,P] 0..2
            logp = F.log_softmax(self._heads["dos_logit"].float(), -1)          # [B,T,3]
            emis_p = emis_p + self.dos_w * g.float().unsqueeze(-1) * logp.gather(2, dos_obs)
        if knock.get("nonull") or self.hparams.get("no_null", False):   # forbid the null founder
            emis_p = emis_p.masked_fill((self.pi == Kf) | (self.pj == Kf), -1e4)
        if knock.get("homo"):                         # router says not hybrid: homozygous pairs only
            emis_p = emis_p.masked_fill(self.homo_mask == 0, -1e4)
        if self.xo_placement:
            w = torch.sigmoid(-c_head.float()[:, 1:])
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        else:
            w = torch.full_like(c_head.float()[:, 1:], 1.0 / (T - 1))
        p = (lam.unsqueeze(1) * w).clamp(1e-12, 1 - 1e-4)
        p = torch.cat([p[:, :1], p], 1)                                      # c[:,0] unused
        # stay log(1-p) / change log(p/2) + log(a_x/sum a); minus log(1-p) on every
        # transition at t (path-invariant): stay 0, change -(-logit p + log 2)
        c = -torch.log(p) + torch.log1p(-p) + self.c_offset
        return emis_p, g, c

    def _presence_mix(self, X_pad, ll, log_rho, win):
        """Presence-aware pair emission (decode-time; del_rho=1 is the plain mixture).

        A haplotype whose founder is deleted at the locus (B73 sequence replaced) yields only
        replacement reads, and few of them are placed here, so it contributes rho (< 1) of the
        reads a present haplotype does. Each row is then explained by founder i with weight
        w_i = rho**d_i, not 1/2: mix = log(w_i e^l_i + w_j e^l_j) - log(w_i + w_j). Homozygous
        and both-deleted pairs are unchanged; a het pair with one deleted founder no longer pays
        log 2 on every row its present founder explains. d_i = 1 on rows where i reads DEL; on
        MATCH rows (deletion status not observed) d_i = i's DEL share among its non-MATCH rows
        within +-win rows; 0 otherwise."""
        lw = self._presence_logw(X_pad, log_rho, win)                          # [B,T,K] log w
        lwi, lwj = lw[..., self.pi], lw[..., self.pj]
        num = torch.logaddexp(lwi + ll[..., self.pi], lwj + ll[..., self.pj])
        return num - torch.logaddexp(lwi, lwj)

    def _presence_logw(self, X_pad, log_rho, win):
        """[B,T,K] per-founder log read-yield weight d * log_rho of _presence_mix."""
        tern = X_pad[..., 0].round().float()                                   # [B,T,K]
        dele = (tern == -1).float()
        known = (tern != 1).float()
        if win > 0:
            T = tern.shape[1]
            def box(x):
                cs = F.pad(x.cumsum(1), (0, 0, 1, 0))                          # [B,T+1,K]
                idx = torch.arange(T, device=x.device)
                hi_ = (idx + win + 1).clamp(max=T)
                lo_ = (idx - win).clamp(min=0)
                return cs[:, hi_] - cs[:, lo_]
            frac = box(dele) / box(known).clamp_min(1.0)
            d = torch.where(tern == 1, frac, dele)
        else:
            d = dele
        return d * log_rho                                                     # [B,T,K] log w

    def _heads_crf_pairfree(self, X_pad, g, c_head, het_logit, aff_logit, aff_pred, ext_emb=None,
                            het_pred=None):
        """Pair-free twin of _heads_crf for the per-haplotype decode (hap_decode): the same CRF terms, kept
        per founder (O(K) per row) instead of expanded over the P = K(K+1)/2 pair states, so neither
        emis_p [B,T,P] nor _trans_prior [B,P,P] is built. Stores self._pf (consumed by pf_slice_emission /
        hap_slice_viterbi) and returns (None, g, c). Every op mirrors _heads_crf so that a slice of the pair
        lattice evaluates to the same floats."""
        B, T = g.shape
        Kf = self.num_parents
        tern_idx = (X_pad[..., 0].round().clamp(-1, 1) + 1).long()
        if self.emission == "likelihood_dist":
            d = X_pad[..., 1]
            band = torch.bucketize(d, self.dist_band_edges)
            band = torch.where(d < 0, torch.full_like(band, 8), band)
            ll = self.tern_dist_loglik[tern_idx, band].float()
        else:
            ll = self.tern_loglik[tern_idx].float()
        ll = torch.cat([ll[..., :Kf], torch.zeros_like(ll[..., :1])], -1)
        rho = getattr(self, "del_rho", None)
        if rho is not None and float(rho) != 1.0:
            lw = self._presence_logw(X_pad, math.log(float(rho)), int(getattr(self, "del_win", 16)))
        elif rho is None and hasattr(self, "log_del_rho"):
            lw = self._presence_logw(X_pad, self.log_del_rho.float(), int(self.del_win))
        else:
            lw = None
        knock = getattr(self, "_knock", None) or {}
        if knock.get("gate") == "one":
            g = torch.ones_like(g)
        elif knock.get("gate") == "mean":
            g = g.float().mean(1, keepdim=True).expand_as(g)
        gf = g.float().clamp(1e-6, 1 - 1e-6).unsqueeze(-1)
        h = torch.sigmoid(het_logit.float()).clamp(1e-4, 1 - 1e-4).unsqueeze(-1)
        if het_pred is not None:
            h = het_pred.float().clamp(1e-4, 1 - 1e-4).view(-1, 1, 1).expand_as(h)
        hp = getattr(self, "het_prior", "row")
        if hp == "segment":
            raise NotImplementedError("hap_decode does not support het_prior='segment'")
        lq = None
        if hp == "row":
            # _heads_crf's het_w * (homo_mask * log1p(-h) + (1 - homo_mask) * log(h)), per pair kind
            lq = (self.het_w * (torch.log1p(-h) + 0.0 * torch.log(h)),
                  self.het_w * (0.0 * torch.log1p(-h) + torch.log(h)))
        if getattr(self, "aff_source", "head") == "reads":
            if ext_emb is None:
                raise ValueError("aff_source='reads' needs ext_emb (the genome-wide match rate)")
            a = ext_emb[:, :Kf, 0].float()
        else:
            a = aff_pred if aff_pred is not None else torch.sigmoid(aff_logit.float())
        a = torch.cat([a.float().clamp(1e-3, 1.0), torch.full_like(a[:, :1], 1e-3)], 1)
        la = torch.log(a / a[:, :Kf].sum(1, keepdim=True))                     # [B,K]
        aw = self.aff_w * torch.ones(la.shape[0], device=la.device)
        if getattr(self, "extra_heads", False):
            ood_score = torch.sigmoid(self._heads["ood_logit"].float()).mean(1)
            if knock.get("ood0"):
                ood_score = torch.zeros_like(ood_score)
            aw = aw * (1.0 - self.aff_ood_s * ood_score).clamp(0.0, 1.0)
        lam = self.xo_scale * self._heads["xo_lam"].float()
        if knock.get("xo") is not None:
            lam = self.xo_scale * torch.full_like(lam, float(knock["xo"]))
        dos = None
        if getattr(self, "extra_heads", False):
            ood_w = torch.sigmoid(self._heads["ood_logit"].float()).mean(1)
            if knock.get("ood0"):
                ood_w = torch.zeros_like(ood_w)
            lam = lam * torch.exp(self.ood_w * ood_w)
            deleted = (X_pad[..., 0].round() == -1).long()                      # [B,T,K]
            logp = F.log_softmax(self._heads["dos_logit"].float(), -1)          # [B,T,3]
            dos = (self.dos_w * g.float().unsqueeze(-1), deleted, logp)
        if self.xo_placement:
            w = torch.sigmoid(-c_head.float()[:, 1:])
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        else:
            w = torch.full_like(c_head.float()[:, 1:], 1.0 / (T - 1))
        p = (lam.unsqueeze(1) * w).clamp(1e-12, 1 - 1e-4)
        p = torch.cat([p[:, :1], p], 1)
        c = -torch.log(p) + torch.log1p(-p) + self.c_offset
        self._pf = dict(ll=ll, lw=lw, log_g=torch.log(gf), log_1mg=torch.log1p(-gf), lq=lq, la=la, aw=aw,
                        dos=dos, nonull=bool(knock.get("nonull") or self.hparams.get("no_null", False)),
                        homo=bool(knock.get("homo")), Kf=Kf)
        return None, g, c

    def crf_decode(self, emis_p, c, stay_bonus=None, marginal=False):
        """WINDOW-LEVEL Viterbi of one [B,T] window batch: the prior-aware kernel in heads mode, else _dcrf_viterbi.
        Training-time validation bookkeeping (val_pair_acc on simulated windows) and lattice tests only -- never
        real-data inference, which decodes whole chromosomes (infer_real_founder_pairs; see WHOLECHROM_DOC)."""
        sb = self.stay_bonus if stay_bonus is None else stay_bonus
        nsw = self.decode_nsw()
        if self.supervised_heads != "off":
            return crf_viterbi_prior(emis_p, c, nsw, sb, self._trans_prior,
                                     self._init_prior, self._seg_prior)
        dec = _dcrf_marginal if marginal else _dcrf_viterbi
        return dec(emis_p, c, nsw, sb)

    def decode_nsw(self):
        """[P,P] switch-count matrix the decoder multiplies by c: nsw_pair, or the per-haplotype
        override set by infer_real_founder_pairs(hap_switch=...) for this call."""
        o = getattr(self, "_nsw_dec", None)
        return self.nsw_pair if o is None else o

    def _pair_labels(self, h1, h2):
        return self.pair_table[h1, h2]                           # [B,T]

    def _allowed_pairs(self, h1, h2, lin):
        """[B,T,P] bool: pair states made of founders sharing the true founders'
        ancestral lineage at each row (IBD-equivalent, indistinguishable in the
        input). The null label (K-1) is equivalent only to itself."""
        Kf = self.num_parents
        def eq(h):
            lh = lin.gather(2, h.clamp(max=Kf - 1).unsqueeze(-1))       # [B,T,1]
            real = (h < Kf).unsqueeze(-1)
            return torch.cat([(lin == lh) & real, ~real], dim=2)       # [B,T,K]
        e1, e2 = eq(h1), eq(h2)
        return (e1[..., self.pi] & e2[..., self.pj]) | (e1[..., self.pj] & e2[..., self.pi])

    def head_targets(self, h1, h2, lin, prov=None, tern=None, ood=None, rmask=None):
        """Simulator-truth targets for --supervised-heads (masks: True = row counts).
          gate   [B,T]   row clean per simulate_alleles.prov_is_clean (needs prov)
          switch [B,T-1] lineage-aware switch between rows t and t+1 (no pair state
                         allowed at both rows)
          het    [B,T]   the two true founders are distinct ancestral lineages at t
        Rows with a null (padded) label are masked out of het and switch."""
        Kf = self.num_parents
        def eq(h):
            lh = lin.gather(2, h.clamp(max=Kf - 1).unsqueeze(-1))
            real = (h < Kf).unsqueeze(-1)
            return torch.cat([(lin == lh) & real, ~real], dim=2)
        e1, e2 = eq(h1), eq(h2)
        allowed = (e1[..., self.pi] & e2[..., self.pj]) | (e1[..., self.pj] & e2[..., self.pi])
        switch = ~(allowed[:, 1:] & allowed[:, :-1]).any(-1)
        real = (h1 < Kf) & (h2 < Kf)
        l1 = lin.gather(2, h1.clamp(max=Kf - 1).unsqueeze(-1)).squeeze(-1)
        l2 = lin.gather(2, h2.clamp(max=Kf - 1).unsqueeze(-1)).squeeze(-1)
        het = l1 != l2
        out = dict(switch=switch, switch_mask=real[:, 1:] & real[:, :-1], het=het, het_mask=real)
        if prov is not None:
            from python.crf.simulate_alleles import PROV_OFF_SITE, PROV_BAD_SITE
            out["gate"] = (prov >= 0) & ((prov & (PROV_OFF_SITE | PROV_BAD_SITE)) == 0)
            out["gate_mask"] = prov >= 0
            if getattr(self, "extra_heads", False):
                from python.crf.simulate_alleles import PROV_DEL_H1, PROV_DEL_H2
                out["dos"] = ((prov & PROV_DEL_H1) > 0).long() + ((prov & PROV_DEL_H2) > 0).long()
                out["dos_mask"] = (prov >= 0) & real
                out["ood"] = (ood > 0) if ood is not None else torch.zeros_like(prov, dtype=torch.bool)
                out["ood_mask"] = prov >= 0
            if getattr(self, "gate_target", "prov") == "support":
                if tern is None:
                    raise ValueError("gate_target='support' needs the ternary rows")
                from python.crf.simulate_alleles import PROV_KIND_MASK
                hap2 = (prov & PROV_KIND_MASK) % 2 == 1
                hs = torch.where(hap2, h2, h1)
                real_src = hs < Kf
                sup = tern.gather(2, hs.clamp(max=Kf - 1).unsqueeze(-1)).squeeze(-1).round() == 1
                out["gate"] = (prov >= 0) & real_src & sup
                out["gate_mask"] = (prov >= 0) & real_src
        if rmask is not None:       # --row-mask: per-row targets only on kept rows; the window
            out["switch_mask_xo"] = out["switch_mask"]      # crossover count still spans every row
            out["switch_mask"] = out["switch_mask"] & rmask[:, 1:] & rmask[:, :-1]
            for k in ("het_mask", "gate_mask", "dos_mask", "ood_mask"):
                if k in out:
                    out[k] = out[k] & rmask
        return out

    def head_loss(self, heads, tg, aff_target=None):
        """Mean masked BCE per head (fp32); returns total and the parts."""
        def bce(logit, y, m):
            l = F.binary_cross_entropy_with_logits(logit.float(), y.float(), reduction="none")
            m = m.float()
            return (l * m).sum() / m.sum().clamp_min(1.0)
        n_sw = (tg["switch"] & tg.get("switch_mask_xo", tg["switch_mask"])).float().sum(1)
        lam = heads["xo_lam"].float().clamp_min(1e-8)
        parts = {"switch": bce(-heads["c"][:, 1:], tg["switch"], tg["switch_mask"]),
                 "xo": (lam - n_sw * torch.log(lam)).mean(),                 # Poisson NLL
                 "het": bce(heads["het_logit"], tg["het"], tg["het_mask"])}
        if "gate" in tg:
            parts["gate"] = bce(heads["gate_logit"], tg["gate"], tg["gate_mask"])
        if aff_target is not None:
            parts["aff"] = F.binary_cross_entropy_with_logits(heads["aff_logit"].float(),
                                                              aff_target.float())
        if "dos" in tg and "dos_logit" in heads:
            ce = F.cross_entropy(heads["dos_logit"].float().flatten(0, 1), tg["dos"].flatten(),
                                 reduction="none").view_as(tg["dos"])
            m = tg["dos_mask"].float()
            parts["dos"] = (ce * m).sum() / m.sum().clamp_min(1.0)
            parts["ood"] = bce(heads["ood_logit"], tg["ood"], tg["ood_mask"])
        return sum(parts.values()), parts

    def _step(self, batch):
        X, h1, h2 = batch["input_embeds"], batch["h1"], batch["h2"]
        emis_p, g, c = self(X, batch.get("homo_scale"), batch.get("ext_emb"),
                            batch.get("count"), batch.get("aff_pred"))
        tags = self._pair_labels(h1, h2)
        self._head_parts = None
        if self.supervised_heads == "stage1":
            tg = self.head_targets(h1, h2, batch["lin"], batch.get("prov"), tern=X[..., 0],
                                   ood=batch.get("ood"), rmask=batch.get("rmask"))
            loss, self._head_parts = self.head_loss(self._heads, tg, batch.get("aff_target"))
            return loss, loss, g, c, emis_p, tags
        if self.supervised_heads != "off":
            allowed = self._allowed_pairs(h1, h2, batch["lin"])
            if "rmask" in batch:    # --row-mask: a masked row's label is not enforced (any state allowed)
                allowed = allowed | ~batch["rmask"].unsqueeze(-1)
            crf = crf_nll_prior(emis_p, c, self.nsw_pair, self.stay_bonus, allowed,
                                self._trans_prior, self._init_prior, self._seg_prior)
            return crf, crf, g, c, emis_p, tags
        if self.tie_aware_loss and "lin" in batch:
            crf = _dcrf_nll_tied(emis_p, c, self.nsw_pair, self.stay_bonus,
                                 self._allowed_pairs(h1, h2, batch["lin"]))
        else:
            crf = _dcrf_nll(emis_p, c, self.nsw_pair, self.stay_bonus, tags)
        loss = crf + self.gate_reg * (1.0 - g).mean()
        return loss, crf, g, c, emis_p, tags

    def _log_heads(self, prefix):
        if getattr(self, "_head_parts", None):
            for k, v in self._head_parts.items():
                self.log(f"{prefix}/head_{k}", v)

    def training_step(self, batch, _):
        loss, crf, g, c, _, _ = self._step(batch)
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/crf_loss", crf)
        self.log("train/gate", g.mean())
        self._log_heads("train")
        if self.spike_skip:
            self._loss_seen += 1
            cv = float(crf.detach())
            warming = self._loss_seen <= 50
            thresh = (self.loss_spike_mult * self._loss_ema
                      if self._loss_ema > 0 else float("inf"))
            self._loss_spike = (math.isfinite(cv) and not warming and cv > thresh)
            upd = min(cv, thresh) if math.isfinite(thresh) else cv
            if math.isfinite(upd):
                self._loss_ema = (upd if self._loss_ema <= 0
                                  else 0.98 * self._loss_ema + 0.02 * upd)
        return loss

    @torch.no_grad()
    def _accuracy(self, emis_p, c, h1, h2):
        pred = self.crf_decode(emis_p, c)
        pair_true = self.pair_table[h1, h2]
        pair_acc = (pred == pair_true).float().mean()
        pred_lo, pred_hi = self.pi[pred], self.pj[pred]
        t_lo = torch.minimum(h1, h2)
        t_hi = torch.maximum(h1, h2)
        hap_acc = ((pred_lo == t_lo).float() + (pred_hi == t_hi).float()).mean() / 2
        # [homo_correct, homo_n, het_correct, het_n, pred_homo, n], summed over
        # the epoch: val_pair_acc alone hides a one-class val set or a model
        # that always calls homozygous (the original held-out-augment).
        correct, homo = (pred == pair_true), (h1 == h2)
        if getattr(self, "_val_class_counts", None) is None:
            self._val_class_counts = torch.zeros(6, dtype=torch.float64, device=pred.device)
        self._val_class_counts += torch.stack([
            (correct & homo).sum(), homo.sum(), (correct & ~homo).sum(), (~homo).sum(),
            (pred_lo == pred_hi).sum(), torch.tensor(pred.numel(), device=pred.device),
        ]).double()
        return pair_acc, hap_acc

    def on_validation_epoch_start(self):
        self._val_class_counts = torch.zeros(6, dtype=torch.float64, device=self.device)

    def on_validation_epoch_end(self):
        hc, hn, tc, tn, ph, n = self._val_class_counts.tolist()
        nan = float("nan")
        self.log("val/pair_acc_homo", hc / hn if hn else nan)
        self.log("val/pair_acc_het", tc / tn if tn else nan)
        self.log("val/homo_frac", hn / n if n else nan)
        self.log("val/pred_homo_frac", ph / n if n else nan)

    def validation_step(self, batch, _):
        loss, crf, g, c, emis_p, _ = self._step(batch)
        if self.supervised_heads == "stage1":
            # heads only: the CRF scalars are not set yet, so no decode; select on the summed
            # validation head losses (gate + switch + xo + het + affinity)
            self.log("val/loss", loss, prog_bar=True)
            self.log("val_head_total", loss)
            self._log_heads("val")
            return loss
        pair_acc, hap_acc = self._accuracy(emis_p, c, batch["h1"], batch["h2"])
        if "lin" in batch:
            with torch.no_grad():
                pred = self.crf_decode(emis_p, c)
                ok = self._allowed_pairs(batch["h1"], batch["h2"], batch["lin"]).gather(
                    2, pred.unsqueeze(-1)).float().mean()
            self.log("val/pair_acc_tie", ok, prog_bar=True)
            self.log("val_pair_acc_tie", ok)            # slash-free alias for checkpointing
            with torch.no_grad():
                okw = self._allowed_pairs(batch["h1"], batch["h2"], batch["lin"]).gather(
                    2, pred.unsqueeze(-1)).squeeze(-1).float()
                inb = (batch["h1"] == batch["h2"]).all(1)
                if inb.any():
                    self.log("val/tie_acc_inbred", okw[inb].mean(), batch_size=int(inb.sum()))
                if (~inb).any():
                    self.log("val/tie_acc_hybrid", okw[~inb].mean(), batch_size=int((~inb).sum()))
        self.log("val/loss", loss, prog_bar=True)
        self.log("val_loss", loss)
        self.log("val/pair_acc", pair_acc, prog_bar=True)
        self.log("val_pair_acc", pair_acc)              # slash-free alias, see train_diploid.py
        self.log("val/hap_acc", hap_acc, prog_bar=True)
        self.log("val/gate", g.mean())
        self._log_heads("val")
        return loss

    def on_before_optimizer_step(self, optimizer):
        if not self.spike_skip:
            return
        norms = [p.grad.detach().norm() for p in self.parameters()
                 if p.grad is not None]
        if not norms:
            return
        g = float(torch.norm(torch.stack(norms)))
        self._gnorm_seen += 1
        warming = self._gnorm_seen <= 50
        thresh = self.spike_mult * self._gnorm_ema if self._gnorm_ema > 0 else float("inf")
        spike = (not math.isfinite(g)) or (not warming and g > thresh)
        g_ema = thresh if (spike and math.isfinite(thresh)) else (g if math.isfinite(g) else thresh)
        if math.isfinite(g_ema):
            self._gnorm_ema = g_ema if self._gnorm_ema <= 0 else 0.98 * self._gnorm_ema + 0.02 * g_ema
        if spike or self._loss_spike:
            for p in self.parameters():
                if p.grad is not None:
                    p.grad.zero_()
            self._n_skipped += 1
            self.log("train/skipped", float(self._n_skipped), prog_bar=True)
        self._loss_spike = False

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        if self.warmup_steps > 0:
            w = self.warmup_steps
            if self.cosine_decay:
                total = max(int(self.trainer.estimated_stepping_batches), w + 1)
                def lam(step: int) -> float:
                    if step < w:
                        return (step + 1) / w
                    prog = (step - w) / max(1, total - w)
                    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            else:
                lam = lambda s: min(1.0, s / w)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
            return {"optimizer": opt,
                    "lr_scheduler": {"scheduler": sched, "interval": "step"}}
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=5)
        return {"optimizer": opt, "lr_scheduler": sched, "monitor": "val/loss"}


# Sample router thresholds. ROUTE_DISJ_HYBRID: midpoint of the gap on the CALIBRATION corpus
# (simulated_calibration, 40 samples, all 8 classes, 0.1x; 2026-10-05): non-hybrid <= 0.237,
# hybrid >= 0.340. Checked on the evaluation corpus without retuning: non-hybrid <= 0.248, hybrid
# >= 0.378 at 0.1x and 1x, 80/80 correct (experiments/simval-corpus/scripts/router_check.py).
# Was 0.32, set on 30 evaluation samples. The p90 thresholds (2026-09-24, evaluation IDX/OUT 0.1x):
# IDX homozygous >= 0.723, IDX hybrid <= 0.323, every OUT sample 0.43-0.64.
ROUTE_DISJ_HYBRID = 0.29
ROUTE_P90_INPANEL_HOMO = 0.68
ROUTE_P90_INPANEL_HYB = 0.375
ROUTE_OUT_SWITCH_SCALE = 0.03


def route_real_sample(M, row_bin, informative_max=12):
    """Per-sample decode settings from two read-level statistics.

    disj: among consecutive rows in the SAME refmap bin that each match
    1..informative_max founders, the fraction whose matching-founder sets are
    disjoint. Nearby reads of an inbred (in-panel or held-out) come from one
    haplotype and share founders; in a hybrid half the pairs straddle the two
    haplotypes. Unlike p90 it does not depend on any panel founder matching
    the sample closely, so it works for held-out lines.

    p90: homo_scale_from_affinity's statistic. In-panel samples have windows
    where one founder (inbred, high p90) or two founders (hybrid, low p90)
    explain nearly every read; held-out samples sit in between.

    Returns dict(disj, p90, hybrid, in_panel, homo_scale, switch_scale):
    homo_scale 1 for hybrids else 0; switch_scale 1.0 in-panel, else
    ROUTE_OUT_SWITCH_SCALE (held-out genomes are fine mosaics of the panel and
    need many more founder switches than the model's in-panel prior allows).
    M: [N,T,K] bool MATCH view; row_bin: [N,T] int64 key unique per
    (contig, refmap bin)."""
    Mf = M.reshape(-1, M.shape[-1]).astype(bool)
    b = np.asarray(row_bin).reshape(-1)
    nm = Mf.sum(1)
    inf = (nm >= 1) & (nm <= informative_max)
    pair = (b[1:] == b[:-1]) & inf[1:] & inf[:-1]
    disj = float(((Mf[1:] & Mf[:-1]).sum(1) == 0)[pair].mean()) if pair.any() else float("nan")
    win_rate = M.astype(np.float32).mean(axis=1)
    p90 = float(np.percentile(_estimate_inbreeding_coef_batch(win_rate), 90))
    hybrid = bool(disj > ROUTE_DISJ_HYBRID)
    in_panel = bool(p90 < ROUTE_P90_INPANEL_HYB) if hybrid else bool(p90 > ROUTE_P90_INPANEL_HOMO)
    return dict(disj=disj, p90=p90, hybrid=hybrid, in_panel=in_panel,
                homo_scale=1.0 if hybrid else 0.0,
                switch_scale=1.0 if in_panel else ROUTE_OUT_SWITCH_SCALE)


# depth-aware decode knobs for supervised-heads models (calibrated on the 1x/0.1x calibration corpus,
# branch local/depth-recal): a harsher frozen read table and a founder (affinity) prior whose strength
# grows with row density, i.e. as the fixed 512-row windows shrink in bp. aff_w is multiplied by
# clamp((rows per Mb / aff_ref) ** aff_a, aff_min, aff_max); aff_ref is the 0.1x density.
DEPTH_KNOBS = {
    # v1: aff_w x2 at 0.1x (~525 rows/Mb), x16 at 1x (~4200), x32 at 2x; never below the 0.1x value
    "v1": dict(ll_del=-7.5, ll_div=-7.0, aff_ref=262.5, aff_a=1.0, aff_min=2.0, aff_max=float("inf")),
}


def rows_per_mb(row_bin):
    """Row density of a real sample: rows / summed per-contig bp span (row_bin = pos + contig << 40)."""
    rb = np.asarray(row_bin).reshape(-1)
    contig, pos = rb >> 40, rb & ((1 << 40) - 1)
    span = sum(int(pos[contig == c].max() - pos[contig == c].min()) for c in np.unique(contig))
    return rb.size / max(span / 1e6, 1e-9)


# Named inference presets. "placedfix_hetdel" (promoted 2026-10-16): inputs aligned with the PLACED fix
# (ropebwt3-phg local/placed-fix: 50-mer lift + --lift-chain-nb=3 --lift-chain-interp), presence-aware
# het-deletion pair emission (del_rho=0.1, del_win=0; homozygous pairs unaffected) and the router
# threshold for that alignment (PLACED-fix inputs raise disj with depth: eval-corpus non-hybrid <= 0.173 /
# hybrid >= 0.275 at 0.1x, <= 0.228 / >= 0.400 at 1x). Its ROUTE_DISJ_HYBRID only fits PLACED-fix inputs;
# old-alignment inputs keep the module default.
INFERENCE_PRESETS = {
    "placedfix_hetdel": dict(del_rho=0.1, del_win=0, route_disj_hybrid=0.25),
    # + hap_switch for router-hybrid samples, calibrated on the CALIBRATION corpus HYB rows (emE inputs,
    # 2026-10-23, branch local/hap-switch): at 0.1x (~525 rows/Mb) switches x0.6 on held-out (router
    # not-in-panel) hybrids only (cheaper switching helps OUT-HYB, hurts in-panel hybrids); at 1x (~4200
    # rows/Mb) switches x1.5 on every hybrid. The one/two split itself is inert (see hap_switch_nsw).
    "placedfix_hetdel_hs": dict(del_rho=0.1, del_win=0, route_disj_hybrid=0.25,
                                hap_switch=dict(levels=[(1500.0, 0.6, 0.6, True), (float("inf"), 1.5, 1.5, False)])),
    # + two-pass peel re-decode (peel_decode) of every router-hybrid sample, calibrated on the CALIBRATION
    # corpus HYB rows (emE inputs, 2026-10-23, branch local/peel-decode): 0.1x beta 0.75 gamma 2 one pass,
    # 1x beta 0.5 gamma 1.5 two alternating passes.
    "placedfix_hetdel_hs_peel": dict(del_rho=0.1, del_win=0, route_disj_hybrid=0.25,
                                     hap_switch=dict(levels=[(1500.0, 0.6, 0.6, True),
                                                             (float("inf"), 1.5, 1.5, False)]),
                                     peel=dict(levels=[(1500.0, 0.75, 2.0, 1), (float("inf"), 0.5, 1.5, 2)])),
}
# Kept as a name only: the factorised pair decode is now the default of every preset (identical calls).
# The per-window pair-free presets "..._haptrack" / "..._hapshort16" were removed with the per-window decode.
INFERENCE_PRESETS["placedfix_hetdel_hs_peel_hapfactor"] = dict(
    INFERENCE_PRESETS["placedfix_hetdel_hs_peel"], hap_decode=dict(mode="factor"))


# ---------------------------------------------------------------------------------------------------------------
# DECODING INVARIANT: WHOLE CHROMOSOME ONLY (decided 2026-12-21 by the project owner and colleagues).
# Every real-data decode is one path per contig (the encoder still runs per 512-row window; only the decode is
# per chromosome). There is no per-window decode mode, default or fallback, and reintroducing one needs an
# explicit decision of the project owner. Read CLAUDE.md, section "Decoding invariant: whole chromosome only",
# before changing anything here.
# ---------------------------------------------------------------------------------------------------------------
WHOLECHROM_DOC = 'CLAUDE.md, section "Decoding invariant: whole chromosome only"'
REMOVED_DECODES = ("viterbi", "window", "per-window", "perwindow", "marginal", "tiled", "overlap-stitch")


class PerWindowDecodeRemovedError(ValueError):
    """Raised whenever a per-window decode is requested: it was removed on purpose (see WHOLECHROM_DOC)."""


def per_window_removed(what):
    """The one error message for every request of a per-window decode (mode, preset, option or fallback)."""
    return PerWindowDecodeRemovedError(
        f"{what}: per-window decoding was removed on purpose on 2026-12-21. GRITS decodes every chromosome as ONE "
        f"path (decode='wholechrom', the only mode); there is no per-window mode, default or fallback. "
        f"Reintroducing one needs an explicit decision of the project owner; see {WHOLECHROM_DOC}. Results that "
        f"used per-window decoding are reproducible only from an older commit (e.g. f0662cb, branch "
        f"local/peel-wholechrom / grape-decode-modes).")


def hap_switch_nsw(nsw, one=1.0, two=1.0):
    """Per-haplotype switch pricing for the pair CRF. The trained transition already factorises over
    the two haplotypes: a pair change where one haplotype switches ((a,b)->(a,c), nsw=1) costs c plus the
    new founder's affinity prior, and a change where both switch (nsw=2) costs 2c plus both priors, i.e.
    the product of two independent single switches. hap_switch prices them separately at decode time:
    one-haplotype switches cost one*c, two-haplotype switches 2*two*c (affinity priors unchanged).
    one = two = 1 returns nsw itself; one = two = s is a plain switch-cost scale."""
    one, two = float(one), float(two)
    if one <= 0 or two <= 0:
        raise ValueError("hap_switch one/two must be > 0 (0 would make a switch look like a stay)")
    if one == 1.0 and two == 1.0:
        return nsw
    return torch.where(nsw == 1, torch.full_like(nsw, one),
                       torch.where(nsw == 2, torch.full_like(nsw, 2.0 * two), nsw))


def hap_switch_for_sample(hs, row_bin=None, dens=None):
    """(one, two, heldout_only) for a sample from a hap_switch spec: dict(one=, two=, heldout_only=), or
    dict(levels=[(max_rows_per_mb, one, two[, heldout_only]), ...]) picking the first level whose density
    bound covers the sample (depth-dependent; needs row_bin, or dens = rows/Mb to use instead); no level ->
    unchanged."""
    if "levels" not in hs:
        return float(hs.get("one", 1.0)), float(hs.get("two", 1.0)), bool(hs.get("heldout_only", False))
    if row_bin is None and dens is None:
        raise ValueError("hap_switch levels need row_bin (row density)")
    dens = rows_per_mb(row_bin) if dens is None else dens
    for lv in hs["levels"]:
        if dens <= lv[0]:
            return float(lv[1]), float(lv[2]), bool(lv[3]) if len(lv) > 3 else False
    return 1.0, 1.0, False


def peel_for_sample(pl, row_bin=None, dens=None):
    """(beta, gamma, iters, heldout_only) for a sample from a peel spec: dict(beta=, gamma=, iters=,
    heldout_only=), or dict(levels=[(max_rows_per_mb, beta, gamma, iters[, heldout_only]), ...]) picking the
    first level whose density bound covers the sample (needs row_bin, or dens = rows/Mb to use instead); no
    level -> None (off)."""
    if "levels" not in pl:
        return (float(pl.get("beta", 1.0)), float(pl.get("gamma", 1.0)), int(pl.get("iters", 1)),
                bool(pl.get("heldout_only", False)))
    if row_bin is None and dens is None:
        raise ValueError("peel levels need row_bin (row density)")
    dens = rows_per_mb(row_bin) if dens is None else dens
    for lv in pl["levels"]:
        if dens <= lv[0]:
            return float(lv[1]), float(lv[2]), int(lv[3]), bool(lv[4]) if len(lv) > 4 else False
    return None


@torch.no_grad()
def phase_pair_path(lo, hi):
    """Split an unordered pair path ([B,T] low/high founder) into two haplotype tracks (a, b) with the fewest
    track changes: at each row the pair is oriented to keep whichever founder continues a track. Long sequences
    (whole chromosomes) run the same rule as a compiled CPU loop (_np_phase); identical result."""
    if lo.shape[1] > LONG_ROWS:
        a, b = _np_phase(lo.cpu().numpy().astype(np.int64), hi.cpu().numpy().astype(np.int64))
        return torch.from_numpy(a).to(lo.device, lo.dtype), torch.from_numpy(b).to(hi.device, hi.dtype)
    a = torch.empty_like(lo); b = torch.empty_like(hi)
    a[:, 0], b[:, 0] = lo[:, 0], hi[:, 0]
    for t in range(1, lo.shape[1]):
        l, h, pa, pb = lo[:, t], hi[:, t], a[:, t - 1], b[:, t - 1]
        swap = ~((l == pa) | (h == pb)) & ((h == pa) | (l == pb))
        a[:, t] = torch.where(swap, h, l)
        b[:, t] = torch.where(swap, l, h)
    return a, b


@torch.no_grad()
def peel_fixed_track(a, b, match):
    """Per row the founder of the more confidently called haplotype track. Segments = maximal runs where both
    tracks are constant; a track's confidence over a segment is its UNIQUE read support (rows its founder
    MATCHes and the other track's founder does not). Ties (incl. homozygous segments) fix track a."""
    B, T = a.shape
    ma, mb = match.gather(2, a.unsqueeze(-1)).squeeze(-1), match.gather(2, b.unsqueeze(-1)).squeeze(-1)
    chg = torch.zeros(B, T, dtype=torch.long, device=a.device)
    chg[:, 1:] = ((a[:, 1:] != a[:, :-1]) | (b[:, 1:] != b[:, :-1])).long()
    seg = chg.cumsum(1)
    sa = torch.zeros(B, T, device=a.device).scatter_add_(1, seg, (ma & ~mb).float())
    sb = torch.zeros(B, T, device=a.device).scatter_add_(1, seg, (mb & ~ma).float())
    fix_a = sa.gather(1, seg) >= sb.gather(1, seg)
    return torch.where(fix_a, a, b)


@torch.no_grad()
def peel_row_emission(model, emis_p, mf, fixed, beta, gamma):
    """The peel re-decode's row term (any leading shape [..., P]): pairs without the fixed founder are masked
    out (-1e4); the pair emission is x beta on rows the fixed founder MATCHes (mf) and x gamma elsewhere."""
    w = torch.where(mf, torch.full_like(mf, beta, dtype=emis_p.dtype),
                    torch.full_like(mf, gamma, dtype=emis_p.dtype))
    has = (model.pi.view(1, 1, -1) == fixed.unsqueeze(-1)) | (model.pj.view(1, 1, -1) == fixed.unsqueeze(-1))
    return (emis_p.float() * w.unsqueeze(-1)).masked_fill(~has, -1e4)


@torch.no_grad()
def _peel_redecode_window(model, emis_p, c, match, fixed, beta, gamma):
    """WINDOW-LEVEL PRIMITIVE (tests / lattice checks only; never called by inference, which decodes whole
    chromosomes: peel_decode_wholechrom / hap_decode_wholechrom). One peel pass: haploid re-decode of the haplotype NOT carried by `fixed` ([B,T] founder per row).
    The other haplotype's founder is held at `fixed`, so only pairs (fixed_t, k) are allowed; the row term is
    the model's own pair emission emis_p[(fixed_t, k)] (gated presence-aware mixture + het/dosage terms)
    tempered per row: x beta on rows the fixed founder MATCHes (the row is probably the fixed haplotype's
    read, so it is ambiguous about k: down-weight), x gamma on the other rows (the fixed founder cannot
    explain them, so they must come from the free haplotype). Transitions are the model's (crf_decode).
    beta = gamma = 1 is the pass-1 Viterbi restricted to pass 1's own fixed track = pass 1's path.
    Returns ([B,T] pair path, [B,T] free founder)."""
    mf = match.gather(2, fixed.unsqueeze(-1)).squeeze(-1)                         # [B,T] bool
    e2 = peel_row_emission(model, emis_p, mf, fixed, beta, gamma)
    path = model.crf_decode(e2, c)
    lo, hi = model.pi[path], model.pj[path]
    return path, torch.where(lo == fixed, hi, lo)


@torch.no_grad()
def _peel_decode_window(model, emis_p, c, tern, pass1, beta, gamma, iters=1):
    """WINDOW-LEVEL PRIMITIVE (tests only; inference uses peel_decode_wholechrom / hap_decode_wholechrom).
    Two-pass "peel" decode for a hybrid window batch. pass1 [B,T] = the normal pair Viterbi path. Its two
    haplotype tracks are phased (phase_pair_path); per segment the track with more unique read support is
    fixed and the other is re-decoded by peel_redecode. iters >= 2 alternates: fix the re-decoded haplotype,
    re-decode the first one, and so on. tern [B,T,K] real ternary (the null founder never MATCHes)."""
    Kf = model.num_parents
    match = tern.round() == TERN_MATCH                                           # [B,T,Kf]
    match = torch.cat([match, torch.zeros_like(match[..., :1])], -1)            # + null founder
    a, b = phase_pair_path(model.pi[pass1], model.pj[pass1])
    fixed = peel_fixed_track(a, b, match)
    path = pass1
    for _ in range(max(int(iters), 1)):
        path, free = _peel_redecode_window(model, emis_p, c, match, fixed, beta, gamma)
        fixed = free
    return path


@torch.no_grad()
def peel_decode_wholechrom(model, E, C, V, I, contig, device, tern, pass1, beta, gamma, iters=1, own=None):
    """peel_decode on the whole-chromosome lattice (decode="wholechrom"): the same steps with each contig's
    owned rows laid end to end as ONE track instead of per 512-row window. pass1 [N*T] = the whole-chromosome
    pair path (_viterbi_wholechrom); it is phased per contig (phase_pair_path), the better-supported track is
    fixed per segment (peel_fixed_track), and the other haplotype is re-decoded by _viterbi_wholechrom over the
    pairs (fixed, k) with peel_row_emission rows; iters >= 2 alternates. tern [N,T,K] real ternary. Returns
    [N*T] pair indices (rows a window does not own are meaningless, as in _viterbi_wholechrom)."""
    N, T = tern.shape[:2]
    match = torch.as_tensor(np.round(np.asarray(tern)) == TERN_MATCH)             # [N,T,Kf]
    match = torch.cat([match, torch.zeros_like(match[..., :1])], -1).reshape(N * T, -1)   # + null founder
    pass1 = torch.as_tensor(pass1).long().cpu()
    rows = [sw * T + sp for sw, sp in _wholechrom_rows(contig, own, N, T)]
    L = max(len(r) for r in rows)
    # pad each contig to L by repeating its last row (no new segment) with no MATCH (no read support)
    idx = torch.tensor(np.stack([np.concatenate([r, np.full(L - len(r), r[-1])]) for r in rows]))
    pad = torch.tensor(np.stack([np.arange(L) >= len(r) for r in rows]))
    p = pass1[idx]
    a, b = phase_pair_path(model.pi.cpu()[p], model.pj.cpu()[p])
    fixed_c = peel_fixed_track(a, b, match[idx] & ~pad.unsqueeze(-1))
    fixed = torch.zeros(N * T, dtype=torch.long)
    fixed[idx[~pad]] = fixed_c[~pad]
    path = pass1
    for _ in range(max(int(iters), 1)):
        mf = match.gather(1, fixed.unsqueeze(-1)).squeeze(-1)
        path = _viterbi_wholechrom(model, E, C, V, I, contig, device, own=own, peel=(fixed, mf, beta, gamma))
        lo, hi = model.pi.cpu()[path], model.pj.cpu()[path]
        fixed = torch.where(lo == fixed, hi, lo)
    return path


def row_gaps_bp(row_bin, N, T):
    """[N,T] float32 bp gap between each row and the previous row of its window (|pos_t - pos_t-1|, row_bin =
    pos + contig << 40; mirror-padded windows run backwards, hence abs). Row 0 has no previous row in the
    window: it gets row 1's gap (the same convention as the per-row switch cost, whose c[:,0] copies c[:,1])."""
    pos = (np.asarray(row_bin).reshape(N, T) & ((1 << 40) - 1)).astype(np.float64)
    gap = np.zeros((N, T), np.float32)
    if T > 1:
        gap[:, 1:] = np.abs(np.diff(pos, axis=1))
        gap[:, 0] = gap[:, 1]
    return gap


def gap_scaled_cost(c, c_offset, gscale):
    """xo_gap= option: rescale the heads-mode per-row switch cost c (= -logit p + c_offset, p = the model's
    switch probability for the transition into the row) to a genomic-distance hazard. h = -log(1 - p) is the
    model's hazard per transition; the new switch probability is 1 - exp(-h * gscale), gscale = gap_bp /
    xo_gap, so a transition spanning exactly xo_gap bp keeps its cost and the expected switches per bp no
    longer depend on how many rows the reads put in a bp. Same clamps as _heads_crf."""
    p = torch.sigmoid(c_offset - c.float())
    h = -torch.log1p(-p)
    pn = (-torch.expm1(-h * gscale)).clamp(1e-12, 1 - 1e-4)
    return (-torch.log(pn) + torch.log1p(-pn) + c_offset).to(c.dtype)
# --------------------------------------------------------------------------- #
#  Per-haplotype (pair-free) decode                                            #
# --------------------------------------------------------------------------- #
# The diploid CRF scores an unordered founder pair per row. Its transition is the product of two
# independent haplotype switches (a change of one member costs c plus the new founder's affinity prior,
# of both 2c plus both priors; see hap_switch_nsw), so holding one haplotype's founder sequence f fixed
# leaves a chain over K states ("the slice": pairs {f_t, k}) whose exact pair transitions can be maximised
# in O(K) per row. hap_decode never builds the P = K(K+1)/2 pair lattice: it starts from the homozygous
# (diagonal) Viterbi, then alternately holds one haplotype track fixed and re-decodes the other over its
# slice. Each step is an exact Viterbi over a set of pair paths that contains the current one, so the pair
# CRF score never decreases (coordinate ascent on the pair objective). The peel passes then run on top
# exactly as in peel_decode, also over slices. Cost per window: O(T * K * (iterations + 1)) time and
# O(T * K) memory, vs O(T * P^2) / O(P^2) for the pair Viterbi.

def pf_slice_emission(model, f=None):
    """[B,T,K] pair emission E({f_t, k}) for every founder k (K = num_parents + 1 incl. the null founder),
    from model._pf (set by a pair-free forward). f [B,T] long fixed founder per row; None = the diagonal
    (homozygous pairs {k, k}). The same floats as _heads_crf's emis_p at those pair indices."""
    pf = model._pf
    ll, lw = pf["ll"], pf["lw"]
    B, T, K = ll.shape
    ar = torch.arange(K, device=ll.device)
    if f is None:
        lf, lwf = ll, lw
        same = torch.ones(1, 1, K, dtype=torch.bool, device=ll.device)
    else:
        fi = f.unsqueeze(-1)
        lf = ll.gather(2, fi)
        lwf = None if lw is None else lw.gather(2, fi)
        same = ar.view(1, 1, K) == fi
    if lw is not None:
        mix = torch.logaddexp(lwf + lf, lw + ll) - torch.logaddexp(lwf, lw)
    else:
        mix = torch.logaddexp(lf, ll) - math.log(2.0)
    e = torch.logaddexp(pf["log_g"] + mix, pf["log_1mg"])
    if pf["lq"] is not None:
        e = e + torch.where(same, pf["lq"][0], pf["lq"][1])
    if pf["dos"] is not None:
        dw, deleted, logp = pf["dos"]
        dobs = deleted + (deleted if f is None else deleted.gather(2, f.unsqueeze(-1)))
        e = e + dw * logp.gather(2, dobs)
    Kf = pf["Kf"]
    if pf["nonull"]:
        bad = ar.view(1, 1, K) == Kf
        if f is not None:
            bad = bad | (f.unsqueeze(-1) == Kf)
        e = e.masked_fill(bad, -1e4)
    if pf["homo"] and f is not None:
        e = e.masked_fill(~same, -1e4)
    return e


def _first_max(x):
    """(value, first index) of the max over the last dim."""
    i = x.argmax(-1)
    return x.gather(-1, i.unsqueeze(-1)).squeeze(-1), i


def _pick(cands):
    """cands: list of (value [B,K], source [B,K]). Max value; ties -> the smallest source, which is the
    pair Viterbi's first-index rule (within a slice, pair index increases with the free founder)."""
    v = torch.stack([x for x, _ in cands], -1)
    s = torch.stack([y for _, y in cands], -1)
    best = v.max(-1).values
    big = torch.iinfo(torch.long).max
    src = torch.where(v == best.unsqueeze(-1), s, torch.full_like(s, big)).min(-1).values
    return best, src


def _hap_switch_scalars(model):
    one, two = getattr(model, "_hs_scalars", None) or (1.0, 1.0)
    return float(one), 2.0 * float(two)


def _viterbi_scan(step, delta, rows, T, S, bp_dtype=torch.int32, graph=False, chunk=256, bp_device=None):
    """Run step(delta, r) -> (delta, src [B,S]) for t = 1..T-1, r = {name: rows[name][:, t]} (rows: [B,T,...]
    tensors). Returns (final delta, bp [T-1,B,S]). graph=True (CUDA only): the same step ops captured once into
    a CUDA graph of `chunk` rows and replayed per chunk (rows past T in the last chunk need rows['v'] = False,
    which every step treats as "state unchanged"); used for long whole-chromosome sequences, where the eager
    loop is bound by kernel-launch overhead. The kernels and their order are the same, so the result is too.
    bp_device (None = delta's device): where the [T-1,B,S] backpointers are kept, e.g. "cpu" for a whole
    chromosome whose backpointers do not fit on the GPU (filled chunk by chunk from a GPU buffer; same values)."""
    B = delta.shape[0]
    dev = delta.device
    off = bp_device is not None and torch.device(bp_device).type != dev.type
    bp = torch.zeros(max(T - 1, 0), B, S, dtype=bp_dtype, device=bp_device if off else dev)
    if not graph or T - 1 <= chunk or dev.type != "cuda":
        if not off:
            for t in range(1, T):
                delta, src = step(delta, {k: v[:, t] for k, v in rows.items()})
                bp[t - 1] = src.to(bp_dtype)
            return delta, bp
        buf = torch.zeros(chunk, B, S, dtype=bp_dtype, device=dev)
        for t0 in range(1, T, chunk):
            n = min(chunk, T - t0)
            for j in range(n):
                delta, src = step(delta, {k: v[:, t0 + j] for k, v in rows.items()})
                buf[j] = src.to(bp_dtype)
            bp[t0 - 1:t0 - 1 + n].copy_(buf[:n])
        return delta, bp
    stat = {k: v[:, 1:1 + chunk].clone() for k, v in rows.items()}
    sd = delta.clone()
    sbp = torch.zeros(chunk, B, S, dtype=bp_dtype, device=delta.device)

    def body():
        d = sd
        for j in range(chunk):
            d, src = step(d, {k: v[:, j] for k, v in stat.items()})
            sbp[j].copy_(src.to(bp_dtype))
        sd.copy_(d)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()                                                   # warm-up outside the graph
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    sd.copy_(delta)
    for t0 in range(1, T, chunk):
        n = min(chunk, T - t0)
        for k, v in stat.items():
            v[:, :n].copy_(rows[k][:, t0:t0 + n])
        if n < chunk:
            stat["v"][:, n:] = False
        g.replay()
        bp[t0 - 1:t0 - 1 + n].copy_(sbp[:n])
    return sd.clone(), bp


def _backtrace(bp, last, device):
    """[B,T] long path from backpointers bp [T-1,B,S] (any device; a CPU bp is traced in numpy) and the last
    row's states last [B]; returned on `device`."""
    T = bp.shape[0] + 1
    B = last.shape[0]
    if T > LONG_ROWS and bp.is_cuda and _wcf.available(bp.device):     # compiled GPU loop, no copy to the CPU
        return _wcf.backtrace(bp, last).to(device)
    if T > LONG_ROWS:
        out = _np_backtrace(bp.cpu().numpy(), last.cpu().numpy().astype(np.int64))
        return torch.from_numpy(out).to(device)
    path = torch.zeros(B, T, dtype=torch.long, device=bp.device)
    path[:, T - 1] = last.to(bp.device)
    for t in range(T - 2, -1, -1):
        path[:, t] = bp[t].gather(1, path[:, t + 1].unsqueeze(1)).squeeze(1).long()
    return path.to(device)


def _scan_rows(model, c, valid, B, T, dev):
    """The per-row inputs every scan step needs: c, la, aw (per row, or the window's broadcast) and v."""
    pf = model._pf
    la, aw = pf["la"], pf["aw"]
    if la.dim() == 2:
        la, aw = la.unsqueeze(1).expand(B, T, -1), aw.view(-1).unsqueeze(1).expand(B, T)
    v = torch.ones(B, T, dtype=torch.bool, device=dev) if valid is None else valid
    return dict(c=c.float(), la=la, aw=aw, v=v)


def _scan_update(delta, new, src, v, ident):
    vt = v.view(-1, 1)
    return torch.where(vt, new, delta), torch.where(vt, src, ident)


@torch.no_grad()
def hap_homo_viterbi(model, E, c, valid=None, graph=False):
    """Homozygous-only Viterbi over K states: the pair Viterbi restricted to the diagonal {k, k} (the router's
    non-hybrid decode), O(K) per row. E [B,T,K] diagonal emission, c [B,T]. Returns [B,T] founder path.
    model._pf la / aw may be per row ([B,T,K] / [B,T], whole-chromosome sequences); valid [B,T] bool (None =
    all rows): rows past a sequence's end leave the state unchanged (padded batch of chromosomes); graph: see
    _viterbi_scan."""
    pf = model._pf
    la, aw = pf["la"], pf["aw"]
    rowwise = la.dim() == 3
    s1, s2 = _hap_switch_scalars(model)
    sb = model.stay_bonus.float()
    B, T, K = E.shape
    E = E.float(); c = c.float()
    ar = torch.arange(K, device=E.device).expand(B, K)
    la0, aw0 = (la[:, 0], aw[:, 0]) if rowwise else (la, aw)
    awc = aw0.view(-1, 1)
    delta = E[:, 0] + awc * (la0 + la0) + 0.0

    def step(delta, r):
        awc = r["aw"].view(-1, 1)
        tp2 = awc * (r["la"] + r["la"])                           # entering {k,k} from {i,i}: 2 new k
        ct = r["c"].view(-1, 1)
        tr_stay = (-ct) * 0.0 + sb
        tr_sw = ((-ct) * s2 + sb * 0.0) + tp2
        m1, i1 = _first_max(delta)
        d2 = delta.scatter(1, i1.unsqueeze(1), float("-inf"))
        m2, i2 = _first_max(d2)
        ex = i1.unsqueeze(1) == ar                                # generic source must differ from k
        mg = torch.where(ex, m2.unsqueeze(1), m1.unsqueeze(1))
        ig = torch.where(ex, i2.unsqueeze(1), i1.unsqueeze(1))
        best, src = _pick([(delta + (tr_stay + 0.0 * tp2), ar), (mg + tr_sw, ig.expand(B, K))])
        return _scan_update(delta, r["e"] + best, src, r["v"], ar)
    rows = _scan_rows(model, c, valid, B, T, E.device)
    rows["e"] = E
    if _wcf.available(E.device):                   # fused row recursion, same calls (wholechrom_fast)
        delta, bp = _wcf.scan("homo", delta, rows, T, K, torch.int32, None, (s1, s2, float(sb)))
    else:
        delta, bp = _viterbi_scan(step, delta, rows, T, K, graph=graph)
    return _backtrace(bp, delta.argmax(1), E.device)


@torch.no_grad()
def hap_slice_viterbi(model, E, c, f, valid=None, graph=False):
    """Exact pair Viterbi restricted to the slice {f_t, k}: E [B,T,K] slice emission (pf_slice_emission(f),
    optionally tempered), c [B,T], f [B,T] fixed founder. Transitions are the pair CRF's own (multiset
    founder changes; hap_switch scaling via model._hs_scalars; affinity prior of each newly entered founder),
    including the phase-free moves: when f changes a -> a' a free b = a' may become a at no switch cost.
    O(K) per row. Returns [B,T] free founder; the pair at t is {f_t, free_t}. Per-row la / aw, valid and graph
    as hap_homo_viterbi."""
    pf = model._pf
    la_all, aw_all = pf["la"], pf["aw"]
    rowwise = la_all.dim() == 3
    s1, s2 = _hap_switch_scalars(model)
    sb = model.stay_bonus.float()
    B, T, K = E.shape
    E = E.float(); c = c.float()
    dev = E.device
    ar = torch.arange(K, device=dev).expand(B, K)
    la, aw = (la_all[:, 0], aw_all[:, 0]) if rowwise else (la_all, aw_all)
    awc = aw.view(-1, 1)
    f0 = f[:, :1]
    delta = E[:, 0] + awc * (la.gather(1, f0) + la) + 0.0
    ninf = float("-inf")

    def step(delta, r):
        la, awc = r["la"], r["aw"].view(-1, 1)
        a = r["a"].view(-1, 1); a2 = r["a2"].view(-1, 1)          # [B,1]
        ct = r["c"].view(-1, 1)
        tr_stay = (-ct) * 0.0 + sb + awc * 0.0
        base1 = (-ct) * s1 + sb * 0.0
        tr1 = base1 + awc * (la + 0.0)                            # one new founder k          [B,K]
        tr1a = base1 + awc * (la.gather(1, a2) + 0.0)             # one new founder a'         [B,1]
        tr2 = ((-ct) * s2 + sb * 0.0) + awc * (la.gather(1, a2) + la)   # new a' and k        [B,K]
        m1, i1 = _first_max(delta)
        d2 = delta.scatter(1, i1.unsqueeze(1), ninf)
        m2, i2 = _first_max(d2)
        m3, i3 = _first_max(d2.scatter(1, i2.unsqueeze(1), ninf))
        m1, i1, m2, i2, m3, i3 = (x.unsqueeze(1) for x in (m1, i1, m2, i2, m3, i3))
        # best source excluding {k}
        e1 = i1 == ar
        mx_k, ix_k = torch.where(e1, m2, m1), torch.where(e1, i2, i1)
        # best source excluding {a'}  (per row)
        e1a = i1 == a2
        mx_a, ix_a = torch.where(e1a, m2, m1), torch.where(e1a, i2, i1)
        # best source excluding {a', k}
        x1 = (i1 == a2) | (i1 == ar)
        x2 = (i2 == a2) | (i2 == ar)
        mx_ak = torch.where(~x1, m1, torch.where(~x2, m2, m3))
        ix_ak = torch.where(~x1, i1, torch.where(~x2, i2, i3))
        d_a2 = delta.gather(1, a2)                                # [B,1]
        # fixed track stays (a == a'): stay, or a one-founder switch to k
        v_same, s_same = _pick([(delta + tr_stay, ar), (mx_k + tr1, ix_k)])
        # fixed track changes a -> a': column k == a (phase swap, free) vs others
        v_ka, s_ka = _pick([((d_a2 + tr_stay).expand(B, K), a2.expand(B, K)),
                            ((mx_a + tr1a).expand(B, K), ix_a.expand(B, K))])
        c4 = torch.where(ar == a2, torch.full_like(delta, ninf), delta + tr1a)
        v_ko, s_ko = _pick([(d_a2 + tr1, a2.expand(B, K)), (c4, ar), (mx_ak + tr2, ix_ak)])
        v_diff = torch.where(ar == a, v_ka, v_ko)
        s_diff = torch.where(ar == a, s_ka, s_ko)
        same = a == a2
        best = torch.where(same, v_same, v_diff)
        src = torch.where(same, s_same, s_diff)
        return _scan_update(delta, r["e"] + best, src, r["v"], ar)
    rows = _scan_rows(model, c, valid, B, T, dev)
    rows["e"] = E
    rows["a"] = torch.cat([f[:, :1], f[:, :-1]], 1)               # row t: the fixed founder at t-1
    rows["a2"] = f
    if _wcf.available(dev):                        # fused row recursion, same calls (wholechrom_fast)
        delta, bp = _wcf.scan("slice", delta, rows, T, K, torch.int32, None, (s1, s2, float(sb)))
    else:
        delta, bp = _viterbi_scan(step, delta, rows, T, K, graph=graph)
    return _backtrace(bp, delta.argmax(1), dev)


@torch.no_grad()
def hap_pair_score(model, lo, hi, c):
    """Pair-CRF path score of the unordered pair path (lo, hi) [B,T] under model._pf (diagnostic; O(T))."""
    pf = model._pf
    la, aw = pf["la"], pf["aw"]
    s1, s2 = _hap_switch_scalars(model)
    sb = float(model.stay_bonus)
    E = pf_slice_emission(model, lo).gather(2, hi.unsqueeze(-1)).squeeze(-1)        # [B,T]
    sc = E.sum(1) + aw * (la.gather(1, lo[:, :1]) + la.gather(1, hi[:, :1])).squeeze(1)
    for t in range(1, lo.shape[1]):
        p = [lo[:, t - 1], hi[:, t - 1]]; q = [lo[:, t], hi[:, t]]
        # multiset difference q - p (at most 2 new founders)
        keep_lo = (q[0] == p[0]) | (q[0] == p[1])
        used = torch.where(q[0] == p[0], 0, torch.where(q[0] == p[1], 1, -1))
        keep_hi = ((q[1] == p[0]) & (used != 0)) | ((q[1] == p[1]) & (used != 1))
        nnew = (~keep_lo).long() + (~keep_hi).long()
        newp = aw * (torch.where(~keep_lo, la.gather(1, q[0].unsqueeze(1)).squeeze(1), 0.0)
                     + torch.where(~keep_hi, la.gather(1, q[1].unsqueeze(1)).squeeze(1), 0.0))
        ct = c[:, t].float()
        sc = sc + torch.where(nnew == 0, sb, torch.where(nnew == 1, -ct * s1, -ct * s2) + newp)
    return sc


_LOCAL_TABLES = {}


def _local_pair_tables(N, device):
    """Cached pair tables over N local candidate slots (+ slot N = 'no new founder')."""
    key = (N, str(device))
    if key not in _LOCAL_TABLES:
        pi, pj, _pt, nsw = build_pair_tables(N)
        n1, n2 = _new_founder_tables(pi, pj, nsw)
        _LOCAL_TABLES[key] = tuple(x.to(device) for x in (pi, pj, nsw, n1, n2))
    return _LOCAL_TABLES[key]


def pf_pair_emission(model, gi, gj):
    """[B,T,Q] pair emission E({gi_q, gj_q}) for per-window founder pairs gi, gj [B,Q] (pair-free model state)."""
    pf = model._pf
    ll, lw = pf["ll"], pf["lw"]
    B, T, K = ll.shape
    ii = gi.unsqueeze(1).expand(B, T, -1)
    jj = gj.unsqueeze(1).expand(B, T, -1)
    li, lj = ll.gather(2, ii), ll.gather(2, jj)
    if lw is not None:
        wi, wj = lw.gather(2, ii), lw.gather(2, jj)
        mix = torch.logaddexp(wi + li, wj + lj) - torch.logaddexp(wi, wj)
    else:
        mix = torch.logaddexp(li, lj) - math.log(2.0)
    e = torch.logaddexp(pf["log_g"] + mix, pf["log_1mg"])
    same = (gi == gj).unsqueeze(1)
    if pf["lq"] is not None:
        e = e + torch.where(same, pf["lq"][0], pf["lq"][1])
    if pf["dos"] is not None:
        dw, deleted, logp = pf["dos"]
        e = e + dw * logp.gather(2, deleted.gather(2, ii) + deleted.gather(2, jj))
    Kf = pf["Kf"]
    if pf["nonull"]:
        e = e.masked_fill(((gi == Kf) | (gj == Kf)).unsqueeze(1), -1e4)
    if pf["homo"]:
        e = e.masked_fill(~same, -1e4)
    return e


@torch.no_grad()
def hap_shortlist(model, tracks, tern, n):
    """[B,n] distinct candidate founders per window: every founder on the given [B,T] tracks (most rows first),
    then the most-MATCHed founders of the window, then the highest-affinity ones. Linear in K."""
    pf = model._pf
    B, T, K = pf["ll"].shape
    dev = pf["ll"].device
    score = torch.zeros(B, K, device=dev)
    for tr in tracks:
        score.scatter_add_(1, tr, torch.full(tr.shape, 1e6, device=dev))
    match = (tern.round() == TERN_MATCH).float().sum(1)                       # [B,Kf]
    score[:, :match.shape[1]] += match * 1e2
    score += pf["la"] - pf["la"].min()                                         # tie-break by affinity
    return score.topk(min(n, K), dim=1).indices


@torch.no_grad()
def hap_shortlist_pair_viterbi(model, c, cand):
    """Exact pair-CRF Viterbi restricted to pairs of the per-window candidate founders cand [B,N] (distinct):
    O(T * (N(N+1)/2)^2), independent of the panel size. Returns (lo, hi) [B,T] global founders."""
    pf = model._pf
    B, N = cand.shape
    dev = cand.device
    pi, pj, nsw, n1, n2 = _local_pair_tables(N, dev)
    gi, gj = cand[:, pi], cand[:, pj]                                          # [B,Q]
    E = pf_pair_emission(model, gi, gj)
    la, aw = pf["la"], pf["aw"]
    la_c = torch.cat([la.gather(1, cand), torch.zeros(B, 1, device=dev)], 1)    # [B,N+1], slot N = none
    trans_prior = aw.view(-1, 1, 1) * (la_c[:, n1] + la_c[:, n2])
    init_prior = aw.view(-1, 1) * (la.gather(1, gi) + la.gather(1, gj))
    one, two = getattr(model, "_hs_scalars", None) or (1.0, 1.0)
    nsw_s = hap_switch_nsw(nsw, one, two)
    path = crf_viterbi_prior(E, c, nsw_s, model.stay_bonus, trans_prior, init_prior)
    a, b = gi.gather(1, path), gj.gather(1, path)
    return torch.minimum(a, b), torch.maximum(a, b)


def _pair_row_emission(pf, t, gi, gj):
    """[B,C] pair emission at row t for per-window founder pairs gi, gj [B,C] (same ops as pf_slice_emission)."""
    return _pair_row_emission_r(pf, _pf_row(pf, t), gi, gj)


def _pf_rows(pf):
    """The [B,T,...] row tensors of a pair-free state, flat by name (for _viterbi_scan)."""
    r = dict(ll=pf["ll"], log_g=pf["log_g"], log_1mg=pf["log_1mg"])
    if pf["lw"] is not None:
        r["lw"] = pf["lw"]
    if pf["lq"] is not None:
        r["lq0"], r["lq1"] = pf["lq"]
    if pf["dos"] is not None:
        r["dw"], r["deleted"], r["logp"] = pf["dos"]
    return r


def _pf_row(pf, t):
    return {k: v[:, t] for k, v in _pf_rows(pf).items()}


def _pair_row_emission_r(pf, r, gi, gj):
    """_pair_row_emission from one row's tensors r (_pf_row) and pf's flags."""
    ll = r["ll"]
    li, lj = ll.gather(1, gi), ll.gather(1, gj)
    if pf["lw"] is not None:
        w = r["lw"]
        wi, wj = w.gather(1, gi), w.gather(1, gj)
        mix = torch.logaddexp(wi + li, wj + lj) - torch.logaddexp(wi, wj)
    else:
        mix = torch.logaddexp(li, lj) - math.log(2.0)
    e = torch.logaddexp(r["log_g"] + mix, r["log_1mg"])
    same = gi == gj
    if pf["lq"] is not None:
        e = e + torch.where(same, r["lq0"], r["lq1"])
    if pf["dos"] is not None:
        dl = r["deleted"]
        e = e + r["dw"] * r["logp"].gather(1, dl.gather(1, gi) + dl.gather(1, gj))
    Kf = pf["Kf"]
    if pf["nonull"]:
        e = e.masked_fill((gi == Kf) | (gj == Kf), -1e4)
    if pf["homo"]:
        e = e.masked_fill(~same, -1e4)
    return e


_PAIR_IDX = {}


def _pair_index_tables(K, device):
    """Vectorised (pi, pj, pair_table) over K founders in build_pair_tables' order, without its O(P^2) loops."""
    key = (K, str(device))
    if key not in _PAIR_IDX:
        iu = torch.triu_indices(K, K, device=device)
        pi, pj = iu[0], iu[1]
        pt = torch.empty(K, K, dtype=torch.long, device=device)
        ar = torch.arange(pi.numel(), device=device)
        pt[pi, pj] = ar
        pt[pj, pi] = ar
        _PAIR_IDX[key] = (pi, pj, pt)
    return _PAIR_IDX[key]


class FactorisedDecodeAssumptionError(ValueError):
    """The switch costs of a sample break an assumption of the exact factorised pair Viterbi; decode it with the
    full whole-chromosome pair lattice (hap_decode="lattice") instead."""


def check_factor_assumptions(c, la, aw, s1, s2, sb, valid=None, chunk=65536):
    """Raise FactorisedDecodeAssumptionError unless the factorised pair Viterbi (hap_factor_pair_viterbi) is exact
    for these switch costs. Its "switch both haplotypes" candidate takes the best of ALL previous pairs, including
    pairs that share a founder with the target or equal it, and prices them as a two-haplotype switch. That is exact
    iff no such source is credited more than its true transition, i.e. on every transition row t (1..T-1, valid
    rows) with m_t = max_k aw_t * la_t,k (the largest affinity-prior term of one newly entered founder):
      (a) two-haplotype switch <= one-haplotype switch:  c_t * (s2 - s1) >= m_t
      (b) two-haplotype switch <= stay:                  -c_t * s2 + 2 m_t <= sb
    c [B,T] per-row switch cost, la [B,T,K] or [B,K], aw [B,T] or [B], s1 / s2 the one / two-haplotype switch
    multipliers (_hap_switch_scalars), sb the stay bonus. The trained heads satisfy both with a wide margin
    (c > 0, la <= 0, aw >= 0, s1 = 1, s2 = 2); they can fail for an xo_gap rescale that makes c negative over
    long gaps, or a hap_switch with 2 * two < one."""
    B, T = c.shape
    if T < 2:
        return
    cf = c[:, 1:].float()
    if la.dim() == 2:
        m = (aw.view(-1, 1).float() * la.float()).amax(-1, keepdim=True).expand(B, T - 1)
    else:                                               # per row, in row chunks (no full [B,T,K] temporary)
        awr = aw.view(B, T)
        m = torch.cat([(awr[:, t0:t0 + chunk, None].float() * la[:, t0:t0 + chunk].float()).amax(-1)
                       for t0 in range(1, T, chunk)], 1)
    sbf = float(sb)
    bad_a = cf * (s2 - s1) < m
    bad_b = -cf * s2 + 2.0 * m > sbf
    if valid is not None:
        v = valid[:, 1:].to(bad_a.device)
        bad_a, bad_b = bad_a & v, bad_b & v
    na, nb = int(bad_a.sum()), int(bad_b.sum())
    if na == 0 and nb == 0:
        return
    why = []
    if na:
        why.append(f"(a) a two-haplotype switch scores above a one-haplotype switch on {na} rows "
                   f"(needs c*(s2-s1) >= max_k aw*la_k; s1={s1:g}, s2={s2:g}, min c={float(cf[bad_a].min()):.4g})")
    if nb:
        why.append(f"(b) a two-haplotype switch scores above staying on {nb} rows "
                   f"(needs -c*s2 + 2*max_k aw*la_k <= stay bonus {sbf:.4g}; min c={float(cf[bad_b].min()):.4g})")
    raise FactorisedDecodeAssumptionError(
        "the exact factorised pair decode does not apply to these switch costs: " + "; ".join(why) + ". Usual "
        "causes: xo_gap= making the switch cost c negative over long row gaps, or hap_switch with 2*two < one. "
        "Decode this sample with the full whole-chromosome pair lattice (hap_decode=\"lattice\", exact for any "
        "costs, slower), or change xo_gap / hap_switch. (No per-window decode exists; see " + WHOLECHROM_DOC + ".)")


@torch.no_grad()
def hap_factor_pair_viterbi(model, c, valid=None, graph=False, bp_device=None):
    """Exact pair-CRF Viterbi in O(K^2) per row instead of O(P^2) = O(K^4): the pair transition factorises per
    haplotype, so the best predecessor of {x, y} is the best of: stay; keep x and switch the other haplotype to
    y (max over {x, z}, z != y: per-founder row maxima of the pair scores); keep y, switch to x; or switch both
    (global max). Never builds [P,P] tensors; emissions are made one row at a time from the pair-free model
    state. Exact, with the pair Viterbi's first-index tie rule, when the switch costs meet the two conditions of
    check_factor_assumptions (sufficient: c >= 0, affinity prior aw * la <= 0, s2 >= s1 and stay bonus >= 0, as
    for the trained heads with the default hap_switch). The costs are checked first: a sample that breaks the
    conditions raises FactorisedDecodeAssumptionError instead of getting a silently wrong path.
    Memory O(B * T * P) backpointers (int16 when P < 32768). Returns (lo, hi) [B,T].
    Per-row la / aw, valid and graph as hap_homo_viterbi (whole-chromosome sequences)."""
    pf = model._pf
    B, T, K = pf["ll"].shape
    dev = pf["ll"].device
    pi, pj, pt = _pair_index_tables(K, dev)
    P = pi.numel()
    s1, s2 = _hap_switch_scalars(model)
    sb = model.stay_bonus.float()
    check_factor_assumptions(c, pf["la"], pf["aw"], s1, s2, sb, valid)
    rowwise = pf["la"].dim() == 3
    la, aw = (pf["la"][:, 0], pf["aw"][:, 0].view(-1, 1)) if rowwise else (pf["la"], pf["aw"].view(-1, 1))
    PI, PJ = pi.expand(B, P), pj.expand(B, P)
    lai, laj = la[:, pi], la[:, pj]
    delta = _pair_row_emission(pf, 0, PI, PJ) + aw * (lai + laj) + 0.0
    ninf = float("-inf")
    arP = torch.arange(P, device=dev).expand(B, P)

    def step(delta, r):
        la, aw = r["la"], r["aw"].view(-1, 1)
        lai, laj = la[:, pi], la[:, pj]
        ct = r["c"].view(-1, 1)
        D = delta[:, pt]                                                        # [B,K,K] symmetric
        r1, z1 = _first_max(D)                                                  # per founder x: best {x, z}
        r2, z2 = _first_max(D.scatter(2, z1.unsqueeze(-1), ninf))
        # keep x = pi, the other haplotype switches to y = pj (source {x, z}, z != y)
        ex = z1[:, pi] == pj
        rx, zx = torch.where(ex, r2[:, pi], r1[:, pi]), torch.where(ex, z2[:, pi], z1[:, pi])
        ey = z1[:, pj] == pi
        ry, zy = torch.where(ey, r2[:, pj], r1[:, pj]), torch.where(ey, z2[:, pj], z1[:, pj])
        g, gi = _first_max(delta)
        base1 = (-ct) * s1 + sb * 0.0
        tr_y = base1 + aw * (laj + 0.0)                                         # new founder y
        tr_x = base1 + aw * (lai + 0.0)                                         # new founder x
        tr2 = ((-ct) * s2 + sb * 0.0) + aw * (lai + laj)
        tr_stay = (-ct) * 0.0 + sb + aw * 0.0
        best, src = _pick([(delta + tr_stay, arP),
                           (rx + tr_y, pt[pi.expand(B, P), zx]),
                           (ry + tr_x, pt[pj.expand(B, P), zy]),
                           (g.unsqueeze(1) + tr2, gi.unsqueeze(1).expand(B, P))])
        return _scan_update(delta, _pair_row_emission_r(pf, r, PI, PJ) + best, src, r["v"], arP)
    rows = _scan_rows(model, c, valid, B, T, dev)
    rows.update(_pf_rows(pf))
    bp_dtype = torch.int16 if P < 32768 else torch.int32
    if _wcf.available(dev):                        # fused row recursion, same calls (wholechrom_fast)
        def emit(t0, t1):                          # the step's own row emission, many rows at a time
            n = t1 - t0
            r = {k: v[:, t0:t1].reshape(B * n, *v.shape[2:]) for k, v in _pf_rows(pf).items()}
            return _pair_row_emission_r(pf, r, pi.expand(B * n, P), pj.expand(B * n, P)).view(B, n, P)
        delta, bp = _wcf.scan("factor", delta, rows, T, P, bp_dtype, bp_device, (s1, s2, float(sb)), emit=emit)
    else:
        delta, bp = _viterbi_scan(step, delta, rows, T, P, bp_dtype, graph=graph, bp_device=bp_device)
    path = _backtrace(bp, delta.argmax(1), dev)
    del bp
    return pi[path], pj[path]


@torch.no_grad()
def hap_decode_batch(model, c, tern, hybrid=True, iters=4, peel_cfg=None, mode="alt", shortlist=16, valid=None,
                     graph=False, bp_device=None):
    """Pair-free decode of one window batch after a pair-free forward. Returns (lo, hi) [B,T].
    hybrid=False (lattice-primitive option) or model._pf['homo'] (knockout="homoroute" on a router non-hybrid): the
    homozygous Viterbi only (identical to the pair decode's homoroute). Inference always passes hybrid=True, so the
    pairs are restricted only by model._pf['homo'], exactly where the full pair lattice restricts them.
    Hybrid pass 1, by mode:
      "alt"       linear in K: init = homozygous path; then up to `iters` slice re-decodes, each holding the
                  previous step's free track fixed (stops once two consecutive steps leave the pair path
                  unchanged). Coordinate ascent on the pair CRF score; can stop at a local optimum.
      "shortlist" "alt", then the exact pair Viterbi over pairs of `shortlist` candidate founders per window
                  (the alt tracks first, then the most-MATCHed founders); cost independent of K beyond O(K).
      "factor"    exact pair Viterbi in O(K^2) per row (hap_factor_pair_viterbi), = the pair decode's pass 1.
    Then, with peel_cfg = (beta, gamma, iters), the peel passes of peel_decode over slices (phase, fix the
    better-supported track, tempered slice re-decodes), O(K) per row.
    valid [B,T] bool (None = every row; mode "factor" only): rows past each sequence's end in a padded batch of
    whole-chromosome sequences (hap_decode_wholechrom); the caller gives them no MATCH in tern. graph: CUDA-graph
    the row loops (_viterbi_scan; same result). bp_device: where mode "factor" keeps its backpointers
    (hap_factor_pair_viterbi). This is a lattice primitive over the sequences it is given; inference gives it whole
    chromosomes only (hap_decode_sequences), the per-window inference calls were removed (see WHOLECHROM_DOC)."""
    if not hybrid or model._pf["homo"]:
        h = hap_homo_viterbi(model, pf_slice_emission(model, None), c, valid=valid, graph=graph)
        return h, h
    if mode != "factor":                         # the homozygous path initialises alt / shortlist only
        h = hap_homo_viterbi(model, pf_slice_emission(model, None), c, valid=valid, graph=graph)
    if mode == "factor":
        lo, hi = hap_factor_pair_viterbi(model, c, valid=valid, graph=graph, bp_device=bp_device)
    elif valid is not None:
        raise ValueError("valid= (whole-chromosome sequences) needs hap_decode mode 'factor'")
    elif mode in ("alt", "shortlist"):
        fixed = h
        lo, hi = h, h
        unchanged = 0
        for _ in range(max(int(iters), 1)):
            free = hap_slice_viterbi(model, pf_slice_emission(model, fixed), c, fixed)
            nlo, nhi = torch.minimum(fixed, free), torch.maximum(fixed, free)
            unchanged = unchanged + 1 if (torch.equal(nlo, lo) and torch.equal(nhi, hi)) else 0
            lo, hi, fixed = nlo, nhi, free
            if unchanged >= 2:
                break
        if mode == "shortlist":
            cand = hap_shortlist(model, [lo, hi, h], tern, shortlist)
            lo, hi = hap_shortlist_pair_viterbi(model, c, cand)
    else:
        raise ValueError(f"hap_decode mode must be alt/shortlist/factor, got {mode!r}")
    if peel_cfg is None:
        return lo, hi
    beta, gamma, piters = peel_cfg[:3]
    match = tern.round() == TERN_MATCH
    match = torch.cat([match, torch.zeros_like(match[..., :1])], -1)
    a, b = phase_pair_path(lo, hi)
    fixed = peel_fixed_track(a, b, match)
    for _ in range(max(int(piters), 1)):
        mf = match.gather(2, fixed.unsqueeze(-1)).squeeze(-1)
        E = pf_slice_emission(model, fixed)
        w = torch.where(mf, torch.full_like(mf, beta, dtype=E.dtype), torch.full_like(mf, gamma, dtype=E.dtype))
        free = hap_slice_viterbi(model, E.float() * w.unsqueeze(-1), c, fixed, valid=valid, graph=graph)
        lo, hi = torch.minimum(fixed, free), torch.maximum(fixed, free)
        fixed = free
    return lo, hi


_PF_ROW_KEYS = ("ll", "lw", "log_g", "log_1mg")
_GRAPH_DEFAULT = True           # hap_decode_wholechrom on CUDA: CUDA-graph the row loops (tests switch it off)


def _wholechrom_sequences(pfs, C, contig, tern, own=None):
    """Whole-chromosome sequences of one sample for the factorised decode: per contig its owned rows laid end to
    end (as _viterbi_wholechrom, including its first row's input = row 0 of the contig's first window), as
    (output rows [m] into N*T, dict of [m,...] CPU row tensors: the pair-free row terms, the row's own window
    affinity prior la / aw, switch cost c, ternary tern). pfs: per-window pair-free states (model._pf of each
    batch on CPU, concatenated over windows); C [N,T]; tern [N,T,Kf]."""
    N, T = C.shape
    flat = lambda x: x.reshape(N * T, *x.shape[2:])
    rt = {k: flat(v) for k, v in _pf_rows(pfs).items()}
    tf = torch.as_tensor(np.asarray(tern).reshape(N * T, -1))
    cf = C.reshape(N * T)
    out = []
    for sw, sp in _wholechrom_rows(contig, own, N, T):
        r = sw * T + sp
        si = torch.from_numpy(np.concatenate([[r[0] // T * T], r[1:]]))
        d = {k: v[si] for k, v in rt.items()}
        d.update(la=pfs["la"][si // T], aw=pfs["aw"][si // T], c=cf[si], tern=tf[si])
        out.append((r, d))
    return out


def hap_decode_sequences(model, seqs, flags, device, hybrid=True, peel_cfg=None, graph=None, bp_device=None):
    """Decode whole-chromosome sequences (row dicts of _wholechrom_sequences, of any samples that share the
    router call / peel_cfg / model._hs_scalars) as ONE padded batch by hap_decode_batch: homozygous Viterbi if
    not hybrid, else the exact factorised pair Viterbi, then the peel passes over slices. A sequence's result
    does not depend on the others in the batch. flags: the pair-free state's nonull / homo / Kf. Returns a list
    of ([m] lo, [m] hi) numpy arrays."""
    if graph is None:                                       # CUDA graphs on GPU (launch-bound long row loops)
        graph = _GRAPH_DEFAULT and torch.device(device).type == "cuda"
    L = max(len(d["c"]) for d in seqs)
    st = {}
    for k in seqs[0]:                                      # each sequence padded to L by repeating its last row
        x0 = seqs[0][k]
        buf = torch.empty((len(seqs), L) + tuple(x0.shape[1:]), dtype=x0.dtype, device=device)
        for i, d in enumerate(seqs):
            m = len(d[k])
            buf[i, :m].copy_(d[k])
            if m < L:
                buf[i, m:] = buf[i, m - 1]
        st[k] = buf
    valid = torch.tensor(np.stack([np.arange(L) < len(d["c"]) for d in seqs]), device=device)
    pf = dict(ll=st["ll"], lw=st.get("lw"), log_g=st["log_g"], log_1mg=st["log_1mg"],
              lq=(st["lq0"], st["lq1"]) if "lq0" in st else None,
              dos=(st["dw"], st["deleted"], st["logp"]) if "dw" in st else None,
              la=st["la"], aw=st["aw"], nonull=flags["nonull"], homo=flags["homo"], Kf=flags["Kf"])
    tn = torch.where(valid.unsqueeze(-1), st["tern"], torch.zeros_like(st["tern"]))  # padding: no MATCH
    saved = model._pf
    model._pf = pf
    try:
        lo, hi = hap_decode_batch(model, st["c"], tn, hybrid=hybrid, peel_cfg=peel_cfg, mode="factor", valid=valid,
                                  graph=graph, bp_device=bp_device)
    finally:
        model._pf = saved
    lo, hi = lo.cpu().numpy(), hi.cpu().numpy()
    return [(lo[i, :len(d["c"])], hi[i, :len(d["c"])]) for i, d in enumerate(seqs)]


def hap_decode_wholechrom(model, pfs, C, contig, device, tern, hybrid=True, peel_cfg=None, own=None, graph=None,
                          budget=None):
    """decode="wholechrom" with the factorised pair decode (hap_decode mode "factor"): each contig's owned rows
    as one sequence (_wholechrom_sequences), contigs decoded as padded batches (hap_decode_sequences) sized to
    the GPU memory (_wholechrom_batches; budget bytes, None = automatic).
    Each row keeps its own window's affinity prior (per-row la / aw) and switch cost. Returns (lo, hi) [N*T]
    founder indices (rows a window does not own are meaningless)."""
    N, T = C.shape
    seqs = _wholechrom_sequences(pfs, C, contig, tern, own)
    lo_o = np.zeros(N * T, np.int64); hi_o = np.zeros(N * T, np.int64)
    K = seqs[0][1]["ll"].shape[-1]
    for idx, bp_dev in _wholechrom_batches([len(d["c"]) for _, d in seqs], K, device, budget):
        res = hap_decode_sequences(model, [seqs[i][1] for i in idx], pfs, device, hybrid, peel_cfg, graph,
                                   bp_device=bp_dev)
        for i, (lo, hi) in zip(idx, res):
            lo_o[seqs[i][0]] = lo; hi_o[seqs[i][0]] = hi
    return lo_o, hi_o


def _wholechrom_batches(lengths, K, device, budget=None):
    """Split whole-chromosome sequences (row counts `lengths`, K founder states incl. null) into decode batches.
    The row loop is latency-bound, so every extra batch costs a full pass over the longest chromosome: batches are
    made as large as `budget` bytes allow (None = 50% of the free GPU memory, or 64 GB on CPU). On the GPU a batch keeps
    its int16 backpointers [L, n, P] on the GPU if they fit with the per-row inputs, otherwise in CPU memory (filled
    chunk by chunk) when that allows a larger batch; a sequence whose inputs alone exceed the budget is decoded alone
    with CPU backpointers. On the CPU the backpointers always count against the budget (they share the memory) and
    bp_device is None. Longest first. Returns a list of (indices, bp_device or None). The split never changes a call:
    each sequence's result is independent of the others in its batch."""
    P = K * (K + 1) // 2
    if budget is None:
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            budget = 0.5 * torch.cuda.mem_get_info(torch.device(device))[0]
        else:
            budget = 64e9
    bp_row, in_row = 2 * P, 36 * K + 64                 # backpointers / row inputs (ll, lw, deleted, tern, ...) per row
    on_gpu = torch.device(device).type == "cuda"
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, i = [], 0
    while i < len(order):
        L = max(1, lengths[order[i]])                   # the padded length of this batch
        left = len(order) - i
        n_gpu = int(budget // (L * (bp_row + in_row)))
        n_cpu = int(budget // (L * in_row))
        if not on_gpu:                                  # CPU decode: the backpointers share the (CPU) memory, so
            n, dev_bp = min(max(n_gpu, 1), left), None  # moving them frees nothing; they always count
        elif n_gpu >= left or (n_gpu >= 1 and n_gpu >= n_cpu):
            n, dev_bp = min(max(n_gpu, 1), left), None
        else:
            n, dev_bp = min(max(n_cpu, 1), left), "cpu"
        out.append((order[i:i + n], dev_bp))
        i += n
    return out


def hap_decode_wholechrom_multi(model, items, device, graph=None, bp_bytes=None):
    """Whole-chromosome factorised decode of SEVERAL samples together. items = the inputs that
    infer_real_founder_pairs(..., decode="wholechrom", hap_decode=dict(mode="factor"), wholechrom_defer=list)
    appended, one per sample. Their chromosomes are pooled into padded batches (one router call / peel setting /
    hap_switch scaling per batch; longest first; memory per batch <= bp_bytes, None = automatic, see
    _wholechrom_batches), so one row step serves
    every sequence -- the whole-chromosome row loop is latency-bound, not work-bound, for few-chromosome samples.
    Each sample's calls equal its own infer_real_founder_pairs(decode="wholechrom") calls. Returns a list of
    (pred_lo, pred_hi) [N,T] arrays, one per item."""
    seqs = []
    for ii, it in enumerate(items):
        key = (bool(it["hybrid"]), None if it["peel_cfg"] is None else tuple(it["peel_cfg"][:3]), it["hs"],
               bool(it["pfs"]["homo"]), bool(it["pfs"]["nonull"]))
        for r, d in _wholechrom_sequences(it["pfs"], it["C"], it["contig"], it["tern"], it["own"]):
            seqs.append((key, ii, r, d))
    outs = [(np.zeros(it["N"] * it["T"], np.int64), np.zeros(it["N"] * it["T"], np.int64)) for it in items]
    saved = getattr(model, "_hs_scalars", None)
    try:
        for key in dict.fromkeys(k for k, *_ in seqs):
            grp = [x for x in seqs if x[0] == key]
            K = grp[0][3]["ll"].shape[-1]
            for idx, bp_dev in _wholechrom_batches([len(x[3]["c"]) for x in grp], K, device, bp_bytes):
                batch = [grp[j] for j in idx]
                model._hs_scalars = key[2]
                res = hap_decode_sequences(model, [x[3] for x in batch], items[batch[0][1]]["pfs"], device,
                                           hybrid=key[0], peel_cfg=key[1], graph=graph, bp_device=bp_dev)
                for (_, ii, r, _d), (lo, hi) in zip(batch, res):
                    outs[ii][0][r] = lo
                    outs[ii][1][r] = hi
    finally:
        model._hs_scalars = saved
    return [(lo.reshape(it["N"], it["T"]), hi.reshape(it["N"], it["T"])) for (lo, hi), it in zip(outs, items)]


REMOVED_PRESETS = {"placedfix_hetdel_hs_peel_haptrack": "per-window pair-free decode (hap_decode mode 'alt')",
                   "placedfix_hetdel_hs_peel_hapshort16": "per-window pair-free decode (hap_decode mode 'shortlist')"}


def infer_real_founder_pairs(model, data, num_parents, *args, preset=None, del_rho=None, del_win=0,
                             route_disj_hybrid=None, hap_switch=None, peel=None, hap_decode=None, **kwargs):
    """THE canonical real-data inference entry point (see _infer_real_founder_pairs for the recipe).

    DECODING INVARIANT -- WHOLE CHROMOSOME ONLY (2026-12-21, project decision; see CLAUDE.md, section
    "Decoding invariant: whole chromosome only"). The encoder scores 512-row windows, but the decode is ALWAYS
    one path per contig (row_bin is required to know the contigs). There is no per-window decode mode, default
    or fallback: decode="viterbi" / "marginal" / any other value, the per-window pair-free presets and modes,
    posterior= (per-window forward-backward) and a missing row_bin all raise PerWindowDecodeRemovedError /
    ValueError. Do not add a per-window option back without an explicit decision of the project owner.

    preset: an INFERENCE_PRESETS key; it sets del_rho / del_win / route_disj_hybrid / hap_switch / peel
    (explicit arguments override). del_rho (None = plain 50/50 pair mixture): presence-aware pair emission
    weight of a founder deleted on the row. route_disj_hybrid (None = ROUTE_DISJ_HYBRID): router threshold for
    this call. Both are restored afterwards. hap_switch (None = off; needs route=True): dict(one=, two=) or
    dict(levels=...) -- per-haplotype switch pricing (hap_switch_nsw) applied ONLY to samples the router calls
    hybrid. heldout_only=True also leaves hybrids the router calls in-panel untouched. peel (None = off; needs
    route=True and a supervised-heads model): dict(beta=, gamma=, iters=[, heldout_only=]) or dict(levels=...)
    -- two-pass peel re-decode of router-hybrid samples on the whole-chromosome lattice; the level is chosen
    from the sample's own row density (no user parameter). Species default: maize keeps the preset's peel
    (validation: the `wholechrom-only` pull request), grape uses no peel (grape_decode.py).
    hap_decode: the pair decoder of a supervised-heads model. None (default) = the exact factorised pair
    Viterbi (hap_decode_wholechrom: O(K^2) per row, the same calls as the full pair lattice -- verified on maize
    K=25 (one float near-tie in 40 samples) / K=88 and grape K=61); "lattice" = the full
    pair lattice
    (_viterbi_wholechrom / peel_decode_wholechrom; same calls, O(K^4) per row, for checks); dict(mode="factor")
    = the default. Modes "alt" / "shortlist" were per-window only and raise. Models without supervised heads
    always use the plain pair lattice per contig (_viterbi_wholechrom_plain)."""
    global ROUTE_DISJ_HYBRID
    dec = kwargs.get("decode", "wholechrom")
    if dec != "wholechrom":
        raise per_window_removed(f"decode={dec!r}")
    if preset is not None:
        if preset in REMOVED_PRESETS:
            raise per_window_removed(f"preset {preset!r} ({REMOVED_PRESETS[preset]})")
        pr = INFERENCE_PRESETS[preset]
        del_rho = pr.get("del_rho") if del_rho is None else del_rho
        del_win = pr.get("del_win", del_win)
        route_disj_hybrid = pr.get("route_disj_hybrid") if route_disj_hybrid is None else route_disj_hybrid
        hap_switch = pr.get("hap_switch") if hap_switch is None else hap_switch
        peel = pr.get("peel") if peel is None else peel
        hap_decode = pr.get("hap_decode") if hap_decode is None else hap_decode
    heads = getattr(model, "supervised_heads", "off") != "off"
    if hap_decode == "lattice":
        hap_decode = None
    elif hap_decode is None or hap_decode == "factor":
        hap_decode = dict(mode="factor") if heads else None
    elif isinstance(hap_decode, dict):
        mode = hap_decode.get("mode", "alt")
        if mode != "factor":
            raise per_window_removed(f"hap_decode mode {mode!r} (a per-window pair-free decode)")
    else:
        raise ValueError(f"hap_decode must be None, 'factor', 'lattice' or dict(mode='factor'), got {hap_decode!r}")
    if hap_decode is not None:
        kwargs["hap_decode"] = hap_decode
    if hap_switch is not None:
        kwargs["hap_switch"] = hap_switch
    if peel is not None:
        kwargs["peel"] = peel
    saved = (getattr(model, "del_rho", None), getattr(model, "del_win", 16), ROUTE_DISJ_HYBRID)
    try:
        if del_rho is not None:
            model.del_rho, model.del_win = float(del_rho), int(del_win)
        if route_disj_hybrid is not None:
            ROUTE_DISJ_HYBRID = float(route_disj_hybrid)
        return _infer_with_depth_knobs(model, data, num_parents, *args, **kwargs)
    finally:
        model.del_rho, model.del_win, ROUTE_DISJ_HYBRID = saved
        model._nsw_dec = None
        model._pairfree = False
        model._hs_scalars = None
        model._pf = None


def _infer_with_depth_knobs(model, data, num_parents, *args, depth_knobs=None, row_bin=None, **kwargs):
    """    depth_knobs (supervised-heads models; None = as trained, bit-identical): a DEPTH_KNOBS key or a
    dict with those keys. It overrides the frozen read log-LR table (ll_del / ll_div / ll_match) and
    scales aff_w by the sample's row density (needs row_bin) for this call only; the model's own
    values are restored afterwards."""
    if depth_knobs is None:
        return _infer_real_founder_pairs(model, data, num_parents, *args, row_bin=row_bin, **kwargs)
    kn = DEPTH_KNOBS[depth_knobs] if isinstance(depth_knobs, str) else dict(depth_knobs)
    if getattr(model, "supervised_heads", "off") == "off":
        raise ValueError("depth_knobs needs a supervised-heads model (aff_w / tern_loglik prior)")
    if row_bin is None:
        raise ValueError("depth_knobs needs row_bin (row density)")
    saved = {k: getattr(model, k).detach().clone() for k in ("tern_loglik", "aff_w")}
    dens = rows_per_mb(row_bin)
    mult = 1.0
    if "aff_ref" in kn:
        mult = float(np.clip((dens / kn["aff_ref"]) ** kn.get("aff_a", 1.0),
                             kn.get("aff_min", 0.0), kn.get("aff_max", np.inf)))
    print(f"  depth knobs: {dens:.0f} rows/Mb -> aff_w x{mult:.2f}, read table "
          f"{ {k: kn[k] for k in ('ll_del', 'll_div', 'll_match') if k in kn} }", flush=True)
    try:
        with torch.no_grad():
            for i, k in enumerate(("ll_del", "ll_div", "ll_match")):
                if k in kn:
                    model.tern_loglik[i] = kn[k]
            model.aff_w.mul_(mult)
        return _infer_real_founder_pairs(model, data, num_parents, *args, row_bin=row_bin, **kwargs)
    finally:
        with torch.no_grad():
            for k, v in saved.items():
                getattr(model, k).copy_(v)


def _infer_real_founder_pairs(model, data, num_parents, device=None, batch_size=256,
                              homo_scale=None, switch_scale=None, route=False,
                              row_bin=None, decode="wholechrom", aff_region=0, het_scale=None, het_region=5,
                              knockout=None, own=None, hap_switch=None, peel=None, posterior=None,
                              xo_gap=None, hap_decode=None, timings=None, wholechrom_defer=None):
    """THE single real-data inference recipe for GRITSCRFDiploidIndel --
    every eval script (real-data unit tests, depth sweeps, per-checkpoint
    comparisons) should call this instead of re-deriving the ext_emb /
    homo_scale / batch / decode loop itself. Real-world ML teams call this
    "training/serving skew" risk: if feature computation isn't provably the
    same code path everywhere it's used, eval numbers silently drift from
    what a shipped model actually does. This session accumulated a dozen
    near-duplicate scratch scripts before consolidating here -- exactly the
    failure mode a shared function prevents.

    data: [N,T,2*num_parents+2] or [N,T,3*num_parents+2] real ternary(+
    distance)(+count) array (the H1/H2 label columns are ignored -- real
    inference never has embedded truth). The wider 3K+2 form (real
    per-cell read-support counts, experiments/depth-confidence-fix/ --
    emit via ropebwt_npy_to_matrix.py --emit-read-counts) is detected
    from the array's own width -- no separate flag or parameter needed;
    old 2K+2 real-data conversions keep working with count=None (the
    model's zero-initialized count_proj then contributes nothing, so this
    is safe by construction, not just "supported"). Uses the checkpoint's
    one established recipe: genome-wide founder affinity as ext_emb,
    homo_scale_from_affinity (train_diploid.py, the p90-of-per-window-
    inbreeding-estimate classifier) as homo_scale. No other variant/
    override point -- if a different homo_scale is ever needed, change it
    here, once, not in each caller. The one exception is the explicit
    homo_scale= argument, for diagnostics only (e.g. an oracle inbred/hybrid
    call, to measure what the p90 classifier's mistakes cost on held-out
    samples); None = the normal classifier. switch_scale (diagnostic, default
    1.0 = as trained) multiplies the whole transition score (the encoder's
    per-site switch cost c AND stay_bonus), making founder switches cheaper
    (<1) or dearer (>1) at decode time only; None = 1.0. route=True picks
    both from route_real_sample (needs row_bin); explicit homo_scale /
    switch_scale arguments still override it.

    decode: "wholechrom" is the ONLY decode (the default; any other value raises PerWindowDecodeRemovedError,
    see WHOLECHROM_DOC). The encoder scores the 512-row windows as usual, then each contig is decoded as ONE
    path over its windows laid end to end (per-row emission and switch cost, each window's own affinity prior),
    so a founder change at a window boundary pays the switch cost instead of being a free restart. row_bin
    [N,T] (pos + contig << 40) is REQUIRED: it gives the contigs (and the row density for the depth levels);
    there is no fallback without it. Supervised-heads models: factorised pair decode by default
    (hap_decode_wholechrom), or the full pair lattice (_viterbi_wholechrom, hap_decode=None here); models
    without heads: the plain pair lattice per contig (_viterbi_wholechrom_plain, switch_scale applied). own
    [N,T] bool (optional): the rows each window reports, for an end-aligned last window that overlaps the
    previous one; rows a window does not own are left out of the chromosome path (their returned calls are
    meaningless).

    Returns (pred_lo, pred_hi): [N,T] int arrays, the low/high founder
    index of the predicted pair at every real site.
    posterior: REMOVED with the per-window decode (it recorded a per-window forward-backward); must be None.
    xo_gap (None = off, calls unchanged; supervised-heads models, needs row_bin): a bp distance. Each row's
    switch cost becomes distance-aware (gap_scaled_cost): a transition over gap bp gets switch probability
    1 - exp(-h * gap / xo_gap), h = the model's own per-transition hazard, so the switch cost per bp is the
    same at any row density (calibrate xo_gap = the mean row gap of a reference depth of the same sample).
    The changed cost is used everywhere c is: pass 1 and the peel re-decode (the window-first-row transition of
    the chromosome path uses row 1's gap). The density-dependent hap_switch / peel preset
    levels are then chosen at the calibration density 1e6 / xo_gap rows/Mb, not the sample's own density.
    wholechrom_defer (factorised decode only; None = off): a list; the sample's
    prepared whole-chromosome inputs are appended to it and (None, None) is returned, for a pooled decode of
    many samples by hap_decode_wholechrom_multi (the same calls, one row loop for all their chromosomes)."""
    if decode != "wholechrom":
        raise per_window_removed(f"decode={decode!r}")
    if posterior is not None:
        raise per_window_removed("posterior= (per-window forward-backward)")
    if het_scale is not None:
        raise ValueError("het_scale (per-segment het prior) is not supported by the whole-chromosome decode")
    if row_bin is None:
        raise ValueError("row_bin is required: GRITS decodes whole chromosomes only and needs each row's contig "
                         "(row_bin = bp position + contig index << 40, shape [N,T]); there is no per-window "
                         f"fallback without it. See {WHOLECHROM_DOC}.")
    K = num_parents
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    N, T, W = data.shape
    if np.asarray(row_bin).shape != (N, T):
        raise ValueError(f"row_bin shape {np.asarray(row_bin).shape} != data rows {(N, T)}")
    if W not in (2 * K + 2, 3 * K + 2):
        raise ValueError(f"data width {W} not in {{2K+2={2 * K + 2}, "
                         f"3K+2 (with read-support counts)={3 * K + 2}}}")
    has_count = W == 3 * K + 2

    tern = data[:, :, :K].astype(np.float32)
    dist = data[:, :, K + 2:2 * K + 2].astype(np.float32)
    feats = torch.tensor(np.stack([tern, dist], axis=-1), dtype=torch.float32)
    count = (torch.tensor(data[:, :, 2 * K + 2:3 * K + 2].astype(np.float32),
                          dtype=torch.float32) if has_count else None)
    M = (tern == TERN_MATCH).astype(np.float32)
    affinity = _founder_affinity(M.reshape(-1, K))
    auto_scale = homo_scale_from_affinity(M)
    if route:
        if row_bin is None:
            raise ValueError("route=True needs row_bin")
        r = route_real_sample(M == 1, row_bin)
        print(f"  route: disj={r['disj']:.4f} p90={r['p90']:.3f} hybrid={r['hybrid']} "
              f"in_panel={r['in_panel']}", flush=True)
        homo_scale = r["homo_scale"] if homo_scale is None else homo_scale
        switch_scale = r["switch_scale"] if switch_scale is None else switch_scale
    model._nsw_dec = None
    gap_all, lvl_dens = None, None
    if xo_gap is not None:
        if row_bin is None or getattr(model, "supervised_heads", "off") == "off":
            raise ValueError("xo_gap needs a supervised-heads model and row_bin")
        gap_all = torch.tensor(row_gaps_bp(row_bin, N, T) / float(xo_gap))
        lvl_dens = 1e6 / float(xo_gap)
        print(f"  xo_gap: switch cost per {float(xo_gap):.0f} bp (sample {rows_per_mb(row_bin):.0f} rows/Mb, "
              f"levels at {lvl_dens:.0f} rows/Mb)", flush=True)
    if hap_decode is not None:
        if getattr(model, "supervised_heads", "off") == "off":
            raise ValueError("hap_decode needs a supervised-heads model")
        if hap_decode.get("mode", "alt") != "factor":
            raise per_window_removed(f"hap_decode mode {hap_decode.get('mode', 'alt')!r}")
        model._pairfree = True
        model._hs_scalars = None
    if hap_switch is not None:
        if not route:
            raise ValueError("hap_switch needs route=True (it applies to router-hybrid samples only)")
        one, two, heldout_only = hap_switch_for_sample(hap_switch, row_bin, dens=lvl_dens)
        if r["hybrid"] and not (heldout_only and r["in_panel"]):
            if hap_decode is not None:
                hap_switch_nsw(torch.zeros(1), one, two)          # argument check only
                model._hs_scalars = (one, two)
            else:
                nsw = hap_switch_nsw(model.nsw_pair, one, two)
                model._nsw_dec = None if nsw is model.nsw_pair else nsw
            print(f"  hap_switch: hybrid -> one-haplotype switch x{one}, two-haplotype x{two}", flush=True)
        else:
            print(f"  hap_switch: {'in-panel hybrid' if r['hybrid'] else 'not hybrid'} -> unchanged", flush=True)
    peel_cfg = None
    if peel is not None:
        if not route:
            raise ValueError("peel needs route=True (it applies to router-hybrid samples only)")
        if getattr(model, "supervised_heads", "off") == "off":
            raise ValueError("peel needs a supervised-heads model")
        pc = peel_for_sample(peel, row_bin, dens=lvl_dens)
        if pc is not None and r["hybrid"] and not (pc[3] and r["in_panel"]):
            peel_cfg = pc
            print(f"  peel: hybrid -> beta={pc[0]} gamma={pc[1]} iters={pc[2]}", flush=True)
        else:
            print(f"  peel: {'not hybrid' if not r['hybrid'] else 'in-panel hybrid' if pc else 'no level'}"
                  f" -> unchanged", flush=True)
    if homo_scale is None:
        homo_scale = auto_scale
    if switch_scale is None:
        switch_scale = 1.0
    print(f"  homo_scale={homo_scale} (p90 classifier chose {auto_scale}) "
          f"switch_scale={switch_scale}", flush=True)
    ext_emb = torch.tensor(affinity, dtype=torch.float32).unsqueeze(0).expand(N, -1, -1)

    aff_pred = aff_win = None
    if getattr(model, "supervised_heads", "off") != "off":
        # the heads decide the homozygous penalty (per row), the switch cost and the affinity
        # prior: the homo_scale and switch_scale chosen above are NOT used for this model
        if getattr(model, "aff_source", "head") == "reads":
            aff_pred = torch.tensor(affinity[:, 0])      # prior comes from ext_emb in the model
        elif aff_region != 0:
            # regional prior: each window's affinity = mean head output over the windows within
            # +-aff_region on the same contig (follows a mosaic sample's local founders);
            # aff_region < 0: each window's OWN head output (its estimate of the global affinity,
            # no pooling across windows)
            if row_bin is None:
                raise ValueError("aff_region needs row_bin (contig of each window)")
            aff_win = regional_affinity(model, feats, count, ext_emb, device, batch_size,
                                        np.asarray(row_bin)[:, 0] >> 40, max(aff_region, 0))
            aff_pred = aff_win.mean(0)
        else:
            _t0 = _tick(timings)
            aff_pred = pooled_affinity(model, feats, count, ext_emb, device, batch_size)
            _tock(timings, "affinity", _t0)
        print(f"  supervised heads: router homo_scale/switch_scale unused, pooled affinity "
              f"top founders {np.argsort(-aff_pred.cpu().numpy())[:4].tolist()}"
              + (f" (regional prior, +-{aff_region} windows)" if aff_region > 0 else
                 " (per-window own prior)" if aff_region < 0 else ""), flush=True)

    # decode-time knockouts (diagnostics): gate1 / gatemean / xoconst / ood0 / nonull / homoroute (dosage: set dos_w = 0)
    # several may be combined with commas, e.g. "xoconst,ood0"
    model._knock = {}
    for ko in ([] if knockout is None else knockout.split(",")):
        if ko == "gate1":
            model._knock["gate"] = "one"
        elif ko == "gatemean":
            model._knock["gate"] = "mean"
        elif ko == "ood0":
            model._knock["ood0"] = True
        elif ko == "nonull":
            model._knock["nonull"] = True
        elif ko == "homoroute":
            # the router's inbred/hybrid call, which the supervised-heads CRF otherwise ignores
            if not route:
                raise ValueError("knockout homoroute needs route=True")
            model._knock["homo"] = not r["hybrid"]
            print(f"  homoroute: hybrid={r['hybrid']} -> "
                  f"{'homozygous pairs only' if model._knock['homo'] else 'all pairs'}", flush=True)
        elif ko == "xoconst":
            xs = []
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    cb = count[s:s + batch_size].to(device) if count is not None else None
                    model(feats[s:s + batch_size].to(device), ext_emb=ext_emb[s:s + batch_size].to(device), count=cb)
                    xs.append(model._heads["xo_lam"].float().cpu())
            model._knock["xo"] = float(torch.cat(xs).mean())
        elif ko.startswith("xofix="):
            # one fixed window crossover estimate for every window of every sample (sample-independent)
            model._knock["xo"] = float(ko.split("=", 1)[1])
        elif ko == "headstats":
            # diagnostics only, changes no call: print the sample's mean head outputs
            st = {"xo_lam": [], "ood": [], "gate": []}
            with torch.no_grad():
                for s in range(0, N, batch_size):
                    cb = count[s:s + batch_size].to(device) if count is not None else None
                    model(feats[s:s + batch_size].to(device), ext_emb=ext_emb[s:s + batch_size].to(device), count=cb)
                    hd = model._heads
                    st["xo_lam"].append(hd["xo_lam"].float().cpu())
                    if "ood_logit" in hd:
                        st["ood"].append(torch.sigmoid(hd["ood_logit"].float()).mean(1).cpu())
                    st["gate"].append(torch.sigmoid(hd["gate_logit"].float()).mean(1).cpu())
            print("  headstats: " + " ".join(f"{k}_mean={float(torch.cat(v).mean()):.4f} {k}_median={float(torch.cat(v).median()):.4f}"
                                             for k, v in st.items() if v), flush=True)
        else:
            raise ValueError(f"unknown knockout {ko!r}")

    heads = aff_pred is not None
    wc_E, wc_C, wc_V, wc_I, wc_pf = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, N, batch_size):
            xb = feats[s:s + batch_size].to(device)
            eb = ext_emb[s:s + batch_size].to(device)
            hs = torch.full((xb.shape[0],), homo_scale, device=device)
            cb = count[s:s + batch_size].to(device) if count is not None else None
            ab = (aff_win[s:s + batch_size].to(device) if aff_win is not None else
                  None if aff_pred is None else aff_pred.unsqueeze(0).expand(xb.shape[0], -1))
            _t0 = _tick(timings)
            emis_p, _g, c = model(xb, ext_emb=eb, homo_scale=hs, count=cb, aff_pred=ab, het_pred=None)
            if gap_all is not None:
                c = gap_scaled_cost(c, model.c_offset.float(), gap_all[s:s + batch_size].to(device))
            _tock(timings, "forward", _t0)
            wc_C.append(c.float().cpu())
            if hap_decode is not None:
                wc_pf.append({k: (None if v is None else tuple(x.cpu() for x in v) if isinstance(v, tuple)
                                  else v.cpu() if torch.is_tensor(v) else v) for k, v in model._pf.items()})
            else:
                wc_E.append(emis_p.float().cpu())
                if heads:
                    wc_V.append(model._trans_vec.float().cpu()); wc_I.append(model._init_prior.float().cpu())
    contig = np.asarray(row_bin)[:, 0] >> 40
    _t0 = _tick(timings)
    if hap_decode is not None:
        cat = lambda xs: None if xs[0] is None else (tuple(torch.cat(z) for z in zip(*xs)) if isinstance(xs[0], tuple)
                                                     else torch.cat(xs))
        pfs = {k: (cat([b[k] for b in wc_pf]) if k in ("ll", "lw", "log_g", "log_1mg", "lq", "dos", "la", "aw")
                   else wc_pf[0][k]) for k in wc_pf[0]}
        del wc_pf
        # hybrid=True: the factorised decode searches the same pair set as the full lattice. The homozygous-only
        # restriction applies only when knockout="homoroute" asks for it, through pfs["homo"] (= not router
        # hybrid), exactly as the lattice's emission mask; route=True alone does not restrict the pairs.
        if wholechrom_defer is not None:      # decode later, pooled with other samples (hap_decode_wholechrom_multi)
            wholechrom_defer.append(dict(pfs=pfs, C=torch.cat(wc_C), contig=contig, tern=tern, own=own, N=N, T=T,
                                         hybrid=True, peel_cfg=peel_cfg, hs=getattr(model, "_hs_scalars", None)))
            return None, None
        lo, hi = hap_decode_wholechrom(model, pfs, torch.cat(wc_C), contig, device, tern,
                                       hybrid=True, peel_cfg=peel_cfg, own=own)
        _tock(timings, "decode", _t0)
        return lo.reshape(N, T), hi.reshape(N, T)
    if wholechrom_defer is not None:
        raise ValueError("wholechrom_defer needs the factorised decode (hap_decode=None / 'factor')")
    E, C = torch.cat(wc_E), torch.cat(wc_C)
    del wc_E
    if heads:
        V, I = torch.cat(wc_V), torch.cat(wc_I)
        pred = _viterbi_wholechrom(model, E, C, V, I, contig, device, own=own)
        if peel_cfg is not None:
            pred = peel_decode_wholechrom(model, E, C, V, I, contig, device, tern, pred, *peel_cfg[:3], own=own)
    else:
        pred = _viterbi_wholechrom_plain(E, C * switch_scale, model.decode_nsw(), model.stay_bonus * switch_scale,
                                         contig, device, own=own)
    _tock(timings, "decode", _t0)
    return model.pi.cpu()[pred].numpy().reshape(N, T), model.pj.cpu()[pred].numpy().reshape(N, T)


def _tick(timings):
    """timings (dict or None): start a timed phase (synchronises CUDA and resets the peak-memory counter)."""
    if timings is None:
        return None
    import time
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def _tock(timings, name, t0):
    """Accumulate the phase's wall seconds in timings[name + '_s'] and its peak CUDA memory (GB) in
    timings[name + '_peak_gb'] (max over calls)."""
    if timings is None:
        return
    import time
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        pk = torch.cuda.max_memory_allocated() / 1e9
        timings[name + "_peak_gb"] = max(timings.get(name + "_peak_gb", 0.0), pk)
    timings[name + "_s"] = timings.get(name + "_s", 0.0) + time.perf_counter() - t0


@torch.no_grad()
def _wholechrom_rows(contig, own, N, T):
    """Per contig (in first-appearance order): (window, row-in-window) arrays of its owned rows, end to end."""
    order = np.unique(contig, return_index=True)[1]
    ids = contig[np.sort(order)]
    wins = [np.nonzero(contig == c)[0] for c in ids]
    own = np.ones((N, T), bool) if own is None else np.asarray(own, bool)
    return [(np.repeat(w, own[w].sum(1)), np.concatenate([np.nonzero(own[x])[0] for x in w])) for w in wins]


def _viterbi_wholechrom(model, E, C, V, I, contig, device, chunk=4096, own=None, peel=None):
    """One Viterbi per contig over its windows laid end to end, contigs as a padded batch.
    E [N,T,P] pair emissions, C [N,T] switch costs (C[:,0] = the cost into a window's first row),
    V [N,K+1] per-window affinity vectors (prior = V[newf1] + V[newf2]), I [N,P] initial priors,
    contig [N] contig id per window (windows of a contig are consecutive). Returns [N*T] pair indices.
    peel (None = off): (fixed [N*T] founder, mf [N*T] bool, beta, gamma) -- each row's emission becomes
    peel_row_emission (the peel re-decode of peel_decode_wholechrom), applied chunk by chunk."""
    N, T, P = E.shape
    seqs = _wholechrom_rows(contig, own, N, T)
    L = max(len(sw) for sw, _ in seqs)
    nc = len(seqs)
    rowwin = np.zeros((nc, L), np.int64)
    rowpos = np.zeros((nc, L), np.int64)
    valid = np.zeros((nc, L), bool)
    for ci, (sw, sp) in enumerate(seqs):
        m = len(sw)
        rowwin[ci, :m] = sw
        rowpos[ci, :m] = sp
        valid[ci, :m] = True
    nsw = model.decode_nsw().float()
    sb = model.stay_bonus.float()
    nf1, nf2 = model.newf1, model.newf2
    Vd = V.to(device)
    valid_t = torch.tensor(valid, device=device)
    bp = torch.zeros(L, nc, P, dtype=torch.int16, device=device)
    ident = torch.arange(P, device=device).expand(nc, P)
    if peel is not None:
        pf, pm, pbeta, pgamma = peel
        pe = lambda e, w, r: peel_row_emission(model, e, pm[w * T + r].to(device), pf[w * T + r].to(device),
                                               pbeta, pgamma)
    w0 = torch.tensor(rowwin[:, 0])
    p0 = torch.zeros_like(w0)                          # row 0 of the contig's first window (as pass 1)
    e0 = E[w0, p0].to(device)
    if peel is not None:
        e0 = pe(e0.unsqueeze(1), w0.unsqueeze(1), p0.unsqueeze(1)).squeeze(1)
    delta = e0 + I[w0].to(device)
    for c0 in range(1, L, chunk):
        c1 = min(L, c0 + chunk)
        rw = torch.tensor(rowwin[:, c0:c1]); rp = torch.tensor(rowpos[:, c0:c1])
        Eb = E[rw, rp].to(device)                      # [nc, n, P]
        if peel is not None:
            Eb = pe(Eb, rw, rp)
        Cb = C[rw, rp].to(device)                      # [nc, n]
        rwd = rw.to(device)
        for j in range(c1 - c0):
            t = c0 + j
            v = Vd[rwd[:, j]]                          # [nc, K+1]
            tr = _prior_trans(Cb[:, j], nsw, sb, v[:, nf1] + v[:, nf2])
            best, idx = (delta.unsqueeze(2) + tr).max(dim=1)
            ok = valid_t[:, t].unsqueeze(1)
            delta = torch.where(ok, Eb[:, j] + best, delta)
            bp[t] = torch.where(ok, idx, ident).to(torch.int16)
    path = _backtrace(bp[1:], delta.argmax(dim=1), "cpu").numpy()
    out = np.zeros(N * T, np.int64)
    for ci, (sw, sp) in enumerate(seqs):
        out[sw * T + sp] = path[ci, :len(sw)]
    return torch.tensor(out)


@torch.no_grad()
def _viterbi_wholechrom_plain(E, C, nsw, stay_bonus, contig, device, own=None):
    """Whole-chromosome decode for models WITHOUT supervised heads (no affinity prior): per contig, its owned
    rows laid end to end and decoded by ONE _dcrf_viterbi (the same pair transition as the per-window kernel;
    a window's first row uses that row's own switch cost C[w, 0]). E [N,T,P], C [N,T]. Returns [N*T] pair
    indices (rows a window does not own are meaningless)."""
    N, T, P = E.shape
    out = np.zeros(N * T, np.int64)
    nsw = nsw.to(device); sb = torch.as_tensor(stay_bonus).to(device)
    for sw, sp in _wholechrom_rows(contig, own, N, T):
        e = E[torch.from_numpy(sw), torch.from_numpy(sp)].unsqueeze(0).to(device)
        cc = C[torch.from_numpy(sw), torch.from_numpy(sp)].unsqueeze(0).to(device)
        out[sw * T + sp] = _dcrf_viterbi(e, cc, nsw, sb)[0].cpu().numpy()
    return torch.tensor(out)


@torch.no_grad()
def window_het_fraction(model, feats, count, ext_emb, device, batch_size):
    """[N]: each window's het fraction = mean over its rows of the supervised het head."""
    out = []
    for s in range(0, len(feats), batch_size):
        cb = count[s:s + batch_size].to(device) if count is not None else None
        model(feats[s:s + batch_size].to(device), ext_emb=ext_emb[s:s + batch_size].to(device), count=cb)
        out.append(torch.sigmoid(model._heads["het_logit"].float()).mean(1).cpu())
    return torch.cat(out)


def pool_windows(v, contig, radius):
    """Pool a per-window value [N] (windows in contig order): radius < 0 -> whole-sample mean,
    0 -> mean over the window's contig, > 0 -> mean over +-radius windows of the same contig."""
    if radius < 0:
        return torch.full_like(v, float(v.mean()))
    out = torch.empty_like(v)
    for c in np.unique(contig):
        idx = np.nonzero(contig == c)[0]
        x = v[idx]
        if radius == 0:
            out[idx] = x.mean()
            continue
        cs = torch.cat([torch.zeros(1), x.cumsum(0)])
        lo = np.clip(np.arange(len(idx)) - radius, 0, len(idx))
        hi = np.clip(np.arange(len(idx)) + radius + 1, 0, len(idx))
        out[idx] = (cs[hi] - cs[lo]) / torch.tensor(hi - lo, dtype=torch.float32)
    return out


def regional_affinity(model, feats, count, ext_emb, device, batch_size, contig, radius):
    """[N,K]: per window, the mean affinity-head probability over the windows of the same contig
    within +-radius windows (windows are in contig order, as windowed_k25native_wcount.npy)."""
    rows = []
    for s in range(0, len(feats), batch_size):
        xb = feats[s:s + batch_size].to(device)
        eb = ext_emb[s:s + batch_size].to(device)
        cb = count[s:s + batch_size].to(device) if count is not None else None
        with torch.no_grad():
            model(xb, ext_emb=eb, count=cb)
        rows.append(torch.sigmoid(model._heads["aff_logit"].float()).cpu())
    a = torch.cat(rows)                                              # [N,K]
    out = torch.empty_like(a)
    contig = np.asarray(contig)
    for c in np.unique(contig):
        idx = np.nonzero(contig == c)[0]
        cs = torch.cat([torch.zeros(1, a.shape[1]), a[idx].cumsum(0)])
        lo = np.clip(np.arange(len(idx)) - radius, 0, len(idx))
        hi = np.clip(np.arange(len(idx)) + radius + 1, 0, len(idx))
        out[idx] = (cs[hi] - cs[lo]) / torch.tensor(hi - lo, dtype=torch.float32)[:, None]
    return out


@torch.no_grad()
def pooled_affinity(model, feats, count, ext_emb, device, batch_size=256):
    """Supervised-heads affinity for one sample: mean over ALL its windows of the per-window
    affinity-head probabilities -> [K] (the per-sample pooled prior)."""
    acc, n = None, 0
    for s in range(0, len(feats), batch_size):
        xb = feats[s:s + batch_size].to(device)
        eb = ext_emb[s:s + batch_size].to(device)
        cb = count[s:s + batch_size].to(device) if count is not None else None
        model(xb, ext_emb=eb, count=cb)
        a = torch.sigmoid(model._heads["aff_logit"].float()).sum(0)
        acc = a if acc is None else acc + a
        n += xb.shape[0]
    return acc / n


def _window_error_slots(true_lo_w0, true_hi_w0, maj_lo, maj_hi):
    """Multiset difference between one window's true founder pair and its
    majority predicted pair -- e.g. true=(B73,B73) vs pred=(B73,Oh43)
    yields [(B73,Oh43)], the one mismatched slot. A plain set difference
    would collapse this to nothing when the true pair is homozygous
    (duplicate elements), so this uses collections.Counter instead."""
    from collections import Counter
    true_ms = Counter([int(true_lo_w0), int(true_hi_w0)])
    pred_ms = Counter([int(maj_lo), int(maj_hi)])
    wrong_true = list((true_ms - pred_ms).elements())
    wrong_pred = list((pred_ms - true_ms).elements())
    return list(zip(wrong_true, wrong_pred))


def score_ibd_adjusted_accuracy(pred_lo, pred_hi, true_lo, true_hi, valid,
                                 raw_counts, row_idx, num_parents, ibd_thresh=0.8):
    """The scoring half of ibd_adjusted_accuracy, taking predictions
    directly instead of a model+data pair -- lets this metric be applied to
    ANY model's predictions on the same real sample (e.g. comparing the
    older non-indel GRITSCRFDiploid against GRITSCRFDiploidIndel apples-to-
    apples: same truth, same raw-support check, same ibd_thresh, only the
    predictions differ). See ibd_adjusted_accuracy's docstring for the full
    mechanism description; this is the reusable core of it.

    IMPORTANT CALIBRATION CAVEAT (found via a genome-wide genotype-level
    rescore, not just founder-decode -- do not re-litigate without new
    evidence): the ibd_thresh=0.8 raw-read-count-ratio test verifies tied
    READ-MAPPING support between the true and predicted founder, NOT tied
    SNP GENOTYPE. A window can show tied raw counts (repetitive sequence,
    paralogy, anchor/liftover ambiguity -- the same mechanism that produces
    "PLACED" vs "EXACT" reads) without the two founders actually agreeing
    at most individual SNP positions inside that window. Confirmed on real
    IDX-HYB Oh43xIl14H: this metric reports ~flat ~99.6-99.9% accuracy at
    every depth (0.01x-2.0x), but the genome-wide SNP+RefCall-restricted
    genotype comparator (compare_gvcf_truth_diploid.py --snp-refcall-
    metrics, which independently excludes all indel-classified sites) shows
    real, depth-INCREASING SNP-level error (0.64%->2.65% SNP-class error,
    0.1x->2.0x) that tracks the model's RAW (non-adjusted) founder error far
    more closely than this "IBD-adjusted" number. Root cause: as real depth
    rises, the CRF's Viterbi decode becomes more CONFIDENT in the whole-
    window majority call (via stay_bonus reinforcing within-window
    consistency) -- more confidence, not more correctness, when the
    underlying read-mapping signal was ambiguous to begin with. So: treat
    this function's "credited" windows as "real, non-random read-mapping
    confound identified" (a legitimate, still-useful signal -- these are
    NOT arbitrary/random model errors), not as "verified correct at the
    genotype level." Don't assume ibd_adjusted_acc approximates true
    SNP-level accuracy, especially at higher real depth.

    pred_lo/pred_hi/true_lo/true_hi/valid: [N,T]. raw_counts: raw.npy's
    count block (or anything indexable as raw_counts[rows, :num_parents]).
    row_idx: list of N real-row-index arrays, one per window.

    Returns (pair_acc, ibd_adjusted_acc, n_windows_credited, n_windows_checked).
    """
    pair_acc = float(((pred_lo == true_lo) & (pred_hi == true_hi))[valid].mean())

    # Vectorized pre-filter (experiments/depth-confidence-fix/, same class of
    # fix as homo_scale_from_affinity's earlier O(N) loop): compute has_err/
    # has_switch for ALL N windows at once, and batch-gather raw_counts for
    # every remaining candidate in ONE fancy-index call instead of N separate
    # per-window mmap reads -- verified bit-exact against the original
    # per-window loop on real data (bench_score_ibd_adjusted.py). The
    # per-window majority-vote/_window_error_slots logic is deliberately left
    # as a loop over just the (usually much smaller) candidate set -- low
    # risk, and not the actual bottleneck (0.02-0.34s even at N=28k;
    # infer_real_founder_pairs's Viterbi decode dominates real eval time by
    # 2+ orders of magnitude).
    N, T = pred_lo.shape
    correct = (pred_lo == true_lo) & (pred_hi == true_hi)
    has_err = (~correct & valid).any(axis=1)
    has_switch = (true_lo != true_lo[:, :1]).any(axis=1) | (true_hi != true_hi[:, :1]).any(axis=1)
    candidates = np.flatnonzero(has_err & ~has_switch)

    credited = np.zeros((N, T), dtype=bool)
    n_checked, n_credited_windows = 0, 0

    if candidates.size:
        idx2d = np.stack([row_idx[w] for w in candidates], axis=0)              # [C,T]
        mean_support_all = np.asarray(raw_counts[idx2d, :num_parents]).astype(np.float64).mean(axis=1)  # [C,K]

        for i, w in enumerate(candidates):
            err_w = (~correct[w]) & valid[w]
            pairs, counts = np.unique(np.stack([pred_lo[w], pred_hi[w]], axis=1), axis=0, return_counts=True)
            maj_lo, maj_hi = pairs[np.argmax(counts)]
            slots = _window_error_slots(true_lo[w, 0], true_hi[w, 0], maj_lo, maj_hi)
            if not slots:
                continue  # majority call is actually right even though some sites in the window differ
            mean_support = mean_support_all[i]
            n_checked += 1
            ok = all(mean_support[tf] > 1e-9 and mean_support[pf] / mean_support[tf] >= ibd_thresh
                     for tf, pf in slots)
            if ok:
                credited[w] = err_w
                n_credited_windows += 1

    adjusted_correct = ((pred_lo == true_lo) & (pred_hi == true_hi)) | credited
    ibd_adj_acc = float(adjusted_correct[valid].mean())
    return pair_acc, ibd_adj_acc, n_credited_windows, n_checked


def ibd_adjusted_accuracy(model, data, num_parents, true_lo, true_hi, valid,
                           raw_counts, row_idx, device=None, ibd_thresh=0.8, row_bin=None):
    """row_bin [N,T] (required: the decode is whole-chromosome only, see WHOLECHROM_DOC).
    Second real-data accuracy metric alongside plain pair_acc: credits
    window-level errors that real raw read support cannot actually
    distinguish from the true call (a real, non-random read-MAPPING
    confound -- verified this session: 95.3% of real RIL2 errors and 87.7%
    of real HYB errors show the wrong founder's real support statistically
    tied with or exceeding the true founder's, concentrated in B73-
    involving pairs with confirmed local IBD tracts on chr5/6/7/8).

    CAVEAT (read score_ibd_adjusted_accuracy's docstring in full before
    treating this as "true accuracy"): "tied raw read support" is NOT the
    same claim as "tied SNP genotype". A genome-wide genotype-level rescore
    found this metric reports flat ~99.6-99.9% for real HYB at every depth
    while the actual SNP+RefCall-restricted genotype error rises real and
    sharply with depth (0.64%->2.65% SNP-class error, 0.1x->2.0x) -- this
    metric is a legitimate "is the error explainable by a real mapping
    confound, not random noise" signal, not a genotype-level correctness
    guarantee, and its accuracy degrades specifically as real depth rises
    (the CRF gets more CONFIDENT in an already-ambiguous majority call, not
    more correct).

    For each 512-site window, compares the model's majority predicted pair
    to the true pair (using infer_real_founder_pairs -- the one canonical
    inference path). If they disagree AND the window has a single
    well-defined true pair (no internal truth switch), checks the
    mismatched founder(s)' real raw read support (mean over the window's
    real rows, from `raw_counts` = raw.npy's [:, :num_parents] count block)
    against the true founder(s)'. If the wrong founder's support is
    >=ibd_thresh (default 0.8) of the true founder's, the whole window is
    credited as correct for this metric. Internal-truth-switch windows, or
    windows where support can't be assessed, are left unadjusted (scored
    exactly as pair_acc).

    Thin wrapper around score_ibd_adjusted_accuracy (the reusable scoring
    core -- use that directly to score a DIFFERENT model's predictions on
    the same sample/truth/raw-support for an apples-to-apples comparison).

    data: [N,T,2*num_parents+2] real array. true_lo/true_hi/valid: [N,T]
    per-site (pass constant arrays for INBRED/HYB, real oracle per-site
    arrays for kinds like RIL2 whose true pair varies along the genome).
    row_idx: list of N real-row-index arrays, one per window, matching
    data's window boundaries (see ropebwt_npy_to_matrix.py's --window-size
    chunking -- same convention test_real_data_affinity.py's
    _ril2_truth_windows uses).

    Returns (pair_acc, ibd_adjusted_acc, n_windows_credited, n_windows_checked).
    """
    pred_lo, pred_hi = infer_real_founder_pairs(model, data, num_parents, device=device, row_bin=row_bin)
    return score_ibd_adjusted_accuracy(pred_lo, pred_hi, true_lo, true_hi, valid,
                                        raw_counts, row_idx, num_parents, ibd_thresh=ibd_thresh)


# Hyperparameters that change what a warm-started checkpoint's weights MEAN
# (emission-head wiring, pair-emission offset, feature conditioning, shapes):
# a mismatch silently fine-tunes the weights under a different model. Found
# the hard way -- every low-rate and held-out-augment retrain warm-started
# diploid-indel-v3-k25-overlay-affinity (time_local_emis=True,
# homo_penalty=3.0) without those flags, and the bisection in
# experiments/depth-confidence-fix/ showed that alone collapses training
# (val_pair_acc 0.03 vs 0.50) regardless of the data.
WARM_START_MODEL_HPARAMS = ("num_parents", "d_model", "n_heads", "n_layers",
                            "time_local_emis", "homo_penalty", "learned_het",
                            "founder_affinity")
# Optimization-schedule hparams: legitimately changeable, but worth a warning.
WARM_START_SCHEDULE_HPARAMS = ("warmup_steps", "spike_skip")


def warm_start_hparam_mismatches(ckpt_hparams, run_hparams):
    """Compare a warm-start checkpoint's saved hyper_parameters against this
    run's. Returns (model_mismatches, schedule_mismatches), each a list of
    (name, ckpt_value, run_value). Keys absent from the checkpoint (older
    checkpoints predating a flag) are skipped rather than guessed."""
    model_mm, sched_mm = [], []
    for keys, out in ((WARM_START_MODEL_HPARAMS, model_mm),
                      (WARM_START_SCHEDULE_HPARAMS, sched_mm)):
        for k in keys:
            if k in ckpt_hparams and k in run_hparams and ckpt_hparams[k] != run_hparams[k]:
                out.append((k, ckpt_hparams[k], run_hparams[k]))
    return model_mm, sched_mm


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--workdir", default="/workdir/esb33")
    p.add_argument("--num-parents", type=int, default=24)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--test-frac", type=float, default=0.10)
    p.add_argument("--limit-n", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0,
                   help="Seed for the individual-level train/val/test shuffle.")
    p.add_argument("--legacy-tail-split", action="store_true",
                   help="Old unshuffled split (val/test = file-order tail). Only for "
                        "reproducing pre-2026-09-23 runs: on concatenated inbred+outbred "
                        "data it makes val a single individual type.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--accumulate-grad-batches", type=int, default=1,
                   help="Accumulate gradients over N micro-batches per optimizer "
                        "step (Lightning's own mechanism), for an effective batch "
                        "of --batch-size * N without the memory cost of a larger "
                        "real batch. --spike-skip's gradient-norm check "
                        "(on_before_optimizer_step) already fires once per "
                        "effective step under accumulation, no changes needed "
                        "there; its loss-based check (per micro-batch, in "
                        "training_step) reflects only the LAST micro-batch of "
                        "each group rather than every one -- a minor, accepted "
                        "reduction in that one signal's granularity, not a "
                        "correctness issue.")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gate-reg", type=float, default=0.05)
    p.add_argument("--time-local-emis", action="store_true")
    p.add_argument("--fast-cells", action="store_true",
                   help="Exact 516-row cell-embedding lookup instead of the "
                        "per-cell MLP (inference-time speedup; off by default "
                        "during training, mirrors FounderPathEncoder.binary_cells).")
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--grad-clip", type=float, default=1.0,
                   help="Gradient-norm clip value")
    p.add_argument("--cosine-decay", action="store_true",
                   help="Warmup then cosine-decay LR to ~0 (E8 stability recipe; "
                        "needs --warmup-steps > 0)")
    p.add_argument("--spike-skip", action="store_true",
                   help="Skip optimizer steps with non-finite or spiking grad-norm")
    p.add_argument("--spike-mult", type=float, default=8.0,
                   help="Skip a step if raw grad-norm > this × running EMA")
    p.add_argument("--loss-spike-mult", type=float, default=5.0,
                   help="With --spike-skip, also skip a step if its CRF NLL > this × "
                        "running EMA (catches localized partition spikes the global "
                        "grad-norm misses)")
    p.add_argument("--ema", action="store_true",
                   help="Maintain a weight EMA and use it for validation + the saved "
                        "checkpoint (tames late-epoch oscillation/collapse)")
    p.add_argument("--ema-decay", type=float, default=0.999,
                   help="EMA decay (effective window ~1/(1-decay) steps)")
    p.add_argument("--homo-penalty", type=float, default=0.0,
                   help="Subtract from homozygous pair emissions (het prior); "
                        "counters the all-homozygous collapse of single-read diploid.")
    p.add_argument("--adaptive-homo", action="store_true",
                   help="Scale --homo-penalty per individual by a genome-wide het "
                        "proxy over the ternary MATCH view (0 for inbred lines, 1 "
                        "for outbred). Needs --windows-per-individual.")
    p.add_argument("--het-inbred", type=float, default=0.23,
                   help="Het-proxy calibration floor (inbred/F=1 endpoint). "
                        "TRAINING_PLAN.md §3: needs fresh empirical values once real "
                        "indel-mode simulator output exists — the 0.23 default is "
                        "copied from the binary model's calibration, a placeholder, "
                        "not a measurement on this format.")
    p.add_argument("--het-outbred", type=float, default=0.50,
                   help="Het-proxy calibration ceiling (outbred/F=0 endpoint); "
                        "see --het-inbred.")
    p.add_argument("--learned-het", action="store_true",
                   help="Per-locus encoder-driven homozygous penalty (replaces "
                        "fixed --homo-penalty). The emission-side het signal.")
    p.add_argument("--windows-per-individual", type=int, default=100)
    p.add_argument("--founder-affinity", action="store_true",
                   help="Condition the encoder on a per-individual founder-affinity "
                        "prior (ext_bias) over the ternary MATCH view. Needs "
                        "--windows-per-individual.")
    p.add_argument("--precision", default="bf16-mixed")
    p.add_argument("--max-epochs", type=int, default=5)
    p.add_argument("--val-check-interval", type=int, default=0,
                   help="Validate every N training steps (0 = once per epoch). "
                        "Counts micro-batches, not effective (post-accumulation) "
                        "optimizer steps -- with --accumulate-grad-batches > 1, "
                        "scale this down proportionally to keep the same "
                        "validation cadence relative to real weight updates.")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--run-name", default="diploid-indel-pair")
    p.add_argument("--resume", default=None,
                   help="Path to a .ckpt to resume training from (optimizer/scheduler "
                        "state included; passed as Trainer.fit(ckpt_path=...)).")
    p.add_argument("--warm-start-ckpt", default=None,
                   help="Path to a .ckpt to load ONLY the model weights from "
                        "(strict=False, e.g. an older checkpoint that predates "
                        "density_proj -- experiments/depth-confidence-fix/), then "
                        "train fresh (new optimizer/scheduler/epoch state) -- unlike "
                        "--resume, which requires an exact architecture match and "
                        "restores full trainer state. Mutually exclusive with --resume.")
    p.add_argument("--train-homo-scale", action="store_true",
                   help="with --founder-affinity: scale the homozygous penalty per simulated individual "
                        "by its true kind (0 inbred, 1 hybrid), as the router does at inference; "
                        "default applies the full penalty to every individual")
    p.add_argument("--emission", choices=["learned", "likelihood", "likelihood_dist"], default="learned",
                   help="CRF emission source: learned (encoder founder scores, default) or likelihood "
                        "(per-row read log-likelihood from the ternary state, 3 shared learned values; "
                        "the encoder only supplies the gate and switch cost)")
    p.add_argument("--pair-emission", choices=["sum", "mixture"], default="sum",
                   help="pair-state emission from per-founder scores: sum (e_i + e_j, default) or "
                        "mixture (logaddexp(e_i, e_j) - log 2: each row explained by either haplotype)")
    p.add_argument("--supervised-heads", choices=["off", "stage1", "stage2"], default="off",
                   help="stage1: train the encoder only on simulator-truth head targets (gate=row "
                        "clean from <data>.prov.npy, switch, het, per-individual affinity); stage2: "
                        "freeze everything but the CRF scalars and fit them with the CRF loss "
                        "(warm start from the stage-1 ckpt, --aff-pred for the pooled affinity)")
    p.add_argument("--no-founder-prior", action="store_true",
                   help="--supervised-heads stage2: freeze the CRF founder (affinity) prior weight at 0")
    p.add_argument("--freeze-emission", action="store_true",
                   help="--supervised-heads stage2: do not fit the read log-likelihood table; keep the "
                        "warm-start checkpoint's values and fit only the switch / prior / dosage / ood weights")
    p.add_argument("--fix-xo-scale", type=float, default=None,
                   help="--supervised-heads stage2: set the window crossover scale to this value and freeze it "
                        "(the other CRF scalars are fitted around it). Off (default): fitted from the warm-start value")
    p.add_argument("--del-rho-fit", type=float, default=None,
                   help="--supervised-heads: presence-aware pair emission with a fitted read-yield ratio "
                        "rho for haplotypes whose founder is deleted at the locus (this is its initial "
                        "value; fitted in stage 2). Off: the plain mixture")
    p.add_argument("--del-win", type=int, default=16,
                   help="--del-rho-fit: +-rows used to infer a founder's deletion status on its MATCH rows")
    p.add_argument("--no-null", action="store_true",
                   help="drop the null founder from the CRF in training and decoding (every row gets a "
                        "panel pair); for data with no null labels, e.g. heldout_closest_relabel.py output")
    p.add_argument("--extra-heads", action="store_true",
                   help="--supervised-heads: add the deletion-dosage and out-of-panel heads (targets: "
                        "--prov-deletion-bits provenance and <data>.ood.npy from heldout_augment_v2.py)")
    p.add_argument("--gate-target", choices=["prov", "support"], default="prov",
                   help="--supervised-heads gate target: simulator provenance (default) or 'the row "
                        "matches the true founder of the haplotype it was read from'")
    p.add_argument("--aff-source", choices=["head", "reads"], default="head",
                   help="--supervised-heads CRF founder prior: pooled affinity head, or the sample's "
                        "genome-wide read match rate (no affinity head/loss in stage 1)")
    p.add_argument("--aff-target-scope", choices=["individual", "window"], default="individual",
                   help="stage1 affinity-head target: the individual's genome-wide founder fractions "
                        "(default) or each window's own (pooled over windows at decode = the former)")
    p.add_argument("--no-distance", action="store_true",
                   help="ablation: replace the anchor-distance channel with a constant 0 (train and "
                        "inference; saved in the checkpoint), so the encoder sees only the ternary array")
    p.add_argument("--het-prior", choices=["row", "segment", "off"], default="row",
                   help="--supervised-heads: het-head prior on every row (row), once per segment "
                        "(segment: row 0 and each pair-state change) or not at all (off)")
    p.add_argument("--xo-placement", action="store_true",
                   help="supervised heads: spread the window crossover count over rows in proportion "
                        "to the per-row switch head (default: uniformly over the window)")
    p.add_argument("--prov-labels", default=None,
                   help="[N,T] int8 row-provenance sidecar (default <data minus .npy>.prov.npy)")
    p.add_argument("--aff-pred", default=None,
                   help="stage2: [N/G,K] pooled affinity-head predictions (pool_affinity.py)")
    p.add_argument("--limit-train-batches", type=float, default=1.0,
                   help="fraction of training batches per epoch (Lightning), e.g. for stage2")
    p.add_argument("--tie-aware-loss", action="store_true",
                   help="credit any founder pair IBD-equivalent (same ancestral lineage at the "
                        "row) to the labelled pair; needs per-row lineage labels (--lineage-labels)")
    p.add_argument("--lineage-labels", default=None,
                   help="[N,T,K] int8 per-row lineage sidecar (default with --tie-aware-loss: "
                        "<data minus .npy>.lin.npy, written by gen_training_data.py)")
    p.add_argument("--row-mask", default=None,
                   help="[N,T] bool sidecar (e.g. grape <data>.orig.npy, False = mirror-copy row): False rows "
                        "are left out of the supervised-heads losses (stage1 per-row head targets; the window "
                        "crossover count still spans all rows) and their labels are not enforced in the stage2 "
                        "CRF NLL. Needs --founder-affinity. Default: every row counts")
    p.add_argument("--allow-hparam-mismatch", action="store_true",
                   help="Proceed even if --warm-start-ckpt was trained with different "
                        "model hparams (time_local_emis, homo_penalty, ...) than this "
                        "run's flags. Off by default: such a mismatch silently changes "
                        "what the loaded weights mean.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.resume and args.warm_start_ckpt:
        raise SystemExit("--resume and --warm-start-ckpt are mutually exclusive")
    workdir = Path(args.workdir)
    ckpt_dir = workdir / "checkpoints" / args.run_name
    log_dir = workdir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    lin_path = None
    if args.tie_aware_loss:
        lin_path = args.lineage_labels or str(Path(args.data).with_suffix("")) + ".lin.npy"
        if not Path(lin_path).exists():
            raise SystemExit(f"--tie-aware-loss: lineage labels not found at {lin_path}")
        if not (args.founder_affinity or args.adaptive_homo):
            raise SystemExit("--tie-aware-loss needs the individual-aligned splits "
                             "(--founder-affinity or --adaptive-homo)")
    prov_path = None
    if args.supervised_heads != "off":
        if not (args.founder_affinity and args.tie_aware_loss):
            raise SystemExit("--supervised-heads needs --founder-affinity and --tie-aware-loss "
                             "(individual splits + lineage labels)")
        if args.supervised_heads == "stage1":
            prov_path = args.prov_labels or str(Path(args.data).with_suffix("")) + ".prov.npy"
            if not Path(prov_path).exists():
                raise SystemExit(f"--supervised-heads stage1: provenance not found at {prov_path}")
    if args.founder_affinity:
        train_ds, val_ds, _ = make_indel_diploid_affinity_splits(
            args.data, args.num_parents, args.val_frac, args.test_frac,
            args.windows_per_individual, limit_n=args.limit_n,
            split_seed=args.split_seed, legacy_tail_split=args.legacy_tail_split,
            lin_path=lin_path, train_homo_scale=args.train_homo_scale,
            prov_path=prov_path,
            aff_targets=args.supervised_heads == "stage1" and args.aff_source == "head",
            aff_pred_path=args.aff_pred, aff_target_scope=args.aff_target_scope,
            ood_path=(str(Path(args.data).with_suffix("")) + ".ood.npy"
                      if args.extra_heads and args.supervised_heads == "stage1" else None),
            rmask_path=args.row_mask)
    elif args.adaptive_homo:
        train_ds, val_ds, _ = make_indel_diploid_individual_splits(
            args.data, args.num_parents, args.val_frac, args.test_frac,
            args.windows_per_individual, het_inbred=args.het_inbred,
            het_outbred=args.het_outbred, limit_n=args.limit_n,
            split_seed=args.split_seed, legacy_tail_split=args.legacy_tail_split,
            lin_path=lin_path)
    else:
        train_ds, val_ds, _ = make_indel_diploid_splits(
            args.data, args.num_parents, args.val_frac, args.test_frac,
            limit_n=args.limit_n)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = GRITSCRFDiploidIndel(
        num_parents=args.num_parents, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, lr=args.lr, gate_reg=args.gate_reg,
        time_local_emis=args.time_local_emis, warmup_steps=args.warmup_steps,
        homo_penalty=args.homo_penalty, cosine_decay=args.cosine_decay,
        spike_skip=args.spike_skip, spike_mult=args.spike_mult,
        loss_spike_mult=args.loss_spike_mult,
        learned_het=args.learned_het, founder_affinity=args.founder_affinity,
        fast_cells=args.fast_cells, tie_aware_loss=args.tie_aware_loss,
        pair_emission=args.pair_emission, emission=args.emission,
        supervised_heads=args.supervised_heads, xo_placement=args.xo_placement,
        het_prior=args.het_prior, no_distance=args.no_distance, aff_source=args.aff_source,
        gate_target=args.gate_target, extra_heads=args.extra_heads, no_null=args.no_null,
        freeze_emission=args.freeze_emission, del_rho_fit=args.del_rho_fit, del_win=args.del_win)

    if args.warm_start_ckpt:
        # Weight-only load (strict=False): the source checkpoint may predate
        # params this architecture has since gained (e.g. density_proj --
        # experiments/depth-confidence-fix/), which stay at this model's own
        # init (zero, for density_proj) rather than being an error. Optimizer/
        # scheduler/epoch state is intentionally NOT restored -- this is a
        # fresh training run seeded with old weights, not a resumed one.
        ck = torch.load(args.warm_start_ckpt, map_location="cpu", weights_only=False)
        model_mm, sched_mm = warm_start_hparam_mismatches(
            ck.get("hyper_parameters", {}), dict(model.hparams))
        fmt = lambda mm: ", ".join(f"{k}: ckpt={a!r} run={b!r}" for k, a, b in mm)
        if sched_mm:
            print(f"WARNING --warm-start-ckpt schedule hparams differ: {fmt(sched_mm)}")
        if model_mm:
            msg = (f"--warm-start-ckpt model hparams differ from this run's flags: "
                   f"{fmt(model_mm)}")
            if not args.allow_hparam_mismatch:
                raise SystemExit(msg + " (pass the checkpoint's flags, or "
                                 "--allow-hparam-mismatch if intentional)")
            print("WARNING " + msg)
        sd = ck["state_dict"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"--warm-start-ckpt {args.warm_start_ckpt}: "
              f"missing={missing} unexpected={unexpected}")
    if args.no_founder_prior and args.supervised_heads != "off":
        # founder prior frozen at 0 (no sample-match-rate prior in the CRF); the other CRF numbers
        # are fitted around its absence. On v6 fit B, zeroing it after fitting helped every MIX/OUT class
        with torch.no_grad():
            model.aff_w.zero_()
        model.aff_w.requires_grad_(False)
        if hasattr(model, "aff_ood_s"):
            model.aff_ood_s.requires_grad_(False)
        print("--no-founder-prior: aff_w frozen at 0", flush=True)

    if args.fix_xo_scale is not None:
        if args.supervised_heads != "stage2":
            raise SystemExit("--fix-xo-scale needs --supervised-heads stage2")
        if args.fix_xo_scale <= 0:
            raise SystemExit("--fix-xo-scale must be > 0")
        # constrained switching: real progeny over-switch at the freely fitted scale (grape-v1 6.76)
        with torch.no_grad():
            model.log_xo_scale.fill_(math.log(args.fix_xo_scale))
        model.log_xo_scale.requires_grad_(False)
        print(f"--fix-xo-scale: crossover scale frozen at {args.fix_xo_scale}", flush=True)

    # Checkpoint/stop on val/pair_acc (max), matching train_diploid.py: the CRF
    # partition NLL can spike on long-block data even as Viterbi accuracy stays
    # good, so selecting on loss can discard the best model.
    sel_metric = "val_pair_acc_tie" if args.tie_aware_loss else "val_pair_acc"
    sel_mode = "max"
    if args.supervised_heads == "stage1":          # heads only: select on the summed head losses
        sel_metric, sel_mode = "val_head_total", "min"
    callbacks = [
        # tie-aware runs select on tie-aware accuracy: exact-pair accuracy is
        # arbitrary among lineage-equivalent founders there
        ModelCheckpoint(dirpath=str(ckpt_dir), monitor=sel_metric,
                        mode=sel_mode, save_top_k=2, save_last=True,
                        filename="d-{epoch:02d}-{" + sel_metric + ":.4f}"),
        EarlyStopping(monitor=sel_metric, mode=sel_mode, patience=args.patience),
    ]
    if args.ema:
        callbacks.append(EMACallback(args.ema_decay))
    trainer = pl.Trainer(
        max_epochs=args.max_epochs, callbacks=callbacks,
        logger=TensorBoardLogger(str(log_dir), name=args.run_name),
        accelerator="auto", devices=args.devices, precision=args.precision,
        val_check_interval=(args.val_check_interval or None),
        gradient_clip_val=args.grad_clip,
        accumulate_grad_batches=args.accumulate_grad_batches,
        limit_train_batches=args.limit_train_batches)
    trainer.fit(model, train_loader, val_loader, ckpt_path=args.resume)
    print(f"Best checkpoint: {callbacks[0].best_model_path}")


if __name__ == "__main__":
    main()
