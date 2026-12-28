"""--row-mask (grape mirror-copy rows): all-True mask == no mask; False rows drop out of per-row head
masks and their CRF label is not enforced; the window crossover count still spans every row."""
import torch
from python.crf.train_diploid_indel import GRITSCRFDiploidIndel


def _model(stage):
    torch.manual_seed(0)
    return GRITSCRFDiploidIndel(num_parents=5, d_model=32, n_heads=4, n_layers=1, tie_aware_loss=True,
                                founder_affinity=True, emission="likelihood", supervised_heads=stage,
                                extra_heads=True, aff_source="reads", gate_target="support", het_prior="off",
                                pair_emission="mixture", time_local_emis=True).eval()


def _batch(B=2, T=16, K=5):
    g = torch.Generator().manual_seed(1)
    X = torch.stack([torch.randint(-1, 2, (B, T, K), generator=g).float(), torch.zeros(B, T, K)], -1)
    h1 = torch.randint(0, K, (B, T), generator=g); h2 = torch.randint(0, K, (B, T), generator=g)
    lin = torch.arange(K).expand(B, T, K).clone()
    return dict(input_embeds=X, h1=h1, h2=h2, lin=lin, ext_emb=torch.rand(B, K, 2, generator=g),
                prov=torch.zeros(B, T, dtype=torch.long), ood=torch.zeros(B, T, dtype=torch.long))


def test_all_true_mask_is_identity():
    for stage in ("stage1", "stage2"):
        m, b = _model(stage), _batch()
        with torch.no_grad():
            l0 = m._step(b)[0]
            l1 = m._step(dict(b, rmask=torch.ones(2, 16, dtype=torch.bool)))[0]
        assert torch.equal(l0, l1), stage


def test_masked_rows():
    m, b = _model("stage1"), _batch()
    rm = torch.ones(2, 16, dtype=torch.bool); rm[:, 8:] = False
    with torch.no_grad():
        m(b["input_embeds"], ext_emb=b["ext_emb"])
    tg = m.head_targets(b["h1"], b["h2"], b["lin"], b["prov"], tern=b["input_embeds"][..., 0], ood=b["ood"], rmask=rm)
    assert not tg["het_mask"][:, 8:].any() and not tg["gate_mask"][:, 8:].any() and not tg["switch_mask"][:, 7:].any()
    assert tg["switch_mask_xo"].all()
    m2 = _model("stage2")
    with torch.no_grad():
        full = m2._step(b)[0]
        masked = m2._step(dict(b, rmask=rm))[0]
    assert masked < full            # fewer enforced labels -> larger allowed set -> lower NLL
