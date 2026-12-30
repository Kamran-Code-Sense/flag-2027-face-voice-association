import numpy as np
import torch

from voxvisage.deep import LinearFOP, initial_params, supervised_infonce
from voxvisage.helm import HelmModel

# The saved models' format: these names must not change.
HELM_TOP_LEVEL = {
    "face",
    "voice",
    "log_kappa",
    "log_tau",
    "prototypes",
    "anchors",
    "gender_head",
    "bridge",
    "lambda_raw",
    "alpha_raw",
    "beta",
    "gate_logits",
    "mu_f",
    "logvar_f",
    "mu_v",
    "logvar_v",
    "attr_token",
    "ident_token",
    "coattn",
    "rel_mlp",
}


def _batch(n=24, classes=6):
    torch.manual_seed(0)
    y = torch.arange(n) % classes
    gender = y % 2
    return torch.randn(n, 16 + 32 + 12), torch.randn(n, 8 + 10 + 14), y, gender, torch.arange(classes) % 2


def test_helm_parameter_names_are_the_saved_format():
    model = HelmModel([16, 32, 12], [8, 10, 14], 6, bio_index=1)
    assert {k.split(".")[0] for k in model.state_dict()} == HELM_TOP_LEVEL
    n = sum(p.numel() for p in model.parameters())
    assert n == sum(p.numel() for p in model.aligner_parameters()) + sum(
        p.numel() for p in model.associator_parameters()
    )


def test_helm_losses_are_finite_and_scores_are_per_pair():
    for hyperbolic in (False, True):
        model = HelmModel([16, 32, 12], [8, 10, 14], 6, bio_index=1, hyperbolic=hyperbolic)
        bf, bv, y, gender, class_gender = _batch()
        loss1, _ = model.stage1_loss(bf, bv, y, gender, class_gender)
        loss2 = model.stage2_loss(bf, bv, y, gender, class_gender)
        assert torch.isfinite(loss1) and torch.isfinite(loss2)
        loss2.backward()
        model.eval()
        whole = model.score_pairs(bf, bv)
        assert whole.shape == (24,)
        assert torch.allclose(whole[5:6], model.score_pairs(bf[5:6], bv[5:6]), atol=1e-5)


def test_the_same_seed_gives_the_same_helm_model():
    torch.manual_seed(7)
    a = HelmModel([16, 32, 12], [8, 10, 14], 6, bio_index=1).state_dict()
    torch.manual_seed(7)
    b = HelmModel([16, 32, 12], [8, 10, 14], 6, bio_index=1).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_deep_head_initialisation_scores_and_loss():
    p = initial_params(20, 12, seed=42)
    assert all(np.array_equal(p[k], initial_params(20, 12, seed=42)[k]) for k in p)
    assert not np.array_equal(p["w_face"], initial_params(20, 12, seed=43)["w_face"])
    model = LinearFOP(p)
    torch.manual_seed(0)
    f, v = torch.randn(9, 20), torch.randn(9, 12)
    assert torch.allclose(model.pair_scores(f, v), model.score_matrix(f, v).diagonal(), atol=1e-6)
    loss = supervised_infonce(model.score_matrix(f, v), torch.arange(9) % 3, 0.1)
    assert torch.isfinite(loss) and float(loss) > 0
    again = LinearFOP(model.export())
    assert torch.equal(again.pair_scores(f, v), model.pair_scores(f, v))
