import numpy as np
import pytest

from voxvisage import features as ft
from voxvisage.cache import FeatureCache


def test_unit_norm_and_centring_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    raw = {
        "clip_face": rng.standard_normal((20, 5)).astype(np.float32),
        "face_biometrics": (rng.standard_normal((20, 4)) * [1, 10, 100, 1000] + 7).astype(np.float32),
    }
    experts = ["clip_face", "face_biometrics"]
    std = ft.fit_standardization(experts, raw)
    assert set(std) == {"face_biometrics"}
    unit = ft.unit_blocks(experts, raw, std)
    assert all(np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-6) for x in unit.values())
    centring = ft.fit_centring("face", unit)
    x = ft.head_input(experts, "face", raw, std, centring)
    assert x.shape == (20, 9) and x.dtype == np.float32
    ft.save_centring(tmp_path / "c.npz", centring)
    again = ft.load_centring(tmp_path / "c.npz")
    assert again.keys() == centring.keys() and all(np.array_equal(again[k], centring[k]) for k in centring)
    assert ft.same_standardization(std, ft.standardization_from_json(ft.standardization_to_json(std)))


def test_standardised_experts_are_clipped_and_need_their_statistics():
    x = np.array([[0.0], [1.0], [1000.0]], dtype=np.float32)
    z = ft.standardize("face_biometrics", x, {"face_biometrics": (np.array([0.5]), np.array([0.5]))})
    assert z.max() == 5.0 and z.min() == -1.0
    with pytest.raises(ValueError):
        ft.standardize("face_biometrics", x, {})


def test_a_trial_is_processed_on_its_own():
    """A track's rows never influence each other: processing one row alone gives the same values."""
    rng = np.random.default_rng(1)
    raw = {"wavlm": rng.standard_normal((6, 7)).astype(np.float32)}
    centring = {("voice", "wavlm"): rng.standard_normal(7).astype(np.float32) * 0.1}
    whole = ft.head_input(["wavlm"], "voice", raw, None, centring)
    alone = ft.head_input(["wavlm"], "voice", {"wavlm": raw["wavlm"][2:3]}, None, centring)
    assert np.array_equal(whole[2:3], alone)


def test_cache_round_trip_and_integrity(tmp_path):
    cache = FeatureCache(tmp_path)
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    cache.save("voice", "wavlm", "train_English", x, list("abcd"))
    feats, ids, manifest = cache.load("voice", "wavlm", "train_English")
    assert np.array_equal(feats, x) and ids == list("abcd") and manifest["extra"]["extraction_version"] == 1
    npy = cache.paths("voice", "wavlm", "train_English")[0]
    np.save(npy, x + 1)
    with pytest.raises(ValueError, match="Integrity"):
        cache.load("voice", "wavlm", "train_English")
    with pytest.raises(ValueError):
        cache.save("voice", "wavlm", "bad", np.array([[np.nan]], dtype=np.float32), ["a"])
