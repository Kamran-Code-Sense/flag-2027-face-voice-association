import json
import zipfile

import numpy as np
import pytest
from synthetic import build_dataset, write_random_heads

from voxvisage.__main__ import main
from voxvisage.fuse import fuse_fused, fuse_heads
from voxvisage.submission import compare_archives, read_archive, write_files
from voxvisage.tracks import TRACK_KEYS, load_tracks


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    data = build_dataset(root, n_speakers=8, rows=4, n_trials=10, seed=1)
    pools = [write_random_heads(root, data, tag, [42, 43], 8) for tag in ("a", "b")]
    config = {"name": "final", "pools": [{"name": f"pool{i}", "helm": h, "deep": d} for i, (h, d) in enumerate(pools)]}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return root


def _system(repo, out, *extra):
    return main(
        [
            "system",
            "--config",
            str(repo / "config.json"),
            "--models",
            str(repo / "models"),
            "--tracks",
            str(repo / "data/raw/eval_set"),
            "--cache",
            str(repo / "data/cache"),
            "--out",
            str(out),
            *extra,
        ]
    )


def test_the_whole_scoring_path_writes_every_trial_in_order(repo, tmp_path):
    assert _system(repo, tmp_path / "run") == 0
    tracks = load_tracks(repo / "data/raw/eval_set")
    assert tuple(tracks) == TRACK_KEYS
    files = read_archive(tmp_path / "run" / "final.zip")
    assert sorted(files) == sorted(t.score_file for t in tracks.values())
    for track in tracks.values():
        ids, values = files[track.score_file]
        assert ids == track.pair_ids and np.all(np.isfinite(values)) and np.all(values >= 0)
    with zipfile.ZipFile(tmp_path / "run" / "pool0_helm.zip") as z:  # a head's archive keeps the tracks' order
        assert z.namelist() == [t.score_file for t in tracks.values()]


def test_scoring_is_deterministic_and_reads_the_reproduced_features_alike(repo, tmp_path):
    _system(repo, tmp_path / "one")
    _system(repo, tmp_path / "two")
    _system(repo, tmp_path / "cached", "--official-from-cache")
    assert compare_archives(tmp_path / "one/final.zip", tmp_path / "two/final.zip")["largest_difference"] == 0.0
    assert (tmp_path / "one/final.zip").read_bytes() == (tmp_path / "two/final.zip").read_bytes()  # the same sha256
    # the synthetic caches of vggface_dag and ecapa_vox2 hold the CSV values, so both routes must agree
    assert compare_archives(tmp_path / "one/final.zip", tmp_path / "cached/final.zip")["largest_difference"] == 0.0


def test_the_fusion_is_the_geometric_mean_of_the_two_distances(tmp_path):
    ids = ["a", "b", "c"]
    v_helm, v_deep = np.array([-2.0, 0.0, 3.0]), np.array([-0.9, 0.0, 0.5])
    write_files(tmp_path / "h.zip", {"t/x.txt": (ids, v_helm)})
    write_files(tmp_path / "d.zip", {"t/x.txt": (ids, v_deep)})
    fuse_heads(tmp_path / "h.zip", tmp_path / "d.zip", tmp_path / "f.zip")
    got = read_archive(tmp_path / "f.zip")["t/x.txt"][1]
    want = np.sqrt(1.0 / (1.0 + np.exp(-v_helm)) * (1.0 + v_deep))
    assert np.allclose(got, want, atol=1e-6)
    fuse_fused(tmp_path / "f.zip", tmp_path / "f.zip", tmp_path / "ff.zip")
    assert np.allclose(read_archive(tmp_path / "ff.zip")["t/x.txt"][1], got, atol=1e-6)
    write_files(tmp_path / "other.zip", {"t/x.txt": (["a", "b", "z"], v_deep)})
    with pytest.raises(ValueError, match="pair ids"):
        fuse_heads(tmp_path / "h.zip", tmp_path / "other.zip", tmp_path / "bad.zip")
