import json

import numpy as np
import pytest
import torch
from synthetic import build_dataset, write_external_set

from voxvisage.__main__ import main
from voxvisage.experts import FACE_EXPERTS, VOICE_EXPERTS
from voxvisage.external import build_pool
from voxvisage.metrics import equal_error_rate
from voxvisage.sampler import BalancedBatchSampler
from voxvisage.submission import read_archive
from voxvisage.tracks import load_tracks

SETS = "vox2dev,voxblink2,voxblink2b"


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    data = build_dataset(root, n_speakers=16, rows=5, n_trials=40, seed=2)
    for name in SETS.split(","):
        write_external_set(root, data, name, n_speakers=20)
    return root, data


def test_equal_error_rate():
    assert equal_error_rate([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert equal_error_rate([1, 0, 1, 0], [0.9, 0.8, 0.2, 0.1]) == 50.0
    with pytest.raises(ValueError):
        equal_error_rate([1, 1], [0.3, 0.4])


def test_balanced_batches_hold_p_classes_of_k_rows_and_repeat_with_the_seed():
    labels = [i // 10 for i in range(200)]
    batches = list(BalancedBatchSampler(labels, 5, 4, seed=3))
    assert len(batches) == 10 and all(len(b) == 20 for b in batches)
    assert all(len({labels[i] for i in b}) == 5 for b in batches)
    assert batches == list(BalancedBatchSampler(labels, 5, 4, seed=3))


def test_the_pool_keeps_gendered_speakers_and_holds_out_validation_speakers(repo):
    root, data = repo
    pool = build_pool(root / "data", data["cache"], SETS.split(","), FACE_EXPERTS, VOICE_EXPERTS, "voxblink2")
    assert len(pool.class_female) + 10 == 54  # 60 speakers, 6 of unknown gender, a fifth of the rest held out
    assert pool.faces.shape[1] == sum(pool.blocks_f) and pool.voices.shape[1] == sum(pool.blocks_v)
    assert np.allclose(np.linalg.norm(pool.faces[:, : pool.blocks_f[0]], axis=1), 1.0, atol=1e-5)
    held_out = set(range(len(pool.faces))) - set(pool.train_rows.tolist())
    for face_rows, voice_rows, labels in pool.validation.values():
        assert set(face_rows) | set(voice_rows) <= held_out
        assert labels.tolist() == [1, 0] * (len(labels) // 2)


def test_both_heads_train_save_and_score(repo, tmp_path):
    root, data = repo
    common = ["--cache", str(root / "data/cache"), "--seeds", "42,43", "--threads", "1"]
    stage1 = ["--data", str(root / "data"), "--sets", SETS, "--one-group", "voxblink2"]
    stage2 = ["--raw", str(root / "data/raw")]
    assert main(["pretrain-helm", *common, *stage1, "--epochs", "2,2", "--out", str(tmp_path / "s1h")]) == 0
    assert main(["pretrain-deep", *common, *stage1, "--epochs", "3", "--out", str(tmp_path / "s1d")]) == 0
    models = tmp_path / "models"
    assert (
        main(
            [
                "finetune-helm",
                *common,
                *stage2,
                "--stage1",
                str(tmp_path / "s1h"),
                "--epochs",
                "2",
                "--out",
                str(models / "helm" / "h"),
            ]
        )
        == 0
    )
    assert (
        main(
            ["finetune-deep", *common, *stage2, "--stage1", str(tmp_path / "s1d"), "--out", str(models / "deep" / "d")]
        )
        == 0
    )
    info = json.loads((tmp_path / "s1h" / "pretraining.json").read_text())
    assert set(info) == {"42", "43"} and all(1 <= v["best_epoch"] <= 4 for v in info.values())
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"name": "one", "pools": [{"name": "pool", "helm": "h", "deep": "d"}]}))
    assert (
        main(
            [
                "system",
                "--config",
                str(config),
                "--models",
                str(models),
                "--tracks",
                str(root / "data/raw/eval_set"),
                "--cache",
                str(root / "data/cache"),
                "--out",
                str(tmp_path / "out"),
                "--threads",
                "1",
            ]
        )
        == 0
    )
    files = read_archive(tmp_path / "out" / "one.zip")
    tracks = load_tracks(root / "data/raw/eval_set")
    eers = []
    for key, track in tracks.items():  # the synthetic faces and voices share a signal, so trained heads beat chance
        _, distances = files[track.score_file]
        eers.append(equal_error_rate(data["eval_labels"][key], -distances))
    assert np.mean(eers) < 40.0


def test_training_on_one_thread_repeats_exactly(repo, tmp_path):
    root, _ = repo
    args = [
        "--cache",
        str(root / "data/cache"),
        "--seeds",
        "42",
        "--threads",
        "1",
        "--data",
        str(root / "data"),
        "--sets",
        SETS,
        "--one-group",
        "voxblink2",
        "--epochs",
        "1,1",
    ]
    main(["pretrain-helm", *args, "--out", str(tmp_path / "a")])
    main(["pretrain-helm", *args, "--out", str(tmp_path / "b")])
    a = torch.load(tmp_path / "a" / "seed42.pt", weights_only=True)
    b = torch.load(tmp_path / "b" / "seed42.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
