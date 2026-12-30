"""Extraction: reading media, each extractor's rules around its network, and the runner.

No weights are used. Where an extractor's network is needed, a small stand-in takes its place.
"""

import hashlib
import json
import types

import numpy as np
import pytest
import torch

from voxvisage.cache import FeatureCache
from voxvisage.experts import EXTRACTION_VERSIONS
from voxvisage.extract import EXTRACTORS, make_encoder
from voxvisage.extract.base import Encoder
from voxvisage.extract.runner import encode_files, external_list, extract_list, read_media_list, track_lists
from voxvisage.weights import check_weights

sf = pytest.importorskip("soundfile")
Image = pytest.importorskip("PIL.Image")


def _wav(path, seconds, rate=16000, channels=1, seed=0):
    rng = np.random.default_rng(seed)
    data = 0.2 * rng.standard_normal((int(round(seconds * rate)), channels)).astype(np.float32)
    sf.write(path, data[:, 0] if channels == 1 else data, rate, subtype="FLOAT")
    return data


class Lengths(torch.nn.Module):
    """A stand-in network: (n, samples) -> (n, dim) rows that tell the input's length and its first sample."""

    def __init__(self, dim):
        super().__init__()
        self.dim, self.seen = dim, []

    def forward(self, x):
        self.seen.append(tuple(x.shape))
        out = torch.zeros(x.shape[0], self.dim)
        out[:, 0], out[:, 1] = float(x.shape[1]), x[:, 0] + 1.0
        return out


# ------------------------------------------------------------------------------------------------------- media
def test_audio_is_read_as_mono_16k(tmp_path):
    from voxvisage.extract.media import load_audio, repeat_to

    mono = _wav(tmp_path / "a.wav", 0.5)
    assert np.array_equal(load_audio(tmp_path / "a.wav"), mono[:, 0])
    stereo = _wav(tmp_path / "b.wav", 0.5, channels=2)
    assert np.array_equal(load_audio(tmp_path / "b.wav"), stereo.mean(axis=1))
    _wav(tmp_path / "c.wav", 0.5, rate=8000)
    resampled = load_audio(tmp_path / "c.wav")
    assert resampled.dtype == np.float32 and len(resampled) == 8000
    assert np.array_equal(repeat_to(np.arange(3.0), 8), [0, 1, 2, 0, 1, 2, 0, 1])
    assert len(repeat_to(np.arange(9.0), 8)) == 9


def test_redimnet2_windows():
    from voxvisage.extract.redimnet2 import MIN_SAMPLES, WINDOW_SAMPLES, windows

    def lengths(n):
        return [len(w) for w in windows(np.zeros(n, dtype=np.float32))]

    assert lengths(WINDOW_SAMPLES) == [WINDOW_SAMPLES]
    assert lengths(WINDOW_SAMPLES + MIN_SAMPLES - 1) == [WINDOW_SAMPLES + MIN_SAMPLES - 1]  # a short tail joins
    assert lengths(WINDOW_SAMPLES + MIN_SAMPLES) == [WINDOW_SAMPLES, MIN_SAMPLES]
    assert lengths(2 * WINDOW_SAMPLES + 5) == [WINDOW_SAMPLES, WINDOW_SAMPLES + 5]


# -------------------------------------------------------------------------------------------------- extractors
def test_every_extractor_is_registered_with_a_version():
    assert set(EXTRACTORS) == set(EXTRACTION_VERSIONS)
    for name in EXTRACTORS:
        encoder = make_encoder(name)
        assert encoder.name == name and encoder.modality in ("face", "voice") and encoder.batch_size > 0


def test_ecapa2_cuts_at_ten_seconds_and_repeats_short_clips(tmp_path):
    for name, seconds in (("long", 11.0), ("short", 0.2), ("plain", 2.0)):
        _wav(tmp_path / f"{name}.wav", seconds)
    encoder = make_encoder("ecapa2")
    encoder.model = Lengths(192)
    rows = encoder.encode([tmp_path / "long.wav", tmp_path / "short.wav", tmp_path / "plain.wav"])
    assert encoder.model.seen == [(1, 160000), (1, 8000), (1, 32000)]  # every clip alone
    assert rows.shape == (3, 192) and np.allclose(np.linalg.norm(rows, axis=1), 1.0)


def test_resnet_tdnn_batches_only_clips_of_equal_length(tmp_path):
    for name, seconds in (("a", 6.0), ("b", 7.5), ("c", 2.0)):
        _wav(tmp_path / f"{name}.wav", seconds)
    net = Lengths(256)
    encoder = make_encoder("resnet_tdnn")
    encoder.model = types.SimpleNamespace(encode_batch=lambda x, wav_lens=None: net(x)[:, None, :])
    encoder.encode([tmp_path / "a.wav", tmp_path / "b.wav"])  # both cut to five seconds: one batch
    encoder.encode([tmp_path / "a.wav", tmp_path / "c.wav"])  # unequal: each alone
    encoder.encode([tmp_path / "a.wav"])
    assert net.seen == [(2, 80000), (1, 80000), (1, 32000), (1, 80000)]


def test_redimnet2_averages_the_windows_unit_embeddings(tmp_path):
    _wav(tmp_path / "long.wav", 41.0)
    encoder = make_encoder("redimnet2")
    encoder.model = Lengths(192)
    row = encoder.encode([tmp_path / "long.wav"])
    assert encoder.model.seen == [(1, 320000), (1, 320000), (1, 16000)]
    assert row.shape == (1, 192) and np.isclose(np.linalg.norm(row), 1.0)


def test_vggface_crop_and_face_measurements(tmp_path):
    from voxvisage.extract.face_biometrics import FEATURES, geometry, measure, skin_mask
    from voxvisage.extract.landmarks import context_id, primary_face
    from voxvisage.extract.vggface_dag import crop_224

    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (180, 200, 3), dtype=np.uint8)).save(tmp_path / "face.png")
    crop = crop_224(tmp_path / "face.png")
    assert crop.shape == (224, 224, 3) and crop.dtype == np.float32 and 0 <= crop.min() and crop.max() <= 255

    landmarks = rng.uniform(40, 180, (68, 3))
    rgb = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    row = measure(rgb, landmarks)
    assert row.shape == (len(FEATURES),) == (32,) and row.dtype == np.float32 and np.isfinite(row).all()
    assert np.allclose(geometry(landmarks), geometry(2.0 * landmarks))  # ratios and angles do not depend on scale
    assert skin_mask((224, 224), np.full((68, 3), 100.0)).sum() == 25  # no cheek area: a patch at the face's centre

    boxes = [{"bbox": [0, 0, 10, 10]}, {"bbox": [60, 60, 160, 160]}, {"bbox": [150, 150, 220, 220]}]
    assert primary_face(boxes, (224, 224, 3)) is boxes[1]
    assert primary_face([], (224, 224, 3)) is None
    assert [context_id(d) for d in ("cpu", "cuda", "cuda:1")] == [-1, 0, 1]


# ------------------------------------------------------------------------------------------------------ runner
class ByName(Encoder):
    """A stand-in extractor: a file's row is a hash of its name. It records the batches it is given."""

    name, modality, dim, batch_size = "ecapa2", "voice", 4, 4

    def __init__(self, fail_at=None):
        super().__init__()
        self.batches, self.fail_at = [], fail_at

    @staticmethod
    def row(path):
        return np.frombuffer(hashlib.sha256(path.name.encode()).digest()[:16], dtype=np.float32)

    def encode(self, paths):
        if self.fail_at is not None and len(self.batches) == self.fail_at:
            raise RuntimeError("interrupted")
        self.batches.append([p.name for p in paths])
        return np.stack([self.row(p) for p in paths])


def _list(folder, rows, columns=3):
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (voice, face) in enumerate(rows):
        for name in (voice, face):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"x")
        lines.append(f"t{i} {voice} {face}" if columns == 3 else f"t{i} 1 {voice} {face} spk{i % 2} {i % 2}")
    (folder / "list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder / "list.txt"


def test_a_shared_file_is_encoded_once_and_rows_follow_the_list(tmp_path):
    voices = ["v/a.wav", "v/b.wav", "v/a.wav", "v/c.wav", "v/d.wav", "v/e.wav", "v/b.wav", "v/f.wav"]
    list_path = _list(tmp_path / "set", [(v, f"f/{i}.jpg") for i, v in enumerate(voices)])
    cache, encoder = FeatureCache(tmp_path / "cache"), ByName()
    assert extract_list(encoder, "demo", list_path, cache, log=lambda _: None) is True
    assert encoder.batches == [["a.wav", "b.wav", "c.wav", "d.wav"], ["e.wav", "f.wav"]]
    features, ids, manifest = cache.load("voice", "ecapa2", "demo")
    assert ids == [f"t{i}" for i in range(8)]
    assert np.array_equal(features, np.stack([ByName.row(tmp_path / v) for v in voices]))
    assert manifest["extra"]["num_files"] == 6 and manifest["extra"]["extraction_version"] == 2
    assert extract_list(encoder, "demo", list_path, cache, log=lambda _: None) is False  # a current cache exists
    assert extract_list(encoder, "demo", list_path, cache, force=True, log=lambda _: None) is True


def test_an_interrupted_run_continues_with_the_same_batches(tmp_path):
    files = [tmp_path / f"{i:03d}.wav" for i in range(103)]
    whole = encode_files(ByName(), files, None, log=lambda _: None)
    unfinished = tmp_path / "partial.npz"
    with pytest.raises(RuntimeError):
        encode_files(ByName(fail_at=23), files, unfinished, log=lambda _: None)
    resumed = ByName()
    rows = encode_files(resumed, files, unfinished, log=lambda _: None)
    assert np.array_equal(rows, whole)
    assert resumed.batches[0][0] == "084.wav" and len(resumed.batches) == 5  # after the 21 batches that were saved
    other = [*files[:50], *files[51:]]  # another list: the unfinished run is not its own
    again = ByName()
    encode_files(again, other, unfinished, log=lambda _: None)
    assert again.batches[0][0] == "000.wav"


def test_lists_and_their_splits(tmp_path):
    list_path = _list(tmp_path / "set", [("v/a.wav", "f/a.jpg"), ("v/b.wav", "f/b.jpg")], columns=6)
    ids, voices, faces = read_media_list(list_path)
    assert ids == ["t0", "t1"] and voices[1] == tmp_path / "set/v/b.wav" and faces[0] == tmp_path / "set/f/a.jpg"
    for bad in (
        "t0 ../v/a.wav f/a.jpg",
        "t0 v/a.wav /etc/passwd",
        "t0 v/a.wav",
        "t0 v/a.wav f/a.jpg\nt0 v/a.wav f/a.jpg",
    ):
        (tmp_path / "bad.txt").write_text(bad + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            read_media_list(tmp_path / "bad.txt")
    assert [s for s, _ in track_lists("root", "eval")] == [
        "eval_gender_english", "eval_gender_bengali", "eval_no_gender_english", "eval_no_gender_bengali",
    ]  # fmt: skip
    assert external_list("data", "voxblink2b")[0] == "ext_voxblink2b"
    with pytest.raises(ValueError):
        external_list("data", "../x")


def test_weights_are_checked_against_their_record(tmp_path):
    hub, packs = tmp_path / "hub", tmp_path / "packs"
    snapshot = hub / "models--org--model" / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (hub / "models--org--model" / "refs").mkdir()
    (hub / "models--org--model" / "refs" / "main").write_text("rev1\n")
    (snapshot / "model.bin").write_bytes(b"weights")
    (packs / "pack").mkdir(parents=True)
    (packs / "pack" / "net.onnx").write_bytes(b"network")
    digest = {name: hashlib.sha256(data).hexdigest() for name, data in (("m", b"weights"), ("n", b"network"))}
    record = tmp_path / "record.txt"
    record.write_text(
        f"# a comment\n{digest['m']}  7  org/model@rev1/model.bin\n{digest['n']}  7  pack/net.onnx\n"
        f"{digest['n']}  7  pack/absent.onnx\n{digest['m']}  7  org/model@rev2/model.bin\n",
        encoding="utf-8",
    )
    matching, problems = check_weights(record, hub, packs)
    assert matching == 2 and [p.split()[0] for p in problems] == ["MISSING", "DIFFERS"]
    (snapshot / "model.bin").write_bytes(b"changed")
    assert check_weights(record, hub, packs)[0] == 1
    assert json.dumps(problems)  # plain strings
