"""A tiny synthetic dataset in the challenge's layout, for tests.

Nothing here is real data: speakers are random points, and each expert's "feature" of a clip is its speaker's point
seen through a random projection, plus noise. Faces and voices of one speaker therefore share a signal that a head
can learn, which is all the tests need.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from voxvisage.cache import FeatureCache
from voxvisage.experts import FACE_EXPERTS, OFFICIAL_FEATURES, REPRODUCED_BY, VOICE_EXPERTS
from voxvisage.tracks import _TRACKS

TRAIN_SPLIT = "train_English"
# Small widths keep the tests fast; face_biometrics keeps its real width of 32.
DIMS = {
    "clip_face": 16,
    "face_biometrics": 32,
    "vggface": 12,
    "ecapa": 8,
    "resnet_tdnn": 10,
    "wavlm": 14,
    "redimnet2": 9,
    "ecapa2": 11,
}
LATENT = 6


class Synthesizer:
    """Draws expert features of clips from their speakers' latent points."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.proj = {m: self.rng.standard_normal((LATENT, d)) for m, d in DIMS.items()}
        self.scale = {m: 1.0 for m in DIMS}
        # hand-crafted measurements have mixed units: give each column its own scale and offset
        self.bio_scale = self.rng.uniform(0.1, 20.0, DIMS["face_biometrics"])
        self.bio_shift = self.rng.uniform(-5.0, 5.0, DIMS["face_biometrics"])

    def features(self, expert: str, latents: np.ndarray, noise: float = 0.5) -> np.ndarray:
        x = latents @ self.proj[expert] + noise * self.rng.standard_normal((len(latents), DIMS[expert]))
        if expert == "face_biometrics":
            x = x * self.bio_scale + self.bio_shift
        return x.astype(np.float32)


def _speaker(i: int) -> str:
    return f"id{i:03d}"


def write_training_set(raw: Path, cache: FeatureCache, synth: Synthesizer, n_speakers: int, rows: int) -> list[str]:
    """The official training layout: the pair list, the speakers' genders, the organizers' CSVs, and caches."""
    train_dir = raw / "train_set" / "train_set"
    train_dir.mkdir(parents=True)
    lines, classes, ids = [], [], []
    for i in range(n_speakers):
        for r in range(rows):
            pid = f"p{i:03d}_{r}"
            lines.append(f"{pid} 1 voices/{_speaker(i)}/{r}.wav faces/{_speaker(i)}/{r}.jpg {_speaker(i)} {i}")
            classes.append(i)
            ids.append(pid)
    (train_dir / "train_English.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta_dir = raw / "FLAG_Grand_Challenge_2027_15_09_2027"
    meta_dir.mkdir()
    meta = [f"{_speaker(i)},{'f' if i % 2 == 0 else 'm'}" for i in range(n_speakers)]
    (meta_dir / "meta_file_train_set.csv").write_text("\n".join(meta) + "\n", encoding="utf-8")
    centres = synth.rng.standard_normal((n_speakers, LATENT))
    latents = centres[np.asarray(classes)]
    for expert in FACE_EXPERTS + VOICE_EXPERTS:
        modality = "face" if expert in FACE_EXPERTS else "voice"
        feats = synth.features(expert, latents)
        if expert in OFFICIAL_FEATURES:
            folder = raw / "train_set" / "features" / f"{modality}s"
            folder.mkdir(parents=True, exist_ok=True)
            np.savetxt(folder / f"train_English_{modality}s.csv", np.column_stack([feats, classes]), delimiter=",")
        else:
            cache.save(modality, expert, TRAIN_SPLIT, feats, ids)
    return ids


def write_track_set(
    root: Path, cache: FeatureCache, synth: Synthesizer, prefix: str, n_trials: int, with_csv: bool = True
) -> dict[str, np.ndarray]:
    """One track set (four tracks) under ``root``; returns each track's labels (1: same person)."""
    labels: dict[str, np.ndarray] = {}
    for key, condition, title, language, _ in _TRACKS:
        folder = root / condition
        (folder / "features").mkdir(parents=True, exist_ok=True)
        ids = [f"{prefix}_{condition}_{language}_{i}" for i in range(n_trials)]
        lines = [f"{pid} {title}_test/voices/{i:05d}.wav {title}_test/faces/{i:05d}.jpg" for i, pid in enumerate(ids)]
        (folder / f"{title}_test.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        same = synth.rng.integers(0, 2, n_trials)
        face_latent = synth.rng.standard_normal((n_trials, LATENT))
        voice_latent = np.where(same[:, None] == 1, face_latent, synth.rng.standard_normal((n_trials, LATENT)))
        labels[key] = same
        split = f"{prefix}_{condition}_{language}"
        for expert in FACE_EXPERTS + VOICE_EXPERTS:
            modality = "face" if expert in FACE_EXPERTS else "voice"
            feats = synth.features(expert, face_latent if modality == "face" else voice_latent)
            if expert in OFFICIAL_FEATURES:
                if with_csv:
                    np.savetxt(folder / "features" / f"{title}_test_{modality}s.csv", feats, delimiter=",")
                cache.save(modality, REPRODUCED_BY[expert], split, feats, ids)
            else:
                cache.save(modality, expert, split, feats, ids)
    return labels


def build_dataset(root: Path, n_speakers: int = 16, rows: int = 6, n_trials: int = 12, seed: int = 0) -> dict:
    """``root/data/raw`` (training set, dev set, eval set) and ``root/data/cache``; returns the pieces by name."""
    raw = root / "data" / "raw"
    cache = FeatureCache(root / "data" / "cache")
    synth = Synthesizer(seed)
    train_ids = write_training_set(raw, cache, synth, n_speakers, rows)
    dev_labels = write_track_set(raw / "dev_set", cache, synth, "dev", n_trials)
    eval_labels = write_track_set(raw / "eval_set", cache, synth, "eval", n_trials)
    return {
        "raw": raw,
        "cache": cache,
        "synth": synth,
        "train_ids": train_ids,
        "dev_labels": dev_labels,
        "eval_labels": eval_labels,
    }


def write_random_heads(root: Path, data: dict, tag: str, seeds: list[int], n_classes: int) -> tuple[str, str]:
    """A HELM and a deep saved head with random (untrained) weights under ``root/models``; returns their names."""
    import json

    import torch

    from voxvisage import features as ft
    from voxvisage.deep import LinearFOP
    from voxvisage.experts import BIOMETRICS
    from voxvisage.helm import HelmModel
    from voxvisage.tracks import read_feature_csv

    faces, voices, cache, raw = list(FACE_EXPERTS), list(VOICE_EXPERTS), data["cache"], data["raw"]
    f_raw = {"vggface": read_feature_csv(raw / "train_set/features/faces/train_English_faces.csv", True)[0]}
    v_raw = {"ecapa": read_feature_csv(raw / "train_set/features/voices/train_English_voices.csv", True)[0]}
    f_raw.update({m: cache.load("face", m, TRAIN_SPLIT)[0] for m in faces if m not in f_raw})
    v_raw.update({m: cache.load("voice", m, TRAIN_SPLIT)[0] for m in voices if m not in v_raw})
    std = {**ft.fit_standardization(faces, f_raw), **ft.fit_standardization(voices, v_raw)}
    f_unit, v_unit = ft.unit_blocks(faces, f_raw, std), ft.unit_blocks(voices, v_raw, std)
    centring = {**ft.fit_centring("face", f_unit), **ft.fit_centring("voice", v_unit)}
    blocks_f, blocks_v = [DIMS[m] for m in faces], [DIMS[m] for m in voices]
    helm_dir = root / "models" / "helm" / f"helm_{tag}"
    deep_dir = root / "models" / "deep" / f"deep_{tag}"
    helm_dir.mkdir(parents=True)
    deep_dir.mkdir(parents=True)
    for seed in seeds:
        torch.manual_seed(seed + 31 * len(tag))
        model = HelmModel(blocks_f, blocks_v, n_classes, bio_index=faces.index(BIOMETRICS))
        torch.save(model.state_dict(), helm_dir / f"seed{seed}.pt")
        np.savez(deep_dir / f"seed{seed}.npz", **LinearFOP.fresh(sum(blocks_f), sum(blocks_v), seed).export())
    common = {"face_models": faces, "voice_models": voices, "feature_standardization": ft.standardization_to_json(std)}
    settings = {"ensemble_seeds": seeds, "centring": {"file": "centring.npz"}}
    for folder, extra in (
        (helm_dir, {"hyperbolic": False, "n_classes": n_classes, "blocks_f": blocks_f, "blocks_v": blocks_v}),
        (deep_dir, {"arch": "LinearFOP", "face_dim": sum(blocks_f), "voice_dim": sum(blocks_v)}),
    ):
        ft.save_centring(folder / "centring.npz", centring)
        summary = {**common, "candidate": folder.name, **extra, "settings": settings}
        (folder / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return helm_dir.name, deep_dir.name


def write_external_set(
    root: Path, data: dict, name: str, n_speakers: int = 40, videos: int = 2, clips: int = 2, unknown_every: int = 9
) -> None:
    """One external set under ``root/data/external/<name>`` with its ``ext_<name>`` caches.

    Every speaker has ``videos`` x ``clips`` clips. Every ``unknown_every``-th speaker has gender 'u'.
    """
    import json

    cache, synth = data["cache"], data["synth"]
    folder = root / "data" / "external" / name
    folder.mkdir(parents=True)
    ids, lines, marks, speaker_of = [], [], [], []
    for i in range(n_speakers):
        speaker = f"{name}_id{i:05d}"
        marks.append(f"{speaker},{'u' if i % unknown_every == unknown_every - 1 else 'mf'[i % 2]}")
        for v in range(videos):
            for c in range(clips):
                pid = f"{speaker}-vid{v}x{i}_{c:05d}"
                ids.append(pid)
                speaker_of.append(i)
                lines.append(f"{pid} 1 voices/{pid}.wav faces/{pid}.jpg {speaker} {i}")
    (folder / "pairs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "speakers.csv").write_text("\n".join(marks) + "\n", encoding="utf-8")
    manifest = {"language_filtered": True, "identity_check": {"dropped_speakers": []}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    centres = synth.rng.standard_normal((n_speakers, LATENT))
    latents = centres[np.asarray(speaker_of)]
    for expert in FACE_EXPERTS + VOICE_EXPERTS:
        modality = "face" if expert in FACE_EXPERTS else "voice"
        cache.save(modality, REPRODUCED_BY.get(expert, expert), f"ext_{name}", synth.features(expert, latents), ids)
