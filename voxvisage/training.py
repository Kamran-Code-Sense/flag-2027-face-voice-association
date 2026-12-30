"""Training the two heads.

Stage 1 pretrains a head on an external pool (external.py) and keeps, per seed, the epoch with the best validation
score on the pool's held-out speakers. Stage 2 fine-tunes each seed's stage-1 model on the challenge's training
speakers for a fixed number of epochs and saves the seed ensemble as a head folder (heads.py).

Every seed is trained from `seed_everything(seed)`, so a seed's model depends only on the seed, the data and the
settings.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import features as ft
from .cache import FeatureCache
from .challenge import contiguous_labels, load_training_set, training_raw_features
from .deep import LinearFOP, supervised_infonce
from .experts import BIOMETRICS
from .external import Pool
from .helm import HelmModel
from .metrics import equal_error_rate, selection_score
from .sampler import BalancedBatchSampler

# The HELM head's optimiser and batches.
HELM_LR, HELM_WEIGHT_DECAY, STAGE2_ALIGNER_LR, HELM_BATCH = 1e-4, 0.01, 0.1, 128
# The deep head's optimiser and batches.
DEEP_STAGE1_LR, DEEP_WEIGHT_DECAY, DEEP_TEMPERATURE, DEEP_P, DEEP_K = 1e-3, 1e-4, 0.1, 14, 8


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def seed_list(text: str) -> list[int]:
    """'42-56' or '42,43,44' as a list of seeds."""
    if "-" in text:
        a, b = (int(x) for x in text.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in text.split(",")]


# ------------------------------------------------------------------------------------------------------- HELM
@dataclass
class HelmData:
    """Training rows in the form the trainer reads: head inputs, class labels and genders, all on the device."""

    faces: torch.Tensor
    voices: torch.Tensor
    labels: torch.Tensor
    genders: torch.Tensor  # each row's gender (1: female)
    class_gender: torch.Tensor  # each class's gender
    n_classes: int
    blocks_f: list[int]
    blocks_v: list[int]
    bio_index: int

    @classmethod
    def build(cls, faces, voices, labels, class_female, blocks_f, blocks_v, bio_index, device) -> HelmData:
        class_gender = torch.as_tensor([int(x) for x in class_female], device=device)
        y = torch.as_tensor(np.asarray(labels), dtype=torch.long, device=device)
        return cls(
            torch.as_tensor(faces, device=device),
            torch.as_tensor(voices, device=device),
            y,
            class_gender[y],
            class_gender,
            len(class_female),
            list(blocks_f),
            list(blocks_v),
            bio_index,
        )


class HelmTrainer:
    """Two-stage training of the HELM head with AdamW, on shuffled batches that hold every row once an epoch."""

    def __init__(self, data: HelmData, device: torch.device, hyperbolic: bool = False):
        self.data, self.device = data, device
        self.model = HelmModel(
            data.blocks_f, data.blocks_v, data.n_classes, data.bio_index, hyperbolic=hyperbolic, experts=3
        ).to(device)
        groups = [{"params": self.model.aligner_parameters()}, {"params": self.model.associator_parameters()}]
        options: dict = {"lr": HELM_LR, "weight_decay": HELM_WEIGHT_DECAY}
        if device.type == "cuda":
            options["fused"] = True
        self.optimizer = torch.optim.AdamW(groups, **options)
        self.order = np.random.default_rng(random.randrange(2**31))
        self.stage = 1

    def set_stage(self, stage: int) -> None:
        self.stage = stage
        if stage == 2:
            self.optimizer.param_groups[0]["lr"] = HELM_LR * STAGE2_ALIGNER_LR

    def batches(self):
        perm = torch.as_tensor(self.order.permutation(len(self.data.labels)), device=self.device)
        for start in range(0, len(perm), HELM_BATCH):
            yield perm[start : start + HELM_BATCH]

    def loss(self, rows: torch.Tensor) -> torch.Tensor:
        d = self.data
        args = (d.faces[rows], d.voices[rows], d.labels[rows], d.genders[rows], d.class_gender)
        if self.stage == 1:
            return self.model.stage1_loss(*args)[0]
        return self.model.stage2_loss(*args)

    def epoch(self) -> float:
        """One pass over the rows; the mean loss, or NaN as soon as a loss is not finite."""
        self.model.train()
        total, n = 0.0, 0
        for rows in self.batches():
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss(rows)
            if not bool(torch.isfinite(loss)):
                return float("nan")
            loss.backward()
            self.optimizer.step()
            total += float(loss.detach())
            n += 1
        return total / max(1, n)


def _validation_score(distances: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray], metric: str) -> float:
    if not all(np.isfinite(d).all() for d in distances.values()):
        return 100.0
    return selection_score(
        {k: equal_error_rate(labels[k], -np.asarray(d, dtype=np.float64)) for k, d in distances.items()}, metric
    )


def pretrain_helm(
    pool: Pool,
    seeds: Sequence[int],
    out_dir: str | Path,
    bio_index: int,
    stage_epochs: tuple[int, int] = (10, 10),
    device: str | torch.device = "cpu",
    metric: str = "mean",
    hyperbolic: bool = False,
) -> dict:
    """Stage 1 of the HELM head: both of its stages on the pool; per seed, the best validation epoch's model.

    Writes ``seed<s>.pt`` and ``pretraining.json`` to ``out_dir``. A seed already recorded there is not trained again.
    """
    device, out_dir = torch.device(device), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info_path = out_dir / "pretraining.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    rows = pool.train_rows
    data = HelmData.build(
        pool.faces[rows],
        pool.voices[rows],
        pool.labels,
        pool.class_female,
        pool.blocks_f,
        pool.blocks_v,
        bio_index,
        device,
    )
    val = {
        k: (torch.as_tensor(pool.faces[fr], device=device), torch.as_tensor(pool.voices[vr], device=device))
        for k, (fr, vr, _) in pool.validation.items()
    }
    val_labels = {k: lab for k, (_, _, lab) in pool.validation.items()}
    first, second = stage_epochs
    for seed in seeds:
        path = out_dir / f"seed{seed}.pt"
        if str(seed) in info and path.exists():
            continue
        t0 = time.time()
        seed_everything(seed)
        trainer = HelmTrainer(data, device, hyperbolic)
        curve, best, best_state, best_epoch = [], None, None, 0
        for epoch in range(1, first + second + 1):
            if epoch == first + 1:
                trainer.set_stage(2)
            if not math.isfinite(trainer.epoch()):
                break
            model = trainer.model
            model.eval()
            with torch.no_grad():
                d = {
                    k: (-model.score_pairs(f, v, trainer.stage)).cpu().numpy().astype(np.float64)
                    for k, (f, v) in val.items()
                }
            score = _validation_score(d, val_labels, metric)
            curve.append(score)
            if best is None or score < best:
                best, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if best_state is None:
            raise RuntimeError(f"stage 1 diverged at once for seed {seed}")
        torch.save(best_state, path)
        info[str(seed)] = {"curve": curve, "best_epoch": best_epoch, "best": best, "seconds": round(time.time() - t0)}
        info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(f"[helm] stage 1 seed {seed}: epoch {best_epoch} of {first + second}, validation {best:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    return info


def finetune_helm_seed(data: HelmData, start: Mapping[str, torch.Tensor], seed: int, lr: float, epochs: int,
                       device: torch.device, hyperbolic: bool = False) -> HelmModel:  # fmt: skip
    """Stage 2 for one seed: the stage-1 model with fresh speaker prototypes, trained with the head's stage 2 (the
    aligner at a tenth of the rate) for ``epochs`` epochs at ``lr``."""
    seed_everything(seed)
    trainer = HelmTrainer(data, device, hyperbolic)
    missing, unexpected = trainer.model.load_state_dict(
        {k: v for k, v in start.items() if k != "prototypes"}, strict=False
    )
    if unexpected or missing != ["prototypes"]:
        raise ValueError(f"the stage-1 model does not fit: missing {missing}, unexpected {unexpected}")
    trainer.set_stage(2)
    trainer.optimizer.param_groups[0]["lr"] = lr * STAGE2_ALIGNER_LR
    trainer.optimizer.param_groups[1]["lr"] = lr
    for epoch in range(1, epochs + 1):
        if not math.isfinite(trainer.epoch()):
            raise RuntimeError(f"seed {seed} diverged at epoch {epoch}")
    trainer.model.eval()
    return trainer.model


# ------------------------------------------------------------------------------------------------------- deep head
def train_deep(
    model: LinearFOP,
    faces: np.ndarray,
    voices: np.ndarray,
    labels: np.ndarray,
    validation: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None,
    epochs: int,
    lr: float,
    seed: int,
    device: str | torch.device = "cpu",
    metric: str = "mean",
    class_groups: Mapping | None = None,
) -> dict:
    """Train ``model`` in place with Adam and P x K batches under the symmetric InfoNCE loss.

    With ``validation`` (trial kind -> faces, voices, labels) the model ends with the parameters of the epoch that
    scored best on it; with None it trains for exactly ``epochs`` epochs.
    """
    torch.manual_seed(seed)
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=DEEP_WEIGHT_DECAY)
    sampler = BalancedBatchSampler(labels, DEEP_P, DEEP_K, seed=seed, class_groups=class_groups)
    f_t = torch.as_tensor(faces, dtype=torch.float32, device=device)
    v_t = torch.as_tensor(voices, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(labels, dtype=torch.long, device=device)
    val = {
        kind: (
            torch.as_tensor(f, dtype=torch.float32, device=device),
            torch.as_tensor(v, dtype=torch.float32, device=device),
            y,
        )
        for kind, (f, v, y) in (validation or {}).items()
    }
    best: dict = {"best_val_score": float("inf"), "best_epoch": 0}
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in sampler:
            idx = torch.as_tensor(batch, dtype=torch.long, device=device)
            loss = supervised_infonce(model.score_matrix(f_t[idx], v_t[idx]), y_t[idx], DEEP_TEMPERATURE)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if validation is None:
            continue
        model.eval()
        with torch.no_grad():
            eers = {kind: equal_error_rate(y, model.pair_scores(f, v).cpu().numpy()) for kind, (f, v, y) in val.items()}
        score = selection_score(eers, metric)
        if score < best["best_val_score"]:
            best = {"best_val_score": score, "best_epoch": epoch, "val_eers": eers, "params": model.export()}
    if validation is None:
        return {"best_epoch": epochs}
    model.load_params(best.pop("params"))
    return best


def pretrain_deep(
    pool: Pool,
    seeds: Sequence[int],
    out_dir: str | Path,
    epochs: int = 30,
    device: str | torch.device = "cpu",
    metric: str = "mean",
) -> dict:
    """Stage 1 of the deep head on the pool. Writes ``seed<s>.npz`` and ``pretraining.json`` to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info_path = out_dir / "pretraining.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    rows = pool.train_rows
    f_pre, v_pre = pool.faces[rows], pool.voices[rows]
    validation = {k: (pool.faces[fr], pool.voices[vr], lab) for k, (fr, vr, lab) in pool.validation.items()}
    for seed in seeds:
        path = out_dir / f"seed{seed}.npz"
        if str(seed) in info and path.exists():
            continue
        t0 = time.time()
        model = LinearFOP.fresh(f_pre.shape[1], v_pre.shape[1], seed)
        result = train_deep(model, f_pre, v_pre, pool.labels, validation, epochs, DEEP_STAGE1_LR, seed, device, metric)
        np.savez(path, **model.export())
        info[str(seed)] = {
            "best_epoch": result["best_epoch"],
            "best": result["best_val_score"],
            "val_eers": result.get("val_eers"),
            "face_dim": int(f_pre.shape[1]),
            "voice_dim": int(v_pre.shape[1]),
            "seconds": round(time.time() - t0),
        }
        info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(f"[deep] stage 1 seed {seed}: epoch {result['best_epoch']} of {epochs}, validation "
              f"{result['best_val_score']:.2f} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    return info


# --------------------------------------------------------------------------------------------- stage 2: the heads
@dataclass
class ChallengeFeatures:
    """The challenge's training rows as a head reads them, with the statistics that go into the saved head."""

    faces: np.ndarray
    voices: np.ndarray
    labels: np.ndarray
    class_female: list[bool]
    blocks_f: list[int]
    blocks_v: list[int]
    standardization: ft.Standardization
    centring: ft.Centring


def challenge_features(
    raw_root: str | Path, cache: FeatureCache, faces: Sequence[str], voices: Sequence[str]
) -> ChallengeFeatures:
    """Every training row processed with statistics fitted on all training rows (features.py, steps 1 to 4)."""
    training = load_training_set(raw_root)
    f_raw = training_raw_features(faces, "face", training, raw_root, cache)
    v_raw = training_raw_features(voices, "voice", training, raw_root, cache)
    std = {**ft.fit_standardization(faces, f_raw), **ft.fit_standardization(voices, v_raw)}
    f_unit, v_unit = ft.unit_blocks(faces, f_raw, std), ft.unit_blocks(voices, v_raw, std)
    centring = {**ft.fit_centring("face", f_unit), **ft.fit_centring("voice", v_unit)}
    f_blocks, v_blocks = ft.centre_blocks(f_unit, "face", centring), ft.centre_blocks(v_unit, "voice", centring)
    labels, classes = contiguous_labels(list(training.speakers), np.arange(len(training)))
    return ChallengeFeatures(
        ft.concat(f_blocks, faces),
        ft.concat(v_blocks, voices),
        labels,
        [training.genders[s] == "female" for s in classes],
        [int(f_blocks[m].shape[1]) for m in faces],
        [int(v_blocks[m].shape[1]) for m in voices],
        std,
        centring,
    )


def _write_head(folder: Path, summary: dict, data: ChallengeFeatures) -> None:
    ft.save_centring(folder / "centring.npz", data.centring)
    summary["settings"]["centring"] = {"file": "centring.npz"}
    summary["feature_standardization"] = ft.standardization_to_json(data.standardization)
    (folder / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finetune_helm(
    raw_root: str | Path,
    cache: FeatureCache,
    stage1_dir: str | Path,
    seeds: Sequence[int],
    folder: str | Path,
    faces: Sequence[str],
    voices: Sequence[str],
    lr: float = 1e-4,
    epochs: int = 7,
    device: str | torch.device = "cpu",
    hyperbolic: bool = False,
) -> Path:
    """Stage 2 of the HELM head for every seed, saved as a head folder."""
    device, folder, stage1_dir = torch.device(device), Path(folder), Path(stage1_dir)
    data = challenge_features(raw_root, cache, faces, voices)
    helm_data = HelmData.build(
        data.faces, data.voices, data.labels, data.class_female, data.blocks_f, data.blocks_v,
        list(faces).index(BIOMETRICS), device,
    )  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    sha = {}
    for seed in seeds:
        t0 = time.time()
        path = stage1_dir / f"seed{seed}.pt"
        start = torch.load(path, map_location=device, weights_only=True)
        model = finetune_helm_seed(helm_data, start, seed, lr, epochs, device, hyperbolic)
        torch.save(model.state_dict(), folder / f"seed{seed}.pt")
        sha[str(seed)] = _sha256(path)
        print(f"[helm] stage 2 seed {seed}: {epochs} epochs at lr {lr:g} ({time.time() - t0:.0f}s)", flush=True)
    summary = {
        "candidate": folder.name, "hyperbolic": hyperbolic, "face_models": list(faces), "voice_models": list(voices),
        "n_classes": len(data.class_female), "blocks_f": data.blocks_f, "blocks_v": data.blocks_v,
        "settings": {"ensemble_seeds": list(seeds), "lr": lr, "epochs": epochs,
                     "stage1": {"dir": stage1_dir.name, "sha256": sha}},
        "device": str(device),
    }  # fmt: skip
    _write_head(folder, summary, data)
    return folder


def finetune_deep(
    raw_root: str | Path,
    cache: FeatureCache,
    stage1_dir: str | Path,
    seeds: Sequence[int],
    folder: str | Path,
    faces: Sequence[str],
    voices: Sequence[str],
    lr: float = 1e-4,
    epochs: int = 1,
    metric: str = "mean",
) -> Path:
    """Stage 2 of the deep head for every seed (on the CPU), saved as a head folder."""
    folder, stage1_dir = Path(folder), Path(stage1_dir)
    data = challenge_features(raw_root, cache, faces, voices)
    folder.mkdir(parents=True, exist_ok=True)
    sha = {}
    for seed in seeds:
        path = stage1_dir / f"seed{seed}.npz"
        with np.load(path) as z:
            model = copy.deepcopy(LinearFOP({k: z[k] for k in z.files}))
        train_deep(model, data.faces, data.voices, data.labels, None, epochs, lr, seed, "cpu", metric)
        np.savez(folder / f"seed{seed}.npz", **model.export())
        sha[str(seed)] = _sha256(path)
    summary = {
        "candidate": folder.name, "arch": "LinearFOP", "face_models": list(faces), "voice_models": list(voices),
        "face_dim": int(data.faces.shape[1]), "voice_dim": int(data.voices.shape[1]),
        "settings": {"ensemble_seeds": list(seeds), "lr": lr, "epochs": epochs, "temperature": DEEP_TEMPERATURE,
                     "p_classes": DEEP_P, "k_samples": DEEP_K, "stage1": {"dir": stage1_dir.name, "sha256": sha}},
        "device": "cpu",
    }  # fmt: skip
    _write_head(folder, summary, data)
    return folder
