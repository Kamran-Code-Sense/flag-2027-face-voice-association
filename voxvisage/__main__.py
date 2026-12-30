"""Command line: ``python -m voxvisage <command> ...``.

check-weights  compare the encoders' weight files on this machine with their record
extract        extract an expert's features into the cache
score          score a track set with one saved head
fuse-heads     fuse a HELM archive and a deep-head archive
fuse-fused     fuse two fused archives
system         score every head of a configuration and fuse them (the whole scoring path)
compare        how far two archives are apart
pretrain-helm  stage 1 of the HELM head on an external pool
pretrain-deep  stage 1 of the deep head on an external pool
finetune-helm  stage 2 of the HELM head on the challenge's training speakers
finetune-deep  stage 2 of the deep head on the challenge's training speakers

Each command imports only the libraries it needs, so ``extract`` runs in an encoder's own environment.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .cache import FeatureCache, sha256_of
from .experts import BIOMETRICS, FACE_EXPERTS, VOICE_EXPERTS


def _extract(args) -> int:
    from .extract import EXTRACTORS, make_encoder
    from .extract.base import resolve_device
    from .extract.runner import external_list, extract_list, track_lists, training_list

    if args.tracks is not None:
        lists = track_lists(args.tracks, args.split_prefix)
    elif args.train is not None:
        lists = [training_list(args.train)]
    else:
        if not args.set:
            raise SystemExit("--external needs --set <name>")
        lists = [external_list(args.external, name) for name in args.set]
    cache, device = FeatureCache(args.cache), resolve_device(args.device)
    for name in args.expert:
        if name not in EXTRACTORS:
            raise SystemExit(f"'{name}' is not an extractor; choose from {sorted(EXTRACTORS)}")
    for name in args.expert:
        encoder = make_encoder(name, device)
        for split, list_path in lists:
            extract_list(encoder, split, list_path, cache, force=args.force)
    return 0


def _score(head_dir: Path, tracks, cache: FeatureCache, out: Path, args) -> Path:
    from .heads import load_head
    from .scoring import score_tracks
    from .submission import write_archive

    t0 = time.time()
    head = load_head(head_dir, args.device)
    distances = score_tracks(head, tracks, cache, args.split_prefix, args.official_from_cache)
    write_archive(out, distances, tracks)
    print(
        f"[score] {head.name}: {head.kind}, {len(head.seeds)} seeds, {sum(len(t) for t in tracks.values())} trials "
        f"-> {out} (sha256 {sha256_of(out)[:12]}, {time.time() - t0:.0f}s)",
        flush=True,
    )
    return out


def _add_scoring_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tracks", required=True, type=Path, help="The track set's root (the dev set's layout).")
    p.add_argument("--cache", required=True, type=Path, help="The cache holding the tracks' features.")
    p.add_argument("--split-prefix", default="eval", choices=("dev", "eval"), help="The tracks' cache splits.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4, help="CPU threads (the saved scores were made with 4).")
    p.add_argument(
        "--official-from-cache",
        action="store_true",
        help="Read vggface and ecapa from the vggface_dag and ecapa_vox2 caches, for tracks without feature CSVs.",
    )


def _add_training_options(p: argparse.ArgumentParser, stage: int) -> None:
    p.add_argument("--cache", required=True, type=Path, help="The cache holding the training features.")
    p.add_argument("--seeds", required=True, help="'42-56' or '42,43,44'.")
    p.add_argument(
        "--out", required=True, type=Path, help="Stage 1: the folder of stage-1 models. Stage 2: the head's folder."
    )
    p.add_argument("--faces", default=",".join(FACE_EXPERTS), help="The face experts, in order.")
    p.add_argument("--voices", default=",".join(VOICE_EXPERTS), help="The voice experts, in order.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4, help="CPU threads.")
    p.add_argument("--metric", default="mean", choices=("mean", "standard", "same_gender"), help="Model selection.")
    if stage == 1:
        p.add_argument("--data", required=True, type=Path, help="The folder holding external/<set>/.")
        p.add_argument("--sets", required=True, help="The pool's external sets, comma-separated, in order.")
        p.add_argument("--one-group", default="", help="Sets whose name starts with this are aligned together.")
    else:
        p.add_argument("--raw", required=True, type=Path, help="The challenge's raw data root.")
        p.add_argument("--stage1", required=True, type=Path, help="The folder of stage-1 models.")
        p.add_argument("--lr", type=float, default=1e-4)


def _train(args) -> int:
    import torch

    from . import training
    from .external import build_pool

    torch.set_num_threads(args.threads)
    faces, voices = args.faces.split(","), args.voices.split(",")
    cache, seeds = FeatureCache(args.cache), training.seed_list(args.seeds)
    if args.command.startswith("pretrain"):
        pool = build_pool(args.data, cache, args.sets.split(","), faces, voices, args.one_group)
        print(f"[pool] {len(pool.train_rows)} rows of {len(pool.class_female)} speakers; validation "
              f"{pool.n_validation_rows} rows", flush=True)  # fmt: skip
        if args.command == "pretrain-helm":
            first, second = (int(x) for x in args.epochs.split(","))
            training.pretrain_helm(
                pool, seeds, args.out, faces.index(BIOMETRICS), (first, second), args.device, args.metric
            )
        else:
            training.pretrain_deep(pool, seeds, args.out, int(args.epochs), args.device, args.metric)
    elif args.command == "finetune-helm":
        training.finetune_helm(
            args.raw, cache, args.stage1, seeds, args.out, faces, voices, args.lr, int(args.epochs), args.device
        )
    else:
        training.finetune_deep(
            args.raw, cache, args.stage1, seeds, args.out, faces, voices, args.lr, int(args.epochs), args.metric
        )
    print(f"[{args.command}] {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voxvisage", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check-weights", help="Compare the encoders' weight files with their record.")
    p.add_argument("--record", type=Path, default=None, help="Default: configs/weights.sha256.")

    p = sub.add_parser("extract", help="Extract an expert's features into the cache.")
    p.add_argument("--expert", required=True, nargs="+", help="One or more extractors of one environment.")
    p.add_argument("--cache", required=True, type=Path, help="The cache to write.")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--tracks", type=Path, help="A track set's root: its four trial lists are extracted.")
    what.add_argument("--train", type=Path, help="The challenge's raw data root: the training list is extracted.")
    what.add_argument("--external", type=Path, help="The folder holding external/<set>/ (with --set).")
    p.add_argument("--set", nargs="+", default=[], help="With --external: the sets to extract.")
    p.add_argument("--split-prefix", default="eval", choices=("dev", "eval"), help="With --tracks: the cache splits.")
    p.add_argument("--device", default="cuda", help="'cuda', 'cuda:1' or 'cpu' (the CPU is used where CUDA is absent).")
    p.add_argument("--force", action="store_true", help="Extract again even where a current cache exists.")

    p = sub.add_parser("score", help="Score a track set with one saved head.")
    p.add_argument("--head", required=True, type=Path, help="The saved head's folder.")
    p.add_argument("--out", required=True, type=Path, help="The score archive to write.")
    _add_scoring_options(p)

    p = sub.add_parser("fuse-heads", help="sqrt(sigmoid(v_helm) * (1 + v_deep)) per trial.")
    p.add_argument("helm", type=Path)
    p.add_argument("deep", type=Path)
    p.add_argument("out", type=Path)

    p = sub.add_parser("fuse-fused", help="sqrt(f_a * f_b) per trial.")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("out", type=Path)

    p = sub.add_parser("system", help="Score every head of a configuration and fuse them.")
    p.add_argument(
        "--config", required=True, type=Path, help="A configuration of configs/, such as configs/pool_b_seeds57.json."
    )
    p.add_argument("--models", required=True, type=Path, help="The folder holding helm/ and deep/ saved heads.")
    p.add_argument("--out", required=True, type=Path, help="The output folder.")
    _add_scoring_options(p)

    p = sub.add_parser("compare", help="How far two archives are apart.")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)

    for command, stage, epochs, text in (
        ("pretrain-helm", 1, "10,10", "The head's two stages, as '<a>,<b>' epochs."),
        ("pretrain-deep", 1, "30", "Epochs."),
        ("finetune-helm", 2, "7", "Epochs."),
        ("finetune-deep", 2, "1", "Epochs."),
    ):
        p = sub.add_parser(command)
        _add_training_options(p, stage)
        p.add_argument("--epochs", default=epochs, help=text)

    args = parser.parse_args(argv)
    if args.command == "check-weights":
        from .weights import DEFAULT_RECORD, check_weights, hub_cache

        matching, problems = check_weights(args.record or DEFAULT_RECORD)
        print("\n".join(problems + [f"[weights] {matching} files match their record, {len(problems)} problems "
                                    f"(Hub cache: {hub_cache()})"]))  # fmt: skip
        return 1 if problems else 0
    if args.command == "extract":
        return _extract(args)
    if args.command.startswith(("pretrain", "finetune")):
        return _train(args)
    from .fuse import fuse_fused, fuse_heads

    if args.command == "fuse-heads":
        out = fuse_heads(args.helm, args.deep, args.out)
        print(f"[fuse] {out} (sha256 {sha256_of(out)[:12]})")
        return 0
    if args.command == "fuse-fused":
        out = fuse_fused(args.a, args.b, args.out)
        print(f"[fuse] {out} (sha256 {sha256_of(out)[:12]})")
        return 0
    if args.command == "compare":
        from .submission import compare_archives

        result = compare_archives(args.a, args.b)
        print(
            f"[compare] largest difference {result['largest_difference']:.2e}, "
            f"{result['share_differing']:.1%} of the values differ, mean per-file Spearman {result['mean_spearman']:.6f}"
        )
        return 0

    import torch

    from .tracks import load_tracks

    torch.set_num_threads(args.threads)
    tracks = load_tracks(args.tracks)
    cache = FeatureCache(args.cache)
    if args.command == "score":
        _score(args.head, tracks, cache, args.out, args)
        return 0

    config = json.loads(args.config.read_text(encoding="utf-8"))
    pools = config["pools"]
    if len(pools) not in (1, 2):
        raise SystemExit("a configuration has one or two pools")
    t0 = time.time()
    fused = []
    for pool in pools:
        helm_zip = _score(
            args.models / "helm" / pool["helm"], tracks, cache, args.out / f"{pool['name']}_helm.zip", args
        )
        deep_zip = _score(
            args.models / "deep" / pool["deep"], tracks, cache, args.out / f"{pool['name']}_deep.zip", args
        )
        fused.append(fuse_heads(helm_zip, deep_zip, args.out / f"{pool['name']}.zip"))
    final = args.out / f"{config['name']}.zip"
    if len(fused) == 2:
        fuse_fused(fused[0], fused[1], final)
    else:
        final.write_bytes(fused[0].read_bytes())
    print(f"[system] {config['name']}: {final} (sha256 {sha256_of(final)[:12]}, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
