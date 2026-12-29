"""DINOv2-B ablations (a5) and matched-budget baselines (b1)."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys

from .protocol import (
    E1_SIZE, EPS, EVAL_PGD, LEARNING_RATE, METHODS, MODEL, REPO, SEEDS, TRAIN_BATCH,
    TRAIN_PGD, TRAIN_SIZE, VAL_SIZE, a1_handoff, file_hash, load_lists, load_stream_train,
    manifest_hash, manifest_text, stream_cache_root, stream_manifest_hash,
    stream_manifest_path, write_csv, write_json, write_text,
)


AA_COMMIT = "a39220048b3c9f2cca9a4d3a54604793c68eca7e"
AA_FIELDS = ("image_id", "label", "prediction", "linf", "token_grad_l2_precheck")
FEAT_FIELDS = ("image_id", "clean_cossim", "t1_cossim", "t3_cossim", "t3_token_grad_l2")
ACC_FIELDS = ("image_id", "label", "prediction")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="a5", choices=("all", "a5", "b1", "check", "plan", "summary", "smoke"))
    parser.add_argument("--imagenet", type=Path, default=os.getenv("IMAGENET_DIR", os.getenv("A3_ASSETS", "data/downstream")))
    parser.add_argument("--manifest-dir", type=Path, help="Local training manifests, default: A1_ROOT/manifests")
    parser.add_argument("--a1-root", type=Path, default=os.getenv("A1_ROOT"),
                        help="Training output for the local ImageFolder protocol")
    parser.add_argument("--a1-project", type=Path, help="Project root containing data/a1_stream and results/a1_stream (default: current directory)")
    parser.add_argument("--output", type=Path, default="results/ablations")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--method", choices=[m.name for m in METHODS], action="append")
    parser.add_argument("--without-a1", action="store_true", help="run rows independent of the A1 token checkpoints")
    parser.add_argument("--train-only", action="store_true", help="save checkpoints for selected learned variants and the random control")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--feature-batch", type=int, default=8)
    parser.add_argument("--clean-batch", type=int, default=64)
    parser.add_argument("--aa-batch", type=int, default=8)
    parser.add_argument("--aa-chunk", type=int, default=256)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--preflight-only", action="store_true", help="Check inputs without running the experiment")
    args = parser.parse_args()
    if args.workers < 0 or min(args.feature_batch, args.clean_batch, args.aa_batch, args.aa_chunk) < 1:
        parser.error("workers must be nonnegative and batch/chunk sizes must be positive")
    if args.aa_batch > args.aa_chunk or args.aa_chunk % args.aa_batch:
        parser.error("aa-chunk must be a multiple of aa-batch")
    args.imagenet = args.imagenet.resolve()
    if args.a1_project and (args.a1_root or args.manifest_dir):
        parser.error("Choose either streaming --a1-project or local --a1-root/--manifest-dir")
    if not args.a1_project and not args.a1_root and not args.manifest_dir:
        args.a1_project = Path(".")
    if args.a1_project:
        args.a1_project = args.a1_project.resolve()
        args.a1_root = args.a1_project / "results" / "a1_stream"
    else:
        args.a1_root = (args.a1_root or Path("results/a1_local")).resolve()
    args.manifest_dir = (args.manifest_dir or args.a1_root / "manifests").resolve()
    args.output = args.output.resolve()
    args.seed = sorted(set(args.seed or SEEDS))
    return args


def tables_for(task):
    if task == "a5":
        return (8,)
    if task == "b1":
        return (9,)
    return (8, 9)


def selected_methods(args):
    tables = tables_for(args.task)
    methods = [
        m for m in METHODS if set(m.tables).intersection(tables)
        and (not args.method or m.name in args.method)
        and (not args.without_a1 or m.kind != "a1")
        and (not args.train_only or m.saves_checkpoint)
    ]
    if not methods:
        raise ValueError("No experiments match the selected task and methods")
    return methods


def seeds_for(method, seeds):
    return [None] if method.single_run else seeds


def preflight(args, methods):
    needs_train_lists = any(m.train or m.kind == "a1" for m in methods)
    seeds = args.seed if needs_train_lists else []
    local_train_seeds = [] if args.a1_project else seeds
    trains, e1, full = load_lists(args.imagenet, args.manifest_dir, local_train_seeds, include_validation=not args.train_only)
    stream_manifests = {}
    if args.a1_project:
        for seed in seeds:
            trains[seed], stream_manifests[seed] = load_stream_train(args.a1_project, seed)
    handoffs = {}
    if any(m.kind == "a1" for m in methods):
        for seed in args.seed:
            source = (stream_manifest_path(args.a1_project, seed) if args.a1_project
                      else args.manifest_dir / f"dinov2_seed{seed}.txt")
            if not args.a1_project and not source.is_file():
                source = args.manifest_dir / f"train_dinov2_seed{seed}.json"
            handoffs[seed] = a1_handoff(
                args.a1_root, seed, trains[seed], source,
                stream_manifest=stream_manifests.get(seed),
            )
    if full:
        print(f"Validation OK: {len(full):,} E-full, {len(e1):,} E1")
    if trains:
        print(f"ImageNet-train seeds OK: {list(trains)}")
    for seed, entries in trains.items():
        manifest = stream_manifests.get(seed)
        digest = stream_manifest_hash(manifest) if manifest else manifest_hash(entries)
        print(f"  train seed {seed}: {len(entries)} images, manifest SHA256 {digest}")
    for seed, handoff in handoffs.items():
        print(f"  A1 seed {seed}: {handoff['token_path']}")
    if stream_manifests:
        print("A5 train sampling: A1 ImageNet-train streaming buffer shuffle (same manifests as token training).")
    return trains, e1, full, handoffs, stream_manifests


def read_csv(path, expected_ids):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected_ids) or any(row["image_id"] != image_id for row, image_id in zip(rows, expected_ids)):
        raise ValueError(f"{path}: row count or image IDs do not match the input list")
    return rows


def statistics_from_csv(path, entries, pred=False):
    rows = read_csv(path, [entry.image_id for entry in entries])
    if pred:
        if any(int(row["label"]) != entry.label for row, entry in zip(rows, entries)):
            raise ValueError(f"{path}: ground-truth labels do not match ImageNet")
        return 100 * statistics.mean(row["label"] == row["prediction"] for row in rows)
    scores = ("clean_cossim", "t1_cossim", "t3_cossim")
    averages = {}
    for score in scores:
        values = [float(row[score]) for row in rows]
        if any(not math.isfinite(value) or abs(value) > 1.00001 for value in values):
            raise ValueError(f"{path}: non-finite or out-of-range {score}")
        averages[score] = statistics.mean(values)
    return averages


def save_list(path, entries):
    contents = manifest_text(entries)
    if path.exists() and path.read_text(encoding="utf-8") != contents:
        raise ValueError(f"{path} already contains a different list. Use a separate --output.")
    write_text(path, contents)


def row_dir_for(output, method, seed):
    return output / "runs" / method.name / ("single" if seed is None else f"seed{seed}")


def aa_evaluation(args, engine, victim, entries, device, folder, torch):
    path = folder / "autoattack.csv"
    if path.is_file():
        return
    shards = folder / "autoattack_chunks"
    shards.mkdir(exist_ok=True)
    shard_paths = []
    for i, start in enumerate(range(0, len(entries), args.aa_chunk)):
        shard = entries[start:start + args.aa_chunk]
        part = shards / f"{i:04}.csv"
        shard_paths.append(part)
        if part.is_file():
            continue
        batches = engine.loader(args.imagenet, shard, args.aa_batch, args.workers, device)
        chunks = list(batches)
        x = torch.cat([pixels for pixels, _, _ in chunks])
        y = torch.cat([labels for _, labels, _ in chunks])
        ids = list(itertools.chain.from_iterable(ids for _, _, ids in chunks))
        print(f"E1 AutoAttack chunk {i + 1}/{math.ceil(len(entries) / args.aa_chunk)}")
        rows = engine.autoattack_chunk(victim, x, y, ids, args.aa_batch, i, device, shards / f"{i:04}.log")
        write_csv(part, AA_FIELDS, rows)
    def completed_rows():
        for i, part in enumerate(shard_paths):
            expected = entries[i * args.aa_chunk:(i + 1) * args.aa_chunk]
            for row in read_csv(part, [entry.image_id for entry in expected]):
                yield [row[field] for field in AA_FIELDS]

    write_csv(path, AA_FIELDS, completed_rows())


def code_hash():
    paths = sorted(Path(__file__).resolve().parent.glob("*.py"))
    paths += [REPO / "src" / "models" / name for name in ("dinov2.py", "lora_dinov2.py")]
    return hashlib.sha256("".join(file_hash(path) for path in paths).encode()).hexdigest()


def run_one(args, engine, torch, device, method, seed, tables, data, source_hash):
    trains, e1, full, handoffs, stream_manifests = data
    folder = row_dir_for(args.output, method, seed)
    folder.mkdir(parents=True, exist_ok=True)
    handoff = handoffs[seed] if method.kind == "a1" else None
    reproducibility = {
        "model": MODEL, "method": method.name, "kappa": method.kappa, "seed": seed,
        "objective": method.objective, "resize": "224x224 bilinear",
        "classification_head": "official DINOv2 layers=1, CLS + mean(patch)",
        "code_sha256": source_hash, "torch": torch.__version__, "device": str(device),
        "train_manifest_sha256": manifest_hash(trains[seed]) if method.train or handoff else None,
        "train_steps": TRAIN_SIZE // TRAIN_BATCH if method.train else 0,
        "train_batch": TRAIN_BATCH, "optimizer": "Adam", "learning_rate": LEARNING_RATE,
        "epsilon": EPS, "train_pgd": TRAIN_PGD, "pgd_restarts": 1, "pgd_early_stop": False,
        "a1_token_sha256": handoff["token_sha256"] if handoff else None,
    }
    if (method.train or handoff) and seed in stream_manifests:
        source_manifest = stream_manifests[seed]
        reproducibility["a1_train_manifest_sha256"] = stream_manifest_hash(source_manifest)
        reproducibility["train_source"] = source_manifest["source"]
    config_path = folder / "config.json"
    # Compare JSON forms so tuples and their persisted lists compare identically.
    config = json.loads(json.dumps(reproducibility))
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"{config_path} differs from this run. Use a separate --output for changed inputs/settings.")
    write_json(config_path, config)
    if handoff:
        write_json(folder / "a1_handoff.json", handoff)
    metrics_path = folder / "metrics.json"
    training_path = folder / "training.json"
    training = json.loads(training_path.read_text()) if training_path.exists() else None
    if method.saves_checkpoint and training:
        checkpoint = folder / engine.checkpoint_name(method)
        if not checkpoint.is_file() or file_hash(checkpoint) != training["checkpoint_sha256"]:
            raise ValueError(f"{checkpoint} is missing or differs from its training receipt")
    do_aa = 9 in tables and not args.train_only
    features_path, clean_path = folder / "features_e1.csv", folder / "clean_full.csv"
    if not args.train_only:
        phases = {
            "features": {"e1_sha256": manifest_hash(e1), "pgd": list(EVAL_PGD), "seed": 0, "batch": args.feature_batch},
            "clean": {"full_sha256": manifest_hash(full), "batch": args.clean_batch},
            "autoattack": {
                "e1_sha256": manifest_hash(e1), "commit": AA_COMMIT, "version": "standard",
                "batch": args.aa_batch, "chunk": args.aa_chunk,
            },
        }
        phase_path = folder / "evaluation.json"
        if phase_path.exists():
            previous = json.loads(phase_path.read_text())
            completed = {
                "features": features_path.is_file(),
                "clean": clean_path.is_file(),
                "autoattack": (folder / "autoattack.csv").is_file()
                or any((folder / "autoattack_chunks").glob("*.csv")),
            }
            for phase in phases:
                if completed[phase] and phases[phase] != previous[phase]:
                    raise ValueError(f"{phase_path}: settings differ for completed {phase} work. Use a separate --output.")
        write_json(phase_path, phases)
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    evaluation_done = features_path.is_file() and clean_path.is_file() and "clean_acc_pct" in metrics
    aa_done = (folder / "autoattack.csv").is_file() and "aa_acc_pct" in metrics
    if (args.train_only and training) or (evaluation_done and (not do_aa or aa_done)):
        print(f"Complete: {method.name} {folder.name}")
        if handoff and metrics:
            metrics["train_minutes"] = handoff["train_seconds"] / 60 if handoff["train_seconds"] else None
            write_json(metrics_path, metrics)
        return

    print(f"Running: {method.name} {folder.name}")
    torch.manual_seed(seed if seed is not None else 0)
    base, victim, params = engine.build_models(method, device)
    n_params = sum(p.numel() for p in params)
    if method.kappa:
        n_params = victim.backbone.rtokens.numel()
    if handoff:
        engine.load_weights(Path(handoff["token_path"]), method, victim)
    elif method.saves_checkpoint:
        checkpoint = folder / engine.checkpoint_name(method)
        if training is not None:
            engine.load_weights(checkpoint, method, victim)
        else:
            training = {"train_steps": 0, "train_seconds": 0}
            if method.train:
                train_root = stream_cache_root(args.a1_project) if args.a1_project else args.imagenet
                batches = engine.loader(train_root, trains[seed], TRAIN_BATCH, args.workers, device, shuffle_seed=seed)
                training = engine.train(method, base, victim, params, batches, device, seed, folder)
                assert training["train_steps"] == TRAIN_SIZE // TRAIN_BATCH
            engine.save_weights(checkpoint, method, victim)
            training["checkpoint_sha256"] = file_hash(checkpoint)
            write_json(training_path, training)
    if args.train_only:
        return

    victim.requires_grad_(False)
    if not features_path.is_file():
        batches = engine.loader(args.imagenet, e1, args.feature_batch, args.workers, device)
        write_csv(features_path, FEAT_FIELDS, engine.feature_metrics(base, victim, batches, device))
    if not clean_path.is_file():
        batches = engine.loader(args.imagenet, full, args.clean_batch, args.workers, device)
        write_csv(clean_path, ACC_FIELDS, engine.clean_metrics(victim, batches, device))

    seconds = training["train_seconds"] if training else handoff["train_seconds"] if handoff else 0
    metrics = statistics_from_csv(features_path, e1)
    metrics.update({
        "clean_acc_pct": statistics_from_csv(clean_path, full, pred=True),
        "params": n_params, "labels": method.labels,
        "train_minutes": seconds / 60 if seconds is not None else None,
        "n_feature": len(e1), "n_clean": len(full),
    })
    write_json(metrics_path, metrics)
    if do_aa:
        aa_evaluation(args, engine, victim, e1, device, folder, torch)
        metrics["aa_acc_pct"] = statistics_from_csv(folder / "autoattack.csv", e1, pred=True)
        metrics["n_aa"] = len(e1)
        write_json(metrics_path, metrics)


def update_tables(output):
    for table, keys in (
        (8, ("t1_cossim", "t3_cossim", "clean_acc_pct")),
        (9, ("t1_cossim", "t3_cossim", "clean_cossim", "clean_acc_pct", "aa_acc_pct", "train_minutes")),
    ):
        fields = ["method", "kappa", "params", "labels", "n_expected"]
        for key in keys:
            fields += [f"{key}_mean", f"{key}_sd", f"{key}_n"]
        rows = []
        for method in METHODS:
            if table not in method.tables:
                continue
            metrics = []
            for seed in seeds_for(method, SEEDS):
                path = row_dir_for(output, method, seed) / "metrics.json"
                if path.exists():
                    metrics.append(json.loads(path.read_text()))
            row = [
                method.name, method.kappa, metrics[0]["params"] if metrics else "",
                method.labels, 1 if method.single_run else 3,
            ]
            for key in keys:
                values = [m[key] for m in metrics if m.get(key) is not None]
                row += [
                    statistics.mean(values) if values else "",
                    statistics.stdev(values) if len(values) >= 2 else "",
                    len(values),
                ]
            rows.append(row)
        write_csv(output / f"table{table}.csv", fields, rows)


def run(args, methods, data):
    from filelock import FileLock, Timeout
    import torch
    from . import experiments as engine

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False. Check nvidia-smi and the CUDA PyTorch environment.")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = FileLock(args.output / ".lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise ValueError(f"Another run is using {args.output}") from exc
    try:
        env = args.output / "environment"
        env.mkdir(exist_ok=True)
        write_json(env / f"device-{device.type}.json", {
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        })
        trains, e1, full, _, stream_manifests = data
        manifests = args.output / "manifests"
        manifests.mkdir(exist_ok=True)
        validation_source = args.imagenet / "validation-source.json"
        if full and validation_source.is_file():
            write_json(
                manifests / validation_source.name,
                json.loads(validation_source.read_text(encoding="utf-8")),
            )
        for name, entries in [("e1", e1), ("e-full", full), *[(f"dinov2_seed{s}", e) for s, e in trains.items()]]:
            if entries:
                train_prefix = "a1_stream_" if stream_manifests and name.startswith("dinov2_seed") else ""
                save_list(manifests / f"{train_prefix}{name}.txt", entries)
        for seed, manifest in stream_manifests.items():
            path = manifests / f"a1_train_dinov2_seed{seed}.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError(f"{path} already contains a different A1 manifest. Use a separate --output.")
            write_json(path, manifest)

        source_hash = code_hash()
        tables = tables_for(args.task)
        for table in tables:
            for method in methods:
                if table not in method.tables:
                    continue
                if args.train_only and any(t < table and t in method.tables for t in tables):
                    continue
                for seed in seeds_for(method, args.seed):
                    try:
                        run_one(args, engine, torch, device, method, seed, (table,), data, source_hash)
                    finally:
                        update_tables(args.output)
        print(f"Tables written in {args.output}")
    finally:
        lock.release()


def smoke(device_name):
    import torch
    from . import experiments as engine

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Smoke test needs CUDA (or pass --device cpu).")
    torch.manual_seed(0)
    model = next(m for m in METHODS if m.name == "rt-at")
    base, victim, params = engine.build_models(model, device)
    x = torch.rand((1, 3, 224, 224), device=device)
    with torch.no_grad():
        target = engine.pool_patches(base.features(x))
    objective = engine.feature_objective(victim, target)
    with engine.check_tokens(victim) as tokens:
        adv, norm = engine.pgd(x, objective, *TRAIN_PGD, engine.rng_for(device, 0), tokens)
    loss = objective(adv)
    loss.backward()
    engine.gradient_norm(params[0].grad, "RT-AT train tokens")
    assert (adv - x).abs().max().item() <= EPS + 1e-6

    jpeg = x.detach().requires_grad_()
    decoded = engine.jpeg_bpda(jpeg)
    assert torch.equal(torch.autograd.grad(decoded.sum(), jpeg)[0], torch.ones_like(jpeg))
    with torch.no_grad():
        label = victim(x).argmax(1)
    rows = engine.autoattack_chunk(victim, x.cpu(), label.cpu(), ["smoke"], 1, 0, device, None, component_smoke=True)
    print(f"Smoke OK. Token gradient L2={norm:.6g}; AutoAttack APGD-CE L∞={rows[0][3]:.6g}")


def main():
    args = parse_args()
    if args.task == "smoke":
        smoke(args.device)
        return
    if args.task == "summary":
        for table in (8, 9):
            path = args.output / f"table{table}.csv"
            print(path.read_text() if path.exists() else f"No results yet: {path}")
        return
    methods = selected_methods(args)
    if args.task == "plan":
        for method in methods:
            print(f"Table {method.tables}: {method.name}  seeds={seeds_for(method, args.seed)}  train={method.train}")
        return
    data = preflight(args, methods)
    if args.task != "check" and not args.preflight_only:
        run(args, methods, data)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        sys.exit(f"Ablations: {error}")
