"""A1: prepare small Hugging Face subsets, then train DINOv2 and DeiT-III."""
import argparse
import gc
from fractions import Fraction
from pathlib import Path

from src.data.streaming import REVISION


def main():
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    from src.common import MODELS, device_for
    p = argparse.ArgumentParser(description=__doc__)
    preparation = p.add_mutually_exclusive_group()
    preparation.add_argument("--prepare-only", action="store_true", help="Stream/cache images and write manifests; no training")
    preparation.add_argument("--prepare-and-train", action="store_true", help="Prepare subsets, then train all selected models in one command")
    p.add_argument("--cache", type=Path, default=Path("data/a1_stream"),
                   help="Small streaming cache; only selected original images are kept")
    p.add_argument("--shuffle-buffer", type=int, default=1000)
    p.add_argument("--output", type=Path, default=Path("results/a1_stream"))
    p.add_argument("--overwrite-run", action="store_true",
                   help="Replace incomplete/conflicting A1 run files in --output; matching completed runs still skip")
    p.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--kappas", nargs="+", type=int, default=[10], help="A1 default10; use 1/50 for B2 token costs")
    p.add_argument("--revision", default=REVISION, help="HF dataset commit for preparation")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=0, help="0 is the portable Windows default")
    p.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    p.add_argument("--attack-steps", type=int, default=4, help="Fixed training PGD steps (default: 4)")
    p.add_argument("--attack-lr", type=lambda x: float(Fraction(x)), default=2 / 255,
                   help="Pixel-space training PGD step size (default: 2/255)")
    args = p.parse_args()
    if args.attack_steps < 1 or not 0 < args.attack_lr <= 1 or args.workers < 0 or args.shuffle_buffer < 1 or any(k < 1 for k in args.kappas):
        p.error("attack steps must be positive, attack lr in (0, 1], workers nonnegative")
    # Fail before downloading data when the requested training device is unavailable.
    device = None if args.prepare_only else device_for(args.device)
    from src.data.streaming import CachedTrain, SAMPLING as expected_sampling, prepare_seed, verify_selection
    if args.prepare_only or args.prepare_and_train:
        revision = args.revision
        for seed in args.seeds:
            dataset = prepare_seed(args.cache, args.output, seed, revision, args.shuffle_buffer)
            revision = dataset.source_metadata["revision"]
        print("A1 train subsets ready. Validation/E1 are separate and have not been downloaded.")
        if args.prepare_only:
            return
    import torch
    from src.training.tokens import train_one
    for seed in args.seeds:
        folder = args.cache / f"seed{seed}"
        if not (folder / "dataset.json").exists():
            p.error(f"Missing cache {folder}; run with --prepare-only first")
        dataset = CachedTrain(folder)
        if dataset.source_metadata["seed"] != seed:
            p.error(f"Wrong seed in cache {folder}")
        if dataset.source_metadata.get("sampling") != expected_sampling:
            p.error("Cache uses another selection. Use the streaming cache or choose a new --cache; no old images were deleted.")
        if dataset.source_metadata["revision"] == REVISION and dataset.source_metadata["buffer_size"] == 1000:
            verify_selection(dataset, seed)
        for model in args.models:
            large = "vitg14" in model or "huge" in model
            precision = ("bf16" if large else "fp32") if args.precision == "auto" else args.precision
            for kappa in args.kappas:
                train_one(model, seed, kappa, dataset, args.output, device, args.workers,
                          precision, checkpointing=large, attack_steps=args.attack_steps,
                          attack_lr=args.attack_lr, overwrite_run=args.overwrite_run)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
