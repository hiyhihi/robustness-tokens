"""A2 (Table 4 / Figure 3) and A4 (Table 6 / Figure 7), assigned to An Thanh."""
import argparse
import gc
import math
import os
from fractions import Fraction
from pathlib import Path

from src.common import MODELS, device_for, seed_all
from .attacks import Attack, a4_suite
from .evaluate import SCENARIOS, evaluate
from .protocol import build_model, large_model, load_a1_tokens, surrogate_seed


def fraction(value):
    try:
        result = float(Fraction(value))
        if not math.isfinite(result):
            raise ValueError
        return result
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise argparse.ArgumentTypeError("Expected a finite number or fraction, e.g. 1/255") from error


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("a2", "a4"):
        s = sub.add_parser(command)
        s.add_argument("--a1-output", type=Path, default=Path("results/a1_stream"))
        s.add_argument("--output", type=Path, default=Path("results/a2_a4"))
        data = s.add_mutually_exclusive_group()
        data.add_argument("--imagenet", type=Path, help="Local ImageNet root with val/; uses A1 manifests/e1.json")
        data.add_argument("--assets", type=Path, help="Existing A3 cache with imagenet_val/index.json and images/")
        s.add_argument("--models", nargs="+", choices=MODELS if command == "a2" else ["dinov2_vitb14"],
                       default=MODELS if command == "a2" else ["dinov2_vitb14"])
        s.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
        s.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
        s.add_argument("--device", default="cuda")
        s.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
        s.add_argument("--batch-size", type=int, help="Default 8; G/H require 1 (automatically selected)")
        s.add_argument("--workers", type=int, default=0)
        s.add_argument("--limit", type=int, help="Debug: score only the first N E1 images; not an official run")
        s.add_argument("--smoke", action="store_true", help="2 synthetic images, tiny CPU model, 3 steps; no downloads")
        if command == "a2":
            s.add_argument("--attack-steps", type=int, default=30)
            s.add_argument("--attack-alpha", type=fraction, default=1 / 255)
            s.add_argument("--epsilon", type=fraction, default=8 / 255)
    s = sub.add_parser("report", help="Generate Table 4/6 and Figure 3/7 from completed runs")
    s.add_argument("--output", type=Path, default=Path("results/a2_a4"))
    s.add_argument("--task", choices=("a2", "a4"), required=True)
    return p


def main(argv=None):
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    p = parser()
    args = p.parse_args(argv)
    if args.command == "report":
        from .report import report
        report(args.output, args.task)
        return
    if args.smoke:
        from .smoke import smoke
        smoke(args.output, args.command)
        return
    if (args.batch_size is not None and args.batch_size < 1) or args.workers < 0:
        p.error("batch size must be positive and workers nonnegative")
    if args.limit is not None and not 1 <= args.limit <= 10000:
        p.error("--limit must be in 1..10000")
    if len(set(args.models)) != len(args.models):
        p.error("--models must not contain duplicates")
    if args.imagenet is None and args.assets is None:
        if os.environ.get("IMAGENET_DIR"):
            args.imagenet = Path(os.environ["IMAGENET_DIR"])
        else:
            p.error("Pass --imagenet (A1 local E1) or --assets (existing A3 validation cache), or --smoke")
    device = device_for(args.device)
    attacks = ([Attack("pgd30x1", steps=args.attack_steps, epsilon=args.epsilon, alpha=args.attack_alpha)]
               if args.command == "a2" else a4_suite())
    official_attack = args.command == "a4" or (args.attack_steps == 30
                         and abs(args.attack_alpha - 1 / 255) < 1e-12 and abs(args.epsilon - 8 / 255) < 1e-12)
    from .data import load_e1
    dataset = load_e1(args.a1_output, args.imagenet, args.assets)
    needed = set(args.seeds)
    if "t2" in args.scenarios:
        needed.update(surrogate_seed(s) for s in args.seeds)
    for name in args.models:
        seed_all(0)
        tokens, provenance = {}, {}
        # Fail on missing/legacy/corrupt A1 tokens before downloading a backbone.
        for seed in sorted(needed):
            tokens[seed], provenance[str(seed)] = load_a1_tokens(args.a1_output, name, seed)
        batch_size = args.batch_size if args.batch_size is not None else (1 if large_model(name) else 8)
        model = build_model(name, device, args.precision, batch_size)
        try:
            evaluate(model, tokens, dataset, args.output / args.command / name, attacks,
                     seeds=args.seeds, scenarios=args.scenarios, task=args.command, model_name=name,
                     batch_size=batch_size, workers=args.workers, limit=args.limit,
                     provenance=provenance, official=official_attack and args.limit is None)
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                import torch
                torch.cuda.empty_cache()
    from .report import report
    report(args.output, args.command)


if __name__ == "__main__":
    main()
