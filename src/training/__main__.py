import argparse
import gc
import os
from fractions import Fraction
from pathlib import Path

from src.common import MODELS, device_for


def fraction(value):
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError("Use a number or fraction such as 1/255") from error


def parser():
    p = argparse.ArgumentParser(description="Token training, efficiency, learning curves and mechanism analysis")
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "train", "cost", "curve", "mechanism", "mechanism-plot", "mechanism-aggregate", "check", "summarize"):
        s = sub.add_parser(command)
        s.add_argument("--output", type=Path, default=Path("results/a1_local" if command in ("prepare", "train") else "results/a1_stream"))
        if command in ("prepare", "train", "cost", "mechanism"):
            s.add_argument("--imagenet", type=Path)
        if command in ("train", "cost", "mechanism"):
            s.add_argument("--device", default="cuda")
        if command in ("prepare", "train", "cost"):
            s.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
        if command in ("train", "mechanism"):
            s.add_argument("--workers", type=int, default=4)
        if command == "train":
            s.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
            s.add_argument("--kappas", nargs="+", type=int, default=[10])
            s.add_argument("--steps", type=int, help="Debug override; official runs use 100 DINOv2 / 300 DeiT-III")
            s.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
            s.add_argument("--attack-steps", type=int, default=4)
            s.add_argument("--attack-lr", type=fraction, default=2/255)
        if command == "cost":
            s.add_argument("--warmup", type=int, default=10)
            s.add_argument("--repeats", type=int, default=1000)
            s.add_argument("--lora", help="LoRA token checkpoint path; {seed} expands per seed")
            s.add_argument("--lora-metadata", help="JSON with train_seconds/peak_memory_bytes; supports {seed}")
        if command in ("curve", "mechanism", "mechanism-plot"):
            s.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
        if command == "curve":
            s.add_argument("--smooth-window", type=int, default=1,
                           help="Trailing mean window; 1 keeps raw curves, e.g. 5 enables smoothing")
        if command in ("mechanism", "cost"):
            s.add_argument("--hf-val", action="store_true", help="Use 1,000 HF validation images; no local ImageNet required")
            s.add_argument("--hf-val-cache", type=Path, default=Path("data/c1_paper_hf"))
            s.add_argument("--hf-revision", help="HF dataset commit; defaults to the source commit recorded by A1")
        if command == "mechanism":
            s.add_argument("--batch-size", type=int, default=4)
            s.add_argument("--attack-target", choices=("t1",), default="t1", help="Paper Figures 2/6 use T1")
            s.add_argument("--attack-steps", type=int, default=30)
            s.add_argument("--attack-alpha", type=fraction, default=1/255)
            s.add_argument("--attack-epsilon", type=fraction, default=8/255)
            s.add_argument("--topk-patches", type=int, default=10)
            s.add_argument("--prepare-controls", action="store_true", help="Train missing C1 Table8 token controls on saved A1 train images")
            s.add_argument("--c1-train-cache", type=Path, default=Path("data/a1_stream"))
            s.add_argument("--c1-configs", help="JSON with existing control token/metadata paths; accepts {seed}")
            s.add_argument("--overwrite-c1", action="store_true", help="Replace only this seed's c1_paper output; A1 and old c1 are untouched")
        if command in ("mechanism", "mechanism-plot"):
            s.add_argument("--bootstrap", type=int, default=1000)
            s.add_argument("--correlation-layer", type=int, default=12, help="One-based CLS layer for Figure6(c), chosen before inspecting results")
        if command == "mechanism-aggregate":
            s.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
            s.add_argument("--bootstrap", type=int, default=1000)
        if command == "summarize":
            s.add_argument("--attack-target", choices=("t1", "t3"), default="t1")
    return p


def main():
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    args = parser().parse_args()
    if args.command == "mechanism-plot":
        from src.analysis.mechanism import replot_paper
        replot_paper(args.output, args.seed, args.bootstrap, args.correlation_layer)
        return
    if args.command == "mechanism-aggregate":
        from src.analysis.mechanism import aggregate_paper
        aggregate_paper(args.output, args.seeds, args.bootstrap)
        return
    if args.command in ("mechanism", "cost") and args.hf_val and args.imagenet:
        raise ValueError("Choose either --hf-val or --imagenet")
    if args.command == "summarize":
        from src.analysis.summary import summarize_runs
        summarize_runs(args.output, args.attack_target)
        return
    if args.command == "check":
        import importlib.util
        import torch
        from src.common import read_json, run_dir, PROTOCOL
        print(f"PyTorch={torch.__version__}; CUDA={torch.cuda.is_available()}")
        print({name: importlib.util.find_spec(name) is not None for name in ("timm", "matplotlib", "scipy")})
        completed = []
        for model in MODELS:
            for seed in (0, 1, 2):
                path = run_dir(args.output, model, seed) / "metadata.json"
                if path.exists():
                    meta = read_json(path)
                    if meta.get("protocol") == PROTOCOL and meta.get("complete") and (meta.get("training_protocol_compliant") or meta.get("paper_protocol_compliant")) and meta.get("kappa") == 10:
                        completed.append((model, seed))
        print(f"Metadata-reported A1 training runs: {len(completed)}/33; sampling is recorded separately")
        for model in MODELS:
            print(model, [s for m, s in completed if m == model])
        return
    if args.command == "curve":
        from src.training.tokens import plot_curve
        plot_curve(args.output, seed=args.seed, smooth_window=args.smooth_window)
        return
    if args.command == "cost" and (args.hf_val or (args.imagenet is None and not os.environ.get("IMAGENET_DIR"))):
        from src.analysis.mechanism_data import prepare_paper_validation
        from src.analysis.cost import run_cost
        device = device_for(args.device)
        val_dataset = prepare_paper_validation(args.hf_val_cache, args.output, args.hf_revision)
        run_cost(val_dataset, args.output, device, args.seeds, args.warmup, args.repeats, args.lora, args.lora_metadata)
        return
    if (args.command == "mechanism"
            and (args.hf_val or (args.imagenet is None and not os.environ.get("IMAGENET_DIR")))):
        from src.analysis.mechanism_data import prepare_paper_validation
        from src.analysis.mechanism import run_paper_mechanism
        device = device_for(args.device)
        train_dataset = None
        cache = args.c1_train_cache / f"seed{args.seed}"
        if args.prepare_controls and (cache / "dataset.json").is_file():
            from src.data.streaming import CachedTrain
            train_dataset = CachedTrain(cache)
        val_dataset = prepare_paper_validation(args.hf_val_cache, args.output, args.hf_revision)
        run_paper_mechanism(val_dataset, args.output, device, seed=args.seed, workers=args.workers,
            batch_size=args.batch_size, repeats=args.bootstrap, attack_steps=args.attack_steps,
            attack_alpha=args.attack_alpha, attack_epsilon=args.attack_epsilon, topk=args.topk_patches,
            correlation_layer=args.correlation_layer, prepare_controls=args.prepare_controls,
            train_dataset=train_dataset, configs=args.c1_configs.format(seed=args.seed) if args.c1_configs else None,
            overwrite=args.overwrite_c1)
        return
    from src.data.imagenet import datasets, image_root
    root = image_root(args.imagenet)
    if args.command == "prepare":
        from src.data.imagenet import prepare
        prepare(root, args.output, args.seeds)
        return
    device = device_for(args.device)
    train_dataset, val_dataset = datasets(root)
    if args.command == "train":
        import torch
        from src.training.tokens import train_one
        for model in args.models:
            large = "vitg14" in model or "huge" in model
            precision = ("bf16" if large else "fp32") if args.precision == "auto" else args.precision
            for seed in args.seeds:
                for kappa in args.kappas:
                    train_one(model, seed, kappa, train_dataset, args.output, device,
                              args.workers, precision, args.steps, checkpointing=large,
                              attack_steps=args.attack_steps, attack_lr=args.attack_lr)
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
    elif args.command == "cost":
        from src.analysis.mechanism_data import prepare_local_validation
        from src.analysis.cost import run_cost
        prepare_local_validation(val_dataset, args.output)
        run_cost(val_dataset, args.output, device, args.seeds, args.warmup,
                 args.repeats, args.lora, args.lora_metadata)
    elif args.command == "mechanism":
        from src.analysis.mechanism_data import prepare_local_validation
        from src.analysis.mechanism import run_paper_mechanism
        prepare_local_validation(val_dataset, args.output)
        run_paper_mechanism(val_dataset, args.output, device, seed=args.seed, workers=args.workers,
            batch_size=args.batch_size, repeats=args.bootstrap, attack_steps=args.attack_steps,
            attack_alpha=args.attack_alpha, attack_epsilon=args.attack_epsilon, topk=args.topk_patches,
            correlation_layer=args.correlation_layer, prepare_controls=args.prepare_controls,
            train_dataset=train_dataset, configs=args.c1_configs.format(seed=args.seed) if args.c1_configs else None,
            overwrite=args.overwrite_c1)


if __name__ == "__main__":
    main()
