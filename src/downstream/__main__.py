"""A3 runner: resumable, chunked evaluation of Table 5 / Table 7 scenarios.

Scenarios (eval model is the defended g_{theta,R_s} + head unless stated):
  clean        clean inputs; undefended and RT seeds 0/1/2 (cls on E-full, seg on P-seg)
  na           NA-PGD-CE: attack fθ+head once per batch; evaluate undefended ("Attacked")
               and every RT seed (T1). The T1 perturbation does not depend on R.
  gb           GB-PGD-CE (T2): attack g_{θ,R_{(s+1) mod 3}}+head, evaluate g_{θ,R_s}+head
  adaptive     A-PGD-CE (T3): attack and evaluate g_{θ,R_s}+head
  aa_undef     AutoAttack (standard) on fθ+head (cls only)
  aa_adaptive  AutoAttack (standard) on g_{θ,R_s}+head (cls only, T3 AA)
Every T2/T3 PGD step checks that ||dL/dR|| of the attacked model is finite and non-zero.
"""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.downstream.attacks import pgd_ce, token_gradient_norm
from src.downstream.data import (ADEPseg, IGNORE, ImageNetVal, dataset_miou, image_miou, intersect_union,
                     prepare_ade, prepare_imagenet)
from src.downstream.models import ASSETS, CLS_MODELS, SEG_MODELS, build, load_tokens, sha256

SCENARIOS = {"cls": ["clean", "na", "gb", "adaptive", "aa_undef", "aa_adaptive"],
             "seg": ["clean", "na", "gb", "adaptive"]}
ATTACK = {"eps": 8 / 255, "alpha": 1 / 255, "steps": 30, "restarts": 1, "random_start": "uniform",
          "loss": "cross-entropy (pure)", "early_stop": False, "quantization": None, "norm": "Linf"}
CHUNK = {"cls": 500, "seg": 50}
DEFAULT_BATCH = {("cls", "s"): 128, ("cls", "b"): 64, ("cls", "l"): 32, ("seg", "s"): 16,
                 ("seg", "b"): 8, ("seg", "l"): 4}


def surrogate_seed(seed):
    """T2 pairing fixed by A3: seed s is attacked with the tokens of seed (s+1) mod 3."""
    return (seed + 1) % 3


def size_of(name):
    return "s" if "vits" in name else "b" if ("vitb" in name or "base" in name) else "l"


def code_sha():
    files = sorted(Path(__file__).parent.glob("*.py"))
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def environment(device):
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def variants_of(scenario, seeds):
    if scenario in ("clean", "na"):
        return ["undefended"] + [f"rt_seed{s}" for s in seeds]
    if scenario == "aa_undef":
        return ["undefended"]
    return [f"rt_seed{s}" for s in seeds]


def evaluate(model, x, y, task):
    with torch.no_grad():
        logits = model(x)
    pred = logits.argmax(1)
    if task == "cls":
        return {"correct": (pred == y).cpu(), "pred": pred.cpu()}
    return {"stats": torch.from_numpy(intersect_union(pred, y))}


def autoattack(model, x, y, seed, batch):
    try:
        from autoattack import AutoAttack
    except ImportError as error:
        raise RuntimeError("AutoAttack is not installed: pip install git+https://github.com/fra31/auto-attack") from error
    adversary = AutoAttack(model, norm="Linf", eps=ATTACK["eps"], version="standard",
                           seed=seed, verbose=False, device=str(x.device))
    x_adv = adversary.run_standard_evaluation(x, y, bs=batch)
    return x_adv.detach()


def run_chunk(model, tokens, loader, task, scenario, seeds, device, start, batch):
    """Return per-variant results and attack logs for one chunk of images."""
    ignore = IGNORE if task == "seg" else -100
    results = {v: [] for v in variants_of(scenario, seeds)}
    ids, logs = [], {"loss": [], "token_grad_norm": [], "aa_token_grad_norm": []}

    def defended(seed):
        model.tokens = tokens[seed]
        return model

    def undefended():
        model.tokens = None
        return model

    for b, (x, y, idx) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        ids.append(idx)
        if scenario == "clean":
            results["undefended"].append(evaluate(undefended(), x, y, task))
            for s in seeds:
                results[f"rt_seed{s}"].append(evaluate(defended(s), x, y, task))
        elif scenario == "na":
            gen = torch.Generator(device=device).manual_seed(10_000_000 + start * 100 + b)
            adv, log = pgd_ce(undefended(), x, y, ATTACK["eps"], ATTACK["alpha"], ATTACK["steps"], ignore, gen)
            logs["loss"].append(log["loss"])
            results["undefended"].append(evaluate(undefended(), adv, y, task))
            for s in seeds:
                results[f"rt_seed{s}"].append(evaluate(defended(s), adv, y, task))
        elif scenario in ("gb", "adaptive"):
            for s in seeds:
                attacker = surrogate_seed(s) if scenario == "gb" else s
                gen = torch.Generator(device=device).manual_seed(1_000_000 * (s + 1) + start * 100 + b)
                adv, log = pgd_ce(undefended(), x, y, ATTACK["eps"], ATTACK["alpha"], ATTACK["steps"],
                                  ignore, gen, tokens=tokens[attacker])
                logs["loss"].append(log["loss"])
                logs["token_grad_norm"].append(log["token_grad_norm"])
                results[f"rt_seed{s}"].append(evaluate(defended(s), adv, y, task))
        elif scenario == "aa_undef":
            adv = autoattack(undefended(), x, y, seed=0, batch=batch)
            results["undefended"].append(evaluate(undefended(), adv, y, task))
        elif scenario == "aa_adaptive":
            for s in seeds:
                norm, _ = token_gradient_norm(defended(s), x, y)
                if not (norm > 0 and math.isfinite(norm)):
                    raise RuntimeError(f"AutoAttack graph: zero token gradient for seed {s}")
                logs["aa_token_grad_norm"].append(norm)
                adv = autoattack(defended(s), x, y, seed=s, batch=batch)
                results[f"rt_seed{s}"].append(evaluate(defended(s), adv, y, task))
        model.tokens = None
    merged = {v: {k: torch.cat([r[k] for r in rs]) for k in rs[0]} for v, rs in results.items()}
    return {"ids": torch.cat(ids), "results": merged, "logs": logs}


def finalize(folder, parts, task, labels):
    ids = torch.cat([p["ids"] for p in parts]).numpy()
    if len(set(ids.tolist())) != len(ids):
        raise RuntimeError("Duplicate image ids across chunks")
    variants = list(parts[0]["results"])
    summary = {"n_images": int(len(ids)), "variants": {}}
    if task == "cls":
        table = {v: torch.cat([p["results"][v]["correct"] for p in parts]).numpy() for v in variants}
        preds = {v: torch.cat([p["results"][v]["pred"] for p in parts]).numpy() for v in variants}
        with (folder / "per_image.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "label"] + [f"{v}_correct" for v in variants] + [f"{v}_pred" for v in variants])
            for i, image_id in enumerate(ids):
                writer.writerow([int(image_id), labels[int(image_id) - 1]] + [int(table[v][i]) for v in variants]
                                + [int(preds[v][i]) for v in variants])
        for v in variants:
            summary["variants"][v] = {"top1": float(table[v].mean() * 100), "n": int(len(table[v]))}
    else:
        stats = {v: torch.cat([p["results"][v]["stats"] for p in parts]).numpy() for v in variants}
        np.savez_compressed(folder / "per_image_stats.npz", image_index=ids,
                            **{v: stats[v] for v in variants})
        per_image = {v: image_miou(stats[v]) for v in variants}
        with (folder / "per_image_miou.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_index"] + variants)
            for i, image_id in enumerate(ids):
                writer.writerow([int(image_id)] + [f"{per_image[v][i]:.4f}" for v in variants])
        for v in variants:
            summary["variants"][v] = {"miou": dataset_miou(stats[v]), "mean_image_miou": float(np.nanmean(per_image[v])),
                                      "n": int(len(stats[v]))}
    losses = [l for p in parts for l in p["logs"]["loss"]]
    if losses:
        curve = np.asarray(losses).mean(0)
        summary["attack_loss_per_step"] = curve.round(5).tolist()
        summary["attack_loss_monotone_fraction"] = float(np.mean(np.diff(curve) >= -1e-6))
    norms = [n for p in parts for log in p["logs"]["token_grad_norm"] for n in log]
    norms += [n for p in parts for n in p["logs"]["aa_token_grad_norm"]]
    if norms:
        summary["token_grad_norm"] = {"min": float(min(norms)), "mean": float(np.mean(norms)), "count": len(norms),
                                      "all_nonzero": bool(min(norms) > 0)}
    return summary


def run(task, name, scenario, seeds, a1_output, output, device, batch=None, limit=None,
        workers=8, cls_layers=4, assets=ASSETS):
    if scenario not in SCENARIOS[task]:
        raise ValueError(f"{scenario} is not a {task} scenario")
    if name not in (SEG_MODELS if task == "seg" else CLS_MODELS):
        raise ValueError(f"{name} is not evaluated for {task}")
    if scenario == "gb" and set(seeds) != {0, 1, 2}:
        raise ValueError("T2 pairing (s+1) mod 3 needs all three seeds")
    batch = batch or DEFAULT_BATCH[(task, size_of(name))]
    folder = Path(output) / task / name / (scenario if not limit else f"{scenario}_smoke{limit}")
    model = build(name, task, device, cls_layers, assets)
    tokens, token_meta = {}, {}
    if scenario != "aa_undef":
        for s in sorted(set(seeds) | ({surrogate_seed(s) for s in seeds} if scenario == "gb" else set())):
            tokens[s], token_meta[s] = load_tokens(a1_output, name, s, device)
    if task == "cls":
        split = "efull" if scenario == "clean" else "e1"
        dataset = ImageNetVal(name, split, assets)
        labels = [r["label"] for r in dataset.samples]
        data_meta = {"split": split, "index_sha256": sha256(Path(assets) / "imagenet_val" / "index.json")}
    else:
        dataset = ADEPseg(assets)
        labels = None
        data_meta = {"split": "P-seg", "crops_sha256": sha256(Path(assets) / "ade" / "pseg_crops.json")}
    total = min(limit or len(dataset), len(dataset))
    metadata = {"task": task, "model": name, "scenario": scenario, "seeds": seeds, "attack": ATTACK,
                "t2_pairing": "attack tokens of seed (s+1) mod 3" if scenario == "gb" else None,
                "variants": variants_of(scenario, seeds), "tokens": token_meta, "data": data_meta,
                "head": {"path": str(model.head.path) if model.head.path else "timm supervised head",
                         "sha256": sha256(model.head.path) if model.head.path else None,
                         "cls_layers": cls_layers if task == "cls" and name.startswith("dinov2") else None},
                "batch_size": batch, "n_images": total, "official": limit is None, "code_sha256": code_sha(),
                "environment": environment(device), "precision": "fp32", "complete": False}
    meta_path = folder / "metadata.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        keys = ("attack", "tokens", "data", "head", "variants", "n_images", "seeds", "batch_size")
        if any(old.get(k) != json.loads(json.dumps(metadata[k])) for k in keys):
            raise FileExistsError(f"{folder} holds a run with different settings; move it away first")
        if old.get("complete"):
            print(f"complete, skipping: {folder}")
            return folder
        if old.get("code_sha256") != metadata["code_sha256"]:
            print(f"WARNING: A3 code changed since earlier chunks in {folder}")
    write_json(meta_path, metadata)
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    chunk = CHUNK[task]
    parts, started = [], time.time()
    for start in range(0, total, chunk):
        path = folder / "parts" / f"{start:06d}.pt"
        if path.exists():
            parts.append(torch.load(path, map_location="cpu", weights_only=True))
            continue
        subset = Subset(dataset, range(start, min(start + chunk, total)))
        loader = DataLoader(subset, batch_size=batch, num_workers=workers, pin_memory=True)
        t0 = time.time()
        part = run_chunk(model, tokens, loader, task, scenario, seeds, device, start, batch)
        torch.save(part, path)
        parts.append(part)
        done = min(start + chunk, total)
        rate = (time.time() - t0) / (done - start)
        print(f"{task}/{name}/{scenario}: {done}/{total} images, {rate:.3f} s/img, "
              f"ETA {rate * (total - done) / 60:.1f} min", flush=True)
    summary = finalize(folder, parts, task, labels)
    summary["wall_seconds_this_session"] = time.time() - started
    write_json(folder / "summary.json", summary)
    metadata["complete"] = True
    write_json(meta_path, metadata)
    print(json.dumps(summary["variants"], indent=1))
    return folder


def collect(output):
    """Table 5 / Table 7 cells as mean ± sample s.d. over seeds (markdown + JSON)."""
    output = Path(output)
    rows = {}
    for summary_path in sorted(output.glob("*/*/*/summary.json")):
        task, name, scenario = summary_path.parts[-4:-1]
        meta = json.loads((summary_path.parent / "metadata.json").read_text())
        if "_smoke" in scenario or not meta.get("complete") or not meta.get("official"):
            continue
        metric = "top1" if task == "cls" else "miou"
        for variant, value in json.loads(summary_path.read_text())["variants"].items():
            kind = "undefended" if variant == "undefended" else "rt"
            rows.setdefault((task, name, scenario, kind), []).append(value[metric])

    def cell(values):
        if not values:
            return "TBD"
        if len(values) == 1:
            return f"{values[0]:.1f}"
        return f"{np.mean(values):.1f} ± {np.std(values, ddof=1):.1f}"

    def get(task, name, scenario, kind):
        return cell(rows.get((task, name, scenario, kind), []))

    lines = ["Table 7 (cls top-1 %, seg mIoU %)", "",
             "| Backbone | Clean | Attacked (AA) | Clean +RT | T1 PGD-CE | T2 PGD-CE | T3 PGD-CE | T3 AA | Seg Attacked | Seg T1 | Seg T2 | Seg T3 | Undef PGD-CE (cls) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in CLS_MODELS:
        seg = name in SEG_MODELS
        lines.append("| " + " | ".join([name, get("cls", name, "clean", "undefended"), get("cls", name, "aa_undef", "undefended"),
                     get("cls", name, "clean", "rt"), get("cls", name, "na", "rt"), get("cls", name, "gb", "rt"),
                     get("cls", name, "adaptive", "rt"), get("cls", name, "aa_adaptive", "rt"),
                     get("seg", name, "na", "undefended") if seg else "–", get("seg", name, "na", "rt") if seg else "–",
                     get("seg", name, "gb", "rt") if seg else "–", get("seg", name, "adaptive", "rt") if seg else "–",
                     get("cls", name, "na", "undefended")]) + " |")
    lines += ["", "Table 5 (clean)", "", "| Model | Cls | Cls +RT | Seg | Seg +RT |", "|---|---|---|---|---|"]
    for name in CLS_MODELS:
        if name.startswith("deit3"):
            continue
        seg = name in SEG_MODELS
        lines.append(f"| {name} | {get('cls', name, 'clean', 'undefended')} | {get('cls', name, 'clean', 'rt')} | "
                     f"{get('seg', name, 'clean', 'undefended') if seg else '–'} | {get('seg', name, 'clean', 'rt') if seg else '–'} |")
    text = "\n".join(lines)
    (output / "tables.md").write_text(text + "\n", encoding="utf-8")
    write_json(output / "tables.json", {"|".join(k): v for k, v in rows.items()})
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Prepare ImageNet validation and/or ADE20K")
    prep.add_argument("--task", choices=("cls", "seg", "both"), default="both",
                      help="For seg, place ADEChallengeData2016.zip in A3_ASSETS/ade first")
    r = sub.add_parser("run")
    r.add_argument("--task", choices=("cls", "seg"), required=True)
    r.add_argument("--models", nargs="+", required=True)
    r.add_argument("--scenarios", nargs="+", required=True)
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], choices=(0, 1, 2))
    r.add_argument("--batch-size", type=int)
    r.add_argument("--limit", type=int, help="Smoke test on the first N images (kept separate, never collected)")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--cls-layers", type=int, choices=(1, 4), default=4)
    r.add_argument("--device", default="cuda")
    for s in (r, sub.add_parser("collect")):
        s.add_argument("--output", type=Path, default=Path("results/a3"))
    r.add_argument("--a1-output", type=Path, default=Path("results/a1_stream"))
    args = p.parse_args()
    if args.command == "prepare":
        if args.task in ("seg", "both"):
            prepare_ade()
            print(f"ADE20K P-seg ready under {ASSETS}")
        if args.task in ("cls", "both"):
            index = prepare_imagenet()
            print(f"{len(index['samples'])} ImageNet-val images ready under {ASSETS}")
    elif args.command == "collect":
        collect(args.output)
    else:
        if args.limit is not None and args.limit <= 0:
            p.error("--limit must be positive")
        device = torch.device(args.device)
        for name in args.models:
            for scenario in args.scenarios:
                run(args.task, name, scenario, args.seeds, args.a1_output, args.output, device,
                    args.batch_size, args.limit, args.workers, args.cls_layers)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
