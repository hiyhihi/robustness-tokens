"""C1 v2: filename-verified E1, CLS curves, attention controls and Table8 correlation.

Evaluation uses Eq.1/2, independently of the saved A1 training recipe.
The A1 recipe and any deviations remain recorded, never silently rewritten.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn.functional import cosine_similarity
from torch.utils.data import DataLoader

from src.data.transforms import normalize, unnormalize
from src.analysis.controls import CONFIGS, controls, file_hash, use_tokens
from src.analysis.probes import CLSProbe, PaperAttentionProbe
from src.common import digest, environment, load_trained, read_json, seed_all, write_json
from src.data.imagenet import subset_from_manifest
from src.attacks.features import pooled, feature_pgd, recipe_of

VERSION = "c1_paper_v2"
FIELDS = ["sample_index", "config", "layer", "cls_clean", "cls_adv", "activation_gap", "gap_reduction",
          "cossim", "attention_rt_clean", "attention_rt_adv", "attention_patch_clean", "attention_patch_adv",
          "attention_register_clean", "attention_register_adv"]
BLOCK_FIELDS = ["sample_index", "block_from", "cossim", "delta_cossim", "clean_cossim_to_unblocked"]


def _measure(model, images, adversarial, topk, verify=False):
    with torch.no_grad():
        reference = pooled(model, images) if verify else None
        with CLSProbe(model) as activation, PaperAttentionProbe(model, topk=topk) as attention:
            clean_features = pooled(model, images)
            clean_activation, clean_attention = dict(activation.values), dict(attention.values)
            adv_features = pooled(model, adversarial)
            adv_activation, adv_attention = dict(activation.values), dict(attention.values)
        if verify and not torch.allclose(reference, clean_features, atol=2e-4, rtol=2e-4):
            raise RuntimeError("Explicit C1 attention differs from original backbone forward")
    return clean_features, adv_features, clean_activation, adv_activation, clean_attention, adv_attention


def _writer(path, fields):
    file = Path(path).open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(file, fields)
    writer.writeheader()
    return file, writer


def _stats(matrix, keys, rng, repeats):
    values = np.asarray(matrix, dtype=float)
    if len(values) < 2 or repeats < 1 or not np.isfinite(values).all():
        raise ValueError("C1 confidence intervals need finite observations and positive bootstrap repeats")
    means = np.empty((repeats, len(keys)))
    for start in range(0, repeats, 32):
        stop = min(start + 32, repeats)
        indices = rng.integers(0, len(values), (stop-start, len(values)))
        means[start:stop] = values[indices].mean(1)
    return {key: {"mean": float(values[:, i].mean()),
                  "ci95": np.quantile(means[:, i], [.025, .975]).tolist(), "n": len(values)}
            for i, key in enumerate(keys)}


def _read_csv(path):
    with Path(path).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize_paper(folder, seed, repeats=1000, correlation_layer=12):
    folder = Path(folder)
    rows, blocked, register = (_read_csv(folder / name) for name in ("samples.csv", "blocking.csv", "register_attention.csv"))
    group = defaultdict(list)
    identities = set()
    for row in rows:
        identity = (row["config"], int(row["layer"]), int(row["sample_index"]))
        if identity in identities:
            raise ValueError("Duplicate C1 sample/config/layer row")
        identities.add(identity)
        group[(row["config"], row["layer"])].append(row)
    layers = sorted({int(row["layer"]) for row in rows})
    if correlation_layer-1 not in layers:
        raise ValueError("Correlation layer is outside the backbone")
    expected = {(name, layer, sample) for name in CONFIGS for layer in layers for sample in range(1000)}
    if identities != expected:
        raise ValueError("Incomplete C1: need 1,000 paired samples for every config and layer")
    rng = np.random.default_rng(seed)
    summary = {"schema": VERSION, "configurations": {}, "blocking": {}, "register": {},
               "bootstrap_repeats": repeats, "correlation_layer_one_based": correlation_layer,
               "gap_definition": "abs(max_abs_CLS_adv - max_abs_CLS_clean), post-block before final norm",
               "cosine_definition": "Eq.1: mean-pooled patches of undefended clean vs configured adversarial output"}
    provenance = read_json(folder / "metadata.json") if (folder / "metadata.json").exists() else {}
    summary["topk_patches"] = provenance.get("topk_patches", 10)
    summary["register_count"] = provenance.get("register_count", 4)
    keys = FIELDS[3:]
    for name in CONFIGS:
        summary["configurations"][name] = {"kappa": CONFIGS[name][0], "layers": {}}
        for layer in layers:
            samples = group[(name, str(layer))]
            summary["configurations"][name]["layers"][str(layer)] = _stats(
                [[float(row[key]) for key in keys] for row in samples], keys, rng, repeats)
    for row_name, data, axis, wanted, fields in (
        ("blocking", blocked, "block_from", set(range(len(layers)+1)), BLOCK_FIELDS[2:]),
        ("register", register, "layer", set(layers), ["attention_register_clean", "attention_register_adv", "attention_patch_clean", "attention_patch_adv"])):
        observed = [(int(row[axis]), int(row["sample_index"])) for row in data]
        expected = {(k, i) for k in wanted for i in range(1000)}
        if len(observed) != len(expected) or set(observed) != expected:
            raise ValueError(f"Incomplete/duplicated {row_name} measurements")
        for k in sorted(wanted):
            selected = [row for row in data if int(row[axis]) == k]
            summary[row_name][str(k)] = _stats([[float(row[key]) for key in fields] for row in selected], fields, rng, repeats)
    points = []
    for name in CONFIGS:
        layer = summary["configurations"][name]["layers"][str(correlation_layer-1)]
        points.append({"config": name, "gap_reduction": layer["gap_reduction"]["mean"], "cossim": layer["cossim"]["mean"]})
    x, y = ([point[key] for point in points] for key in ("gap_reduction", "cossim"))
    valid = np.ptp(x) > 0 and np.ptp(y) > 0
    rho, pvalue = spearmanr(x, y) if valid else (None, None)
    summary["spearman_across_configurations"] = {"rho": float(rho) if valid else None,
        "pvalue": float(pvalue) if valid else None, "n_configurations": len(points), "points": points,
        "note": "One point per UNIQUE Table8 configuration; k10/full duplicated row is counted once; descriptive dependent configurations"}
    write_json(folder / "summary.json", summary)
    plot_paper(summary, folder)
    return summary


def plot_paper(summary, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(folder)
    variants = summary["configurations"]
    layers = sorted(int(key) for key in variants["full"]["layers"])
    xs = np.asarray(layers) + 1

    def band(ax, statistics, label, linestyle="-", color=None):
        mean = [s["mean"] for s in statistics]
        line, = ax.plot(xs, mean, label=label, linestyle=linestyle, color=color)
        ax.fill_between(xs, [s["ci95"][0] for s in statistics], [s["ci95"][1] for s in statistics], alpha=.15, color=line.get_color())

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{extension}", dpi=300)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for axis, name in zip(axes, ("undefended", "full")):
        for field, label, style, color in (("cls_clean", "Clean", "-", "tab:blue"), ("cls_adv", "T1 adversarial", "--", "tab:orange")):
            band(axis, [variants[name]["layers"][str(k)][field] for k in layers], label, style, color)
        axis.set(xlabel="Transformer layer", title="Without RT" if name == "undefended" else "With RT (kappa=10)", ylabel="Max absolute CLS activation")
        axis.set_xticks(xs)
        axis.legend(fontsize=8)
    save(fig, "figure2")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for name, field, label, color in (("full", "attention_rt", "RT (10), DINOv2-B+RT", "tab:blue"),
                               ("full", "attention_patch", f"Top-norm patches ({summary['topk_patches']}), DINOv2-B+RT", "tab:orange")):
        for kind, style in (("clean", "-"), ("adv", "--")):
            band(axes[0], [variants[name]["layers"][str(k)][f"{field}_{kind}"] for k in layers], f"{label}, {kind}", style, color)
    for kind, style in (("clean", "-"), ("adv", "--")):
        band(axes[0], [summary["register"][str(k)][f"attention_register_{kind}"] for k in layers], f"Registers ({summary['register_count']}), B+reg, {kind}", style, "tab:green")
    axes[0].set(xlabel="Transformer layer", ylabel="Attention fraction", title="(a) Attention sinks")
    axes[0].legend(fontsize=6)
    axes[0].set_xticks(xs)
    ks = sorted(int(k) for k in summary["blocking"])
    stats = [summary["blocking"][str(k)]["cossim"] for k in ks]
    means = np.asarray([s["mean"] for s in stats])
    bounds = np.asarray([s["ci95"] for s in stats]).T
    axes[1].errorbar(np.arange(len(ks)), means, yerr=np.maximum(0, np.vstack((means-bounds[0], bounds[1]-means))), capsize=2)
    axes[1].set_xticks(np.arange(len(ks)), [str(k+1) if k < len(layers) else "None" for k in ks])
    axes[1].set(xlabel="Block RT keys from layer k onward", ylabel="T1 CosSim (Eq.1)", title="(b) RT masking intervention")
    correlation = summary["spearman_across_configurations"]
    for point, marker in zip(correlation["points"], ("o", "s", "^", "v", "D", "P", "X", "*")):
        axes[2].scatter(point["gap_reduction"], point["cossim"], s=35, marker=marker, label=point["config"])
    axes[2].legend(fontsize=7, loc="best", ncol=2)
    rho, p = correlation["rho"], correlation["pvalue"]
    axes[2].set(xlabel=f"CLS gap reduction (layer {summary['correlation_layer_one_based']})",
                ylabel="T1 CosSim (Eq.1)", title=f"(c) Table8 configs: rho={rho:.3f}, p={p:.3g}" if rho is not None else "(c) Undefined rank correlation")
    save(fig, "figure6")
    fig, axis = plt.subplots(figsize=(7, 4))
    for name in ("undefended", "random", "inv_only", "full"):
        band(axis, [variants[name]["layers"][str(k)]["activation_gap"] for k in layers], name)
    axis.set(xlabel="Transformer layer", ylabel="Absolute clean-adversarial CLS gap", title="C1 activation controls (95% image bootstrap CI)")
    axis.set_xticks(xs)
    axis.legend()
    save(fig, "activation_controls")


def run_paper_mechanism(val_dataset, output, device, seed=0, workers=0, batch_size=4,
                        repeats=1000, attack_steps=30, attack_alpha=1/255, attack_epsilon=8/255,
                        topk=10, correlation_layer=12, prepare_controls=False, train_dataset=None,
                        configs=None, overwrite=False):
    if (batch_size < 1 or not 1 <= topk <= 256 or repeats < 1 or attack_steps < 1
            or not math.isfinite(attack_alpha) or not math.isfinite(attack_epsilon)
            or attack_alpha <= 0 or attack_epsilon < 0):
        raise ValueError("batch size, top-k and bootstrap repeats must be positive")
    seed_all(seed)
    output = Path(output)
    model, trained = load_trained(output, "dinov2_vitb14", seed, device=device)
    model.model.requires_grad_(False)
    subset, manifest_hash = subset_from_manifest(val_dataset, output / "manifests/mechanism_paper.json", "val", 1000)
    from src.analysis.mechanism_data import e1_id
    paths = [val_dataset.records[i]["source_path"] if hasattr(val_dataset, "records")
             else val_dataset.samples[i][0] for i in subset.indices]
    identities = [e1_id(path) for path in paths]
    if None in identities or len(set(identities)) != 1000:
        raise ValueError("C1 v2 needs 1,000 distinct filename-verified E1 images")
    layers = len(model.model.blocks)
    if not 1 <= correlation_layer <= layers:
        raise ValueError("Correlation layer outside the backbone")
    tokens, provenance = controls(model, trained, output, seed, train_dataset, workers, prepare_controls, configs, device)
    files = [Path(__file__).with_name(name)
             for name in ("mechanism.py", "mechanism_data.py", "controls.py", "probes.py")]
    files.append(Path(__file__).parents[1] / "attacks/features.py")
    signature = {"schema": VERSION, "seed": seed, "batch_size": batch_size, "training": trained, "controls": provenance,
                 "manifest_sha256": manifest_hash, "attack": {"steps": attack_steps, "alpha": attack_alpha,
                 "epsilon": attack_epsilon, "random_start": True, "restarts": 1, "early_stop": False,
                 "objective": "Eq.2 pure cosine of mean-pooled patches; no image MSE", "target": "undefended backbone (T1)"},
                 "topk_patches": topk, "register_count": 4, "correlation_layer": correlation_layer, "bootstrap_repeats": repeats,
                 "code_sha256": digest({p.name: file_hash(p) for p in files}),
                 "activation": "post-block max absolute CLS coordinate, before final norm",
                 "gap": "absolute difference of per-image clean/adversarial CLS maxima",
                 "gap_reduction": "paired undefended gap minus configured gap",
                 "attention": "sum selected keys, mean heads and CLS+patch queries; top patches by pre-block L2 norm",
                 "cosine": "Eq.1: undefended clean pooled patches versus configured adversarial pooled patches",
                 "register_comparator": "official DINOv2-B+reg; RT disabled; its own T1 perturbations",
                 "environment": environment(device)}
    folder = output / "c1_paper" / f"seed{seed}_t1"
    if (folder / "metadata.json").exists() and not overwrite:
        saved = read_json(folder / "metadata.json")
        if saved.get("complete") and saved.get("signature_sha256") == digest(signature):
            artifacts = saved.get("artifacts_sha256", {})
            if artifacts and all((folder / name).is_file() and file_hash(folder / name) == checksum for name, checksum in artifacts.items()):
                print(f"C1 v2 seed {seed}: complete, verified; skipping", flush=True)
                return folder
        raise FileExistsError(f"Partial, changed or stale C1 v2: {folder}. Inspect it or pass --overwrite-c1; A1/legacy C1 are untouched.")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {**signature, "signature_sha256": digest(signature), "complete": False,
                "training_recipe": recipe_of(trained),
                "training_caveat": ("A1 reports paper-protocol training; inspect its manifest and environment."
                    if trained.get("paper_protocol_compliant") else "A1 training math/parameters verified. Data uses the requested lightweight streaming selection, not global uniform sampling; disclose this selection."),
                "e1_subset": read_json(output / "manifests/mechanism_paper.json")}
    write_json(folder / "metadata.json", metadata)
    from src.models.utils import get_model
    register_model = get_model(name="dinov2_vitb14_reg", n_rtokens=0).to(device).eval()
    if getattr(register_model.model, "num_register_tokens", 0) != 4:
        raise ValueError("Official DINOv2-B+reg comparator must have four register tokens")
    register_model.enable_robust = False
    register_model.requires_grad_(False)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=workers)
    sample_file, sample_writer = _writer(folder / "samples.csv", FIELDS)
    block_file, block_writer = _writer(folder / "blocking.csv", BLOCK_FIELDS)
    reg_fields = ["sample_index", "layer", "attention_register_clean", "attention_register_adv", "attention_patch_clean", "attention_patch_adv"]
    reg_file, reg_writer = _writer(folder / "register_attention.csv", reg_fields)
    offset = 0
    try:
        for images, _ in loader:
            images = images.to(device)
            seed_all(seed * 100000 + offset)
            with use_tokens(model, None):
                adversarial = feature_pgd(model, images, attack_steps, attack_alpha, attack_epsilon)
                with torch.no_grad():
                    clean_target = pooled(model, images).detach()
            undef_gaps, full_cos, full_clean = {}, None, None
            for name, token in tokens.items():
                with use_tokens(model, token):
                    clean, adv, ac, aa, mc, ma = _measure(model, images, adversarial, topk, verify=offset == 0)
                    cosine = cosine_similarity(clean_target, adv, dim=-1).detach().cpu()
                    if name == "full":
                        full_cos, full_clean = cosine, clean.detach()
                    for layer in range(layers):
                        gap = (aa[layer] - ac[layer]).abs()
                        if name == "undefended":
                            undef_gaps[layer] = gap
                        reduction = undef_gaps[layer] - gap
                        for j in range(len(images)):
                            sample_writer.writerow({"sample_index": offset+j, "config": name, "layer": layer,
                                "cls_clean": ac[layer][j].item(), "cls_adv": aa[layer][j].item(),
                                "activation_gap": gap[j].item(), "gap_reduction": reduction[j].item(), "cossim": cosine[j].item(),
                                **{f"attention_{field}_{kind}": source[layer][field][j].item()
                                   for kind, source in (("clean", mc), ("adv", ma)) for field in ("rt", "patch", "register")}})
            with use_tokens(model, tokens["full"]), torch.no_grad():
                for k in range(layers+1):
                    with PaperAttentionProbe(model, block_from=k, record=False):
                        clean_k, adv_k = pooled(model, images), pooled(model, adversarial)
                    cosine = cosine_similarity(clean_target, adv_k, dim=-1).cpu()
                    drift = cosine_similarity(full_clean, clean_k, dim=-1).cpu()
                    for j in range(len(images)):
                        block_writer.writerow(dict(zip(BLOCK_FIELDS, [offset+j, k, cosine[j].item(),
                            (cosine[j]-full_cos[j]).item(), drift[j].item()])))
            seed_all(10000000 + seed * 100000 + offset)
            reg_adv = feature_pgd(register_model, images, attack_steps, attack_alpha, attack_epsilon)
            _, _, _, _, mc, ma = _measure(register_model, images, reg_adv, topk, verify=offset == 0)
            for layer in range(layers):
                for j in range(len(images)):
                    reg_writer.writerow({"sample_index": offset+j, "layer": layer,
                        **{f"attention_{field}_{kind}": source[layer][field][j].item()
                           for kind, source in (("clean", mc), ("adv", ma)) for field in ("register", "patch")}})
            offset += len(images)
            for file in (sample_file, block_file, reg_file):
                file.flush()
            print(f"C1 v2 seed={seed}: {offset}/1000 images; 8 Table8 configurations + register comparator", flush=True)
    finally:
        for file in (sample_file, block_file, reg_file):
            file.close()
    summarize_paper(folder, seed, repeats, correlation_layer)
    names = ["samples.csv", "blocking.csv", "register_attention.csv", "summary.json",
             *[f"{name}.{ext}" for name in ("figure2", "figure6", "activation_controls") for ext in ("png", "pdf")]]
    metadata.update(complete=True, artifacts_sha256={name: file_hash(folder / name) for name in names})
    write_json(folder / "metadata.json", metadata)
    print(f"C1 v2 saved: {folder}", flush=True)
    return folder


def _verified_metadata(folder):
    metadata = read_json(Path(folder) / "metadata.json")
    if metadata.get("schema") != VERSION or not metadata.get("complete"):
        raise ValueError(f"Not a complete C1 v2 run: {folder}")
    hashes = metadata.get("artifacts_sha256", {})
    required = {"samples.csv", "blocking.csv", "register_attention.csv", "summary.json"}
    if not required.issubset(hashes) or any(file_hash(Path(folder) / name) != checksum for name, checksum in hashes.items()):
        raise ValueError(f"C1 v2 artifact checksum mismatch: {folder}")
    return metadata


def replot_paper(output, seed=0, repeats=1000, correlation_layer=12):
    """Recompute summaries/figures from verified raw v2 CSV, without a GPU."""
    folder = Path(output) / "c1_paper" / f"seed{seed}_t1"
    metadata = _verified_metadata(folder)
    summarize_paper(folder, seed, repeats, correlation_layer)
    # Keep measurement provenance fixed; plotting choices have their own record.
    metadata["postprocessing"] = {"bootstrap_repeats": repeats, "correlation_layer_one_based": correlation_layer,
                                 "note": "Correlation layer is a declared analysis choice; avoid selecting it by rho/p"}
    metadata["artifacts_sha256"] = {name: file_hash(folder / name) for name in metadata["artifacts_sha256"]}
    write_json(folder / "metadata.json", metadata)
    print(f"Replotted C1 v2 from raw CSV: {folder}")


def aggregate_paper(output, seeds=(0, 1, 2), repeats=1000):
    """Average paired images across fixed seeds; image-bootstrap CI and separate seed SD.

    This does not pool p-values or pretend that 3,000 correlated image/seed rows
    are independent. Spearman uses the eight configuration means, once each.
    """
    output = Path(output)
    seeds = list(seeds)
    if len(set(seeds)) != 3 or set(seeds) != {0, 1, 2}:
        raise ValueError("Final C1 aggregate requires exactly seeds 0, 1, 2")
    sources, summaries, metadata = [], [], []
    for seed in seeds:
        folder = output / "c1_paper" / f"seed{seed}_t1"
        meta = _verified_metadata(folder)
        current = read_json(output / "a1/dinov2_vitb14" / f"seed{seed}" / "kappa10/metadata.json")
        if (not current.get("complete") or current.get("tokens_sha256") != meta["training"]["tokens_sha256"]
                or file_hash(output / "a1/dinov2_vitb14" / f"seed{seed}" / "kappa10/rtokens.pt") != current.get("tokens_sha256")):
            raise ValueError(f"C1 seed {seed} is stale relative to A1")
        for config, source in meta["controls"].items():
            if source.get("tokens") and file_hash(source["tokens"]) != source.get("tokens_sha256"):
                raise ValueError(f"C1 control {config} seed {seed} changed after measurement")
        sources.append(folder)
        metadata.append(meta)
        summaries.append(read_json(folder / "summary.json"))
    keys = ("schema", "manifest_sha256", "attack", "topk_patches", "correlation_layer", "activation", "gap", "gap_reduction", "cosine", "code_sha256")
    if len({digest({key: meta[key] for key in keys}) for meta in metadata}) != 1:
        raise ValueError("Cannot aggregate seeds with different data/measurement protocols")
    if len({s["correlation_layer_one_based"] for s in summaries}) != 1:
        raise ValueError("Postprocessed seeds have different correlation layers")
    for config in CONFIGS:
        if config == "undefended":
            continue
        training = [meta["controls"][config]["training"] for meta in metadata]
        settings = ("model", "kappa", "objective", "steps", "train_images", "attack", "cosine_dim", "precision", "batch_size", "optimizer", "lr")
        if len({digest({key: m.get(key, "full" if key == "objective" else None) for key in settings}) for m in training}) != 1:
            raise ValueError(f"Control {config} training settings differ across seeds")
    folder = output / "c1_paper/aggregate"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "metadata.json", {"schema": VERSION, "complete": False, "seeds": seeds,
                                         "topk_patches": metadata[0]["topk_patches"], "register_count": 4})
    for name, identities in (("samples.csv", ["sample_index", "config", "layer"]),
                             ("blocking.csv", ["sample_index", "block_from"]),
                             ("register_attention.csv", ["sample_index", "layer"])):
        maps = []
        for source in sources:
            raw = _read_csv(source / name)
            indexed = {tuple(row[key] for key in identities): row for row in raw}
            if len(indexed) != len(raw):
                raise ValueError(f"Duplicate rows: {source / name}")
            maps.append(indexed)
        if any(set(mapping) != set(maps[0]) for mapping in maps[1:]):
            raise ValueError(f"Seeds do not share paired measurements: {name}")
        fields = list(next(iter(maps[0].values())))
        file, writer = _writer(folder / name, fields)
        with file:
            for identity, row in maps[0].items():
                writer.writerow({key: row[key] if key in identities else
                                 math.fsum(float(mapping[identity][key]) for mapping in maps) / 3
                                 for key in fields})
    summary = summarize_paper(folder, 0, repeats, summaries[0]["correlation_layer_one_based"])
    seed_statistics = {}
    for config in CONFIGS:
        seed_statistics[config] = {}
        for layer, fields in summaries[0]["configurations"][config]["layers"].items():
            seed_statistics[config][layer] = {}
            for field in fields:
                values = [s["configurations"][config]["layers"][layer][field]["mean"] for s in summaries]
                seed_statistics[config][layer][field] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "n_seeds": 3}
    summary["seed_statistics"] = seed_statistics
    for section in ("blocking", "register"):
        summary[section+"_seed_statistics"] = {}
        for k, fields in summaries[0][section].items():
            summary[section+"_seed_statistics"][k] = {}
            for field in fields:
                values = [s[section][k][field]["mean"] for s in summaries]
                summary[section+"_seed_statistics"][k][field] = {"mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)), "n_seeds": 3}
    summary["per_seed_spearman"] = {str(seed): s["spearman_across_configurations"] for seed, s in zip(seeds, summaries)}
    summary["aggregation"] = "Average paired images over three fixed seeds, then bootstrap 1000 image identities; CI is conditional on these seeds, not seed SD"
    write_json(folder / "summary.json", summary)
    names = [p.name for p in folder.iterdir() if p.suffix in (".csv", ".png", ".pdf") or p.name == "summary.json"]
    write_json(folder / "metadata.json", {"schema": VERSION, "complete": True, "seeds": seeds,
        "sources": [{"path": str(source.resolve()), "metadata_sha256": file_hash(source / "metadata.json")} for source in sources],
        "manifest_sha256": metadata[0]["manifest_sha256"], "attack": metadata[0]["attack"],
        "topk_patches": metadata[0]["topk_patches"], "register_count": 4,
        "aggregation": summary["aggregation"], "artifacts_sha256": {name: file_hash(folder / name) for name in names},
        "training_caveat": metadata[0]["training_caveat"]})
    correlation = summary["spearman_across_configurations"]
    print(f"C1 v2 aggregate saved: {folder}; Spearman over {correlation['n_configurations']} configs: rho={correlation['rho']}, p={correlation['pvalue']}")
    return folder
