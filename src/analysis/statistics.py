"""A6 statistics (Section 4.6) from the per-image outputs saved by A3.

* McNemar (exact binomial, two-sided) on per-image correctness: +RT vs undefended.
  Undefined (n/a) when there is no discordant pair (b = c = 0).
* Paired bootstrap (1,000 image resamples, the same resample for both models) for the
  difference +RT - undefended in top-1 accuracy or dataset mIoU. Dataset mIoU is
  recomputed on every resample by summing per-image intersection/union (as mmseg).
* BCa bootstrap 95% CIs (bias-corrected and accelerated; acceleration from the
  leave-one-image-out jackknife). Dataset mIoU is a ratio of sums averaged over classes,
  so its bootstrap distribution is biased low and skewed; the percentile interval would
  inherit that bias, BCa corrects it. The bootstrap p-value inverts the same BCa
  interval, so "p < 0.05" and "the 95% CI excludes 0" always agree.
* Per-comparison summary over the 3 seeds (Delta range, largest p) for the text.
* CosSim (Table 4): the same CI / paired bootstrap on a per-image CSV from A2.

Only official, complete A3 runs are read (smoke runs are ignored), and every point
estimate is checked against the run's summary.json before any test is run.
"""
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()

SEEDS = (0, 1, 2)
N_BOOT = 1000
BOOT_SEED = 0
MODEL_ORDER = ["dinov2_vits14", "dinov2_vits14_reg", "dinov2_vitb14", "dinov2_vitb14_reg",
               "dinov2_vitl14", "dinov2_vitl14_reg", "deit3_base_patch16_224", "deit3_large_patch16_224"]

# (scenario of the +RT model, scenario of the undefended baseline, label)
COMPARISONS = {
    "cls": [("clean", "clean", "Clean (E-full)"),
            ("na", "na", "T1 NA-PGD-CE vs Attacked"),
            ("gb", "na", "T2 GB-PGD-CE vs Attacked"),
            ("adaptive", "na", "T3 A-PGD-CE vs Attacked"),
            ("aa_adaptive", "aa_undef", "T3 AutoAttack vs Attacked (AA)")],
    "seg": [("clean", "clean", "Clean (P-seg)"),
            ("na", "na", "T1 NA-PGD-CE vs Attacked"),
            ("gb", "na", "T2 GB-PGD-CE vs Attacked"),
            ("adaptive", "na", "T3 A-PGD-CE vs Attacked")],
}
UNDEFENDED = {"cls": ["clean", "na", "aa_undef"], "seg": ["clean", "na"]}
KIND = {"cls": "acc", "seg": "miou"}


# ----------------------------------------------------------------------------- tests
def mcnemar(baseline, defended):
    """Exact two-sided McNemar test on paired 0/1 correctness.

    b = undefended correct & +RT wrong, c = undefended wrong & +RT correct.
    p = min(1, 2 * P(X <= min(b, c))), X ~ Binomial(b + c, 1/2); computed in log space
    so that very small p-values do not underflow (log10_p stays exact).
    """
    baseline, defended = np.asarray(baseline).astype(bool), np.asarray(defended).astype(bool)
    if baseline.shape != defended.shape:
        raise ValueError("McNemar needs paired arrays of equal length")
    b = int((baseline & ~defended).sum())
    c = int((~baseline & defended).sum())
    n = b + c
    if n == 0:  # identical correctness on every image: the test is undefined, not p = 1
        return {"b": 0, "c": 0, "p": None, "log10_p": None, "chi2_cc": None}
    logs = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                     for i in range(min(b, c) + 1)])
    top = logs.max()
    log_tail = top + math.log(np.exp(logs - top).sum()) - n * math.log(2)
    log_p = min(0.0, math.log(2) + log_tail)
    return {"b": b, "c": c, "p": math.exp(log_p), "log10_p": log_p / math.log(10),
            "chi2_cc": (abs(b - c) - 1) ** 2 / n}


def _miou_rows(inter, union):
    """mmseg mIoU along the last axis: classes with union 0 are NaN and skipped."""
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = inter / union
    iou = np.where(union == 0, np.nan, iou)
    return np.nanmean(iou, axis=-1) * 100


def point(kind, values):
    """acc: 0/1 per image -> %; miou: (N, 3, C) I/U/area -> dataset mIoU %; mean: plain mean."""
    if kind == "miou":
        return float(_miou_rows(values[:, 0].sum(0), values[:, 1].sum(0)))
    return float(np.mean(values) * (100.0 if kind == "acc" else 1.0))


def count_blocks(n, n_boot=N_BOOT, seed=BOOT_SEED, block=100):
    """Bootstrap resamples as per-image multiplicities (rows sum to n), in blocks."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        size = min(block, n_boot - done)
        idx = rng.integers(0, n, size=(size, n))
        yield np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)
        done += size


def bootstrap(kind, arrays, n_boot=N_BOOT, seed=BOOT_SEED):
    """(n_boot, len(arrays)) metric values; every array uses the same image resample (paired)."""
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("Paired bootstrap needs arrays over the same images")
    arrays = [np.asarray(a, dtype=np.float64) for a in arrays]
    out = []
    for counts in count_blocks(n, n_boot, seed):
        cols = []
        for a in arrays:
            if kind == "miou":
                cols.append(_miou_rows(counts @ a[:, 0, :], counts @ a[:, 1, :]))
            else:
                cols.append(counts @ a / n * (100.0 if kind == "acc" else 1.0))
        out.append(np.stack(cols, axis=1))
    return np.concatenate(out)


def jackknife(kind, arrays):
    """(n, len(arrays)) leave-one-image-out metric values (vectorized)."""
    cols = []
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        n = len(a)
        if kind == "miou":
            total = a.sum(0)
            cols.append(_miou_rows(total[0][None] - a[:, 0], total[1][None] - a[:, 1]))
        else:
            cols.append((a.sum() - a) / (n - 1) * (100.0 if kind == "acc" else 1.0))
    return np.stack(cols, axis=1)


def percentile_interval(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(low), float(high)]


def bca(boot, estimate, jack):
    """BCa bias correction z0 and acceleration a (Efron 1987); (0, 0) gives the percentile method."""
    share = (np.sum(boot < estimate) + 0.5 * np.sum(boot == estimate)) / len(boot)
    share = min(max(share, 0.5 / len(boot)), 1 - 0.5 / len(boot))
    z0 = _NORMAL.inv_cdf(share)
    d = jack.mean() - jack
    denominator = 6 * float((d ** 2).sum()) ** 1.5
    a = float((d ** 3).sum()) / denominator if denominator > 0 else 0.0
    return z0, a


def _bca_level(alpha, z0, a):
    z = z0 + _NORMAL.inv_cdf(alpha)
    denominator = 1 - a * z
    if denominator <= 0:
        return 1.0 if z > 0 else 0.0
    return _NORMAL.cdf(z0 + z / denominator)


def bca_interval(boot, estimate, jack):
    if np.all(boot == boot[0]):
        return [float(boot[0]), float(boot[0])]
    z0, a = bca(boot, estimate, jack)
    levels = [_bca_level(0.025, z0, a), _bca_level(0.975, z0, a)]
    low, high = np.percentile(boot, [100 * levels[0], 100 * levels[1]])
    return [float(low), float(high)]


def bca_p(boot, estimate, jack, null=0.0):
    """Two-sided p of H0: theta = null, by inverting the BCa interval.

    None if every resample equals the null (no variation: the test is undefined);
    0.0 if no resample reaches the null (report as p < 1/n_boot).
    """
    if np.all(boot == null):
        return None
    share = (np.sum(boot < null) + 0.5 * np.sum(boot == null)) / len(boot)
    if share <= 0 or share >= 1:
        return 0.0
    z0, a = bca(boot, estimate, jack)
    w = _NORMAL.inv_cdf(share) - z0
    if 1 + a * w <= 0:
        return 0.0
    level = _NORMAL.cdf(w / (1 + a * w) - z0)
    return float(min(1.0, 2 * min(level, 1 - level)))


def single(kind, values, n_boot=N_BOOT, seed=BOOT_SEED):
    """Point value with its BCa (and, for reference, percentile) 95% CI."""
    boot = bootstrap(kind, [values], n_boot, seed)[:, 0]
    estimate = point(kind, values)
    jack = jackknife(kind, [values])[:, 0]
    return {"value": estimate, "ci95": bca_interval(boot, estimate, jack),
            "ci95_percentile": percentile_interval(boot)}


def paired(kind, baseline, defended, n_boot=N_BOOT, seed=BOOT_SEED):
    """Point values, difference defended - baseline, its BCa 95% CI and the matching p."""
    boot = bootstrap(kind, [baseline, defended], n_boot, seed)
    diff = boot[:, 1] - boot[:, 0]
    jack = jackknife(kind, [baseline, defended])
    jack_diff = jack[:, 1] - jack[:, 0]
    base, dfd = point(kind, baseline), point(kind, defended)
    estimate = dfd - base
    return {"undefended": base, "defended": dfd, "diff": estimate,
            "diff_ci95": bca_interval(diff, estimate, jack_diff),
            "diff_ci95_percentile": percentile_interval(diff),
            "bootstrap_p": bca_p(diff, estimate, jack_diff)}


# ----------------------------------------------------------------------------- A3 outputs
def official_runs(root):
    runs = {}
    for meta_path in sorted(Path(root).glob("*/*/*/metadata.json")):
        task, model, scenario = meta_path.parts[-4:-1]
        meta = json.loads(meta_path.read_text())
        if "_smoke" in scenario or not meta.get("complete") or not meta.get("official"):
            continue
        runs[(task, model, scenario)] = meta_path.parent
    return runs


def load_run(task, folder):
    """(ids, {variant: per-image values}); point estimates must match summary.json."""
    folder = Path(folder)
    if task == "cls":
        with (folder / "per_image.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        ids = np.array([int(r["image_id"]) for r in rows])
        variants = [k[:-len("_correct")] for k in rows[0] if k.endswith("_correct")]
        values = {v: np.array([int(r[f"{v}_correct"]) for r in rows], dtype=np.int8) for v in variants}
    else:
        data = np.load(folder / "per_image_stats.npz")
        ids = data["image_index"]
        values = {k: data[k] for k in data.files if k != "image_index"}
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"Duplicate image ids in {folder}")
    summary = json.loads((folder / "summary.json").read_text())["variants"]
    key = "top1" if task == "cls" else "miou"
    for v, x in values.items():
        if abs(point(KIND[task], x) - summary[v][key]) > 1e-6:
            raise ValueError(f"{folder}: {v} per-image values disagree with summary.json")
    return ids, values


def aligned(ids_a, values_a, ids_b, values_b):
    """Reorder two runs to the same image order; they must cover the same images."""
    if not np.array_equal(np.sort(ids_a), np.sort(ids_b)):
        raise ValueError("The two runs cover different images")
    return values_a[np.argsort(ids_a)], values_b[np.argsort(ids_b)]


def _model_key(item):
    task, model = item
    order = MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)
    return (task, order, model)


def analyze(root, n_boot=N_BOOT, seed=BOOT_SEED):
    runs = official_runs(root)
    cache = {}

    def load(task, model, scenario):
        key = (task, model, scenario)
        if key not in cache:
            cache[key] = load_run(task, runs[key])
        return cache[key]

    result = {"settings": {"results": str(root), "n_boot": n_boot, "bootstrap_seed": seed,
                           "ci": "BCa 95% (jackknife acceleration); percentile kept as *_percentile",
                           "mcnemar": "exact binomial, two-sided; p = None when b = c = 0",
                           "bootstrap_p": "two-sided, inverts the BCa interval; 0 means < 1/n_boot; "
                                          "None when every resampled difference is 0",
                           "pairing": "same images; image resample shared by both models"},
              "undefended_ci": [], "comparisons": []}
    for task, model in sorted({(t, m) for t, m, _ in runs}, key=_model_key):
        kind = KIND[task]
        for scenario in UNDEFENDED[task]:
            if (task, model, scenario) not in runs:
                continue
            _, values = load(task, model, scenario)
            if "undefended" not in values:
                continue
            x = values["undefended"]
            row = {"task": task, "model": model, "scenario": scenario, "metric": kind, "n": int(len(x))}
            row.update(single(kind, x, n_boot, seed))
            result["undefended_ci"].append(row)
        for defended_scenario, base_scenario, label in COMPARISONS[task]:
            if (task, model, defended_scenario) not in runs or (task, model, base_scenario) not in runs:
                continue
            ids_b, values_b = load(task, model, base_scenario)
            ids_d, values_d = load(task, model, defended_scenario)
            for s in SEEDS:
                variant = f"rt_seed{s}"
                if variant not in values_d:
                    continue
                base, dfd = aligned(ids_b, values_b["undefended"], ids_d, values_d[variant])
                row = {"task": task, "model": model, "comparison": label, "defended_scenario": defended_scenario,
                       "baseline_scenario": base_scenario, "seed": s, "metric": kind, "n": int(len(base))}
                row.update(paired(kind, base, dfd, n_boot, seed))
                if task == "cls":
                    row["mcnemar"] = mcnemar(base, dfd)
                result["comparisons"].append(row)
    result["summary"] = summarize(result["comparisons"])
    return result


def summarize(comparisons):
    """One row per (task, model, comparison) over the seeds: Delta range and the largest p.

    The text test is McNemar for classification and the paired bootstrap for segmentation.
    Seeds whose test is undefined (no discordant pair / no variation) are counted, not used.
    """
    groups = {}
    for r in comparisons:
        groups.setdefault((r["task"], r["model"], r["comparison"]), []).append(r)
    out = []
    for (task, model, comparison), rows in groups.items():
        defended = np.array([r["defended"] for r in rows])
        diffs = np.array([r["diff"] for r in rows])
        boot_p = [r["bootstrap_p"] for r in rows if r["bootstrap_p"] is not None]
        mc = [r["mcnemar"] for r in rows if r.get("mcnemar") and r["mcnemar"]["p"] is not None]
        worst = max(mc, key=lambda m: m["log10_p"]) if mc else None
        text_valid = len(mc) if task == "cls" else len(boot_p)
        out.append({
            "task": task, "model": model, "comparison": comparison, "seeds": [r["seed"] for r in rows],
            "n": rows[0]["n"], "undefended": rows[0]["undefended"],
            "defended_mean": float(defended.mean()),
            "defended_sd": float(defended.std(ddof=1)) if len(rows) > 1 else None,
            "diff_min": float(diffs.min()), "diff_max": float(diffs.max()), "diff_mean": float(diffs.mean()),
            "bootstrap_p_max": max(boot_p) if boot_p else None,
            "bootstrap_undefined_seeds": len(rows) - len(boot_p),
            "mcnemar_p_max": worst["p"] if worst else None,
            "mcnemar_log10_p_max": worst["log10_p"] if worst else None,
            "mcnemar_undefined_seeds": (len(rows) - len(mc)) if task == "cls" else None,
            "text_test": "McNemar" if task == "cls" else "paired bootstrap",
            "text_valid_seeds": text_valid})
    return out


# ----------------------------------------------------------------------------- CosSim (A2)
def cossim(csv_path, baseline, n_boot=N_BOOT, seed=BOOT_SEED):
    """Per-image CosSim CSV (image_id + one column per setting): CI of each mean and
    paired bootstrap of every column minus ``baseline``. Rows with any NaN are dropped."""
    with Path(csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    columns = [k for k in rows[0] if k != "image_id"]
    if baseline not in columns:
        raise ValueError(f"Baseline column {baseline!r} not in {columns}")
    data = {c: np.array([float(r[c]) for r in rows]) for c in columns}
    keep = np.all([np.isfinite(v) for v in data.values()], axis=0)
    data = {c: v[keep] for c, v in data.items()}
    result = {"settings": {"csv": str(csv_path), "baseline": baseline, "n_boot": n_boot,
                           "bootstrap_seed": seed, "n": int(keep.sum()), "dropped": int((~keep).sum())},
              "ci": [], "paired": []}
    for c in columns:
        row = {"column": c}
        row.update(single("mean", data[c], n_boot, seed))
        result["ci"].append(row)
    for c in columns:
        if c != baseline:
            row = {"column": c}
            row.update(paired("mean", data[baseline], data[c], n_boot, seed))
            result["paired"].append(row)
    return result


# ----------------------------------------------------------------------------- output
NA_MCNEMAR = "n/a (no discordant pairs)"
NA_BOOTSTRAP = "n/a (Δ = 0 in every resample)"


def fmt_p(p, log10_p=None, n_boot=None, undefined="n/a"):
    if p is None:
        return undefined
    if n_boot is not None and p == 0:
        return f"< {1 / n_boot:.3g}"
    if log10_p is not None and p < 1e-4:
        exponent = math.floor(log10_p)
        return f"{10 ** (log10_p - exponent):.1f}e{exponent}"
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}"


def _ci(ci, digits=2):
    return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def text_fragment(s, n_boot):
    """Ready-to-paste wording: Delta range over seeds and the largest p of the text test."""
    k, valid = len(s["seeds"]), s["text_valid_seeds"]
    unit = "points" if s["task"] == "cls" else "mIoU"
    lo, hi = s["diff_min"], s["diff_max"]
    delta = f"{lo:+.1f}" if f"{lo:+.1f}" == f"{hi:+.1f}" else f"{lo:+.1f} to {hi:+.1f}"
    if valid == 0:
        return (f"Δ = {delta} {unit} on all {k} seeds; {s['text_test']} undefined "
                f"({'identical per-image correctness' if s['task'] == 'cls' else 'no variation'})")
    if s["task"] == "cls":
        p = f"McNemar p ≤ {fmt_p(s['mcnemar_p_max'], s['mcnemar_log10_p_max'])}"
    else:
        worst = s["bootstrap_p_max"]
        p = f"bootstrap p {'< ' + format(1 / n_boot, '.3g') if worst == 0 else '≤ ' + fmt_p(worst)}"
    note = "" if valid == k else f"; {k - valid} seed(s) n/a"
    return f"Δ = {delta} {unit} ({k} seeds), {p} for each seed{note}"


def markdown(result):
    n_boot = result["settings"]["n_boot"]
    lines = ["# A6 statistics (Section 4.6)", "",
             f"Bootstrap: {n_boot} image resamples (seed {result['settings']['bootstrap_seed']}); "
             "**95% CIs are BCa** (bias-corrected and accelerated, acceleration from the leave-one-image-out "
             "jackknife). Dataset mIoU is a ratio of sums averaged over classes, so its bootstrap distribution "
             "is biased low and skewed; the plain percentile interval inherits that bias (shown for reference "
             "in the undefended table), BCa corrects it. The bootstrap p-value inverts the same BCa interval "
             "(p < 0.05 exactly when the 95% CI excludes 0); its resolution is 1/n_boot.", "",
             "McNemar: exact binomial, two-sided; b = undefended correct & +RT wrong, c = undefended wrong & "
             f"+RT correct. When b = c = 0 the test is undefined and reported as {NA_MCNEMAR}.", "",
             "Metric: cls top-1 %, seg dataset mIoU %. Δ = +RT − undefended.", "",
             "## Summary over seeds (for the text)", "",
             "Text test: McNemar for classification, paired bootstrap for segmentation; "
             "the p shown is the largest over the seeds.", "",
             "| Task | Model | Comparison | Undef. | +RT (mean ± s.d.) | Δ range | Text |",
             "|---|---|---|---|---|---|---|"]
    for s in result.get("summary", []):
        sd = f" ± {s['defended_sd']:.1f}" if s["defended_sd"] is not None else ""
        lines.append(f"| {s['task']} | {s['model']} | {s['comparison']} | {s['undefended']:.1f} | "
                     f"{s['defended_mean']:.1f}{sd} | {s['diff_min']:+.1f} … {s['diff_max']:+.1f} | "
                     f"{text_fragment(s, n_boot)} |")
    lines += ["", "## Undefended (single run): 95% bootstrap CI", "",
              "| Task | Model | Scenario | n | Value | 95% CI (BCa) | 95% CI (percentile, reference) |",
              "|---|---|---|---|---|---|---|"]
    for r in result["undefended_ci"]:
        lines.append(f"| {r['task']} | {r['model']} | {r['scenario']} | {r['n']} | {r['value']:.2f} | "
                     f"{_ci(r['ci95'])} | {_ci(r['ci95_percentile'])} |")
    lines += ["", "## +RT vs undefended (per seed)", "",
              "| Task | Model | Comparison | Seed | n | Undef. | +RT | Δ | 95% CI (Δ, BCa) | p (bootstrap) | McNemar b / c | p (McNemar) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in result["comparisons"]:
        m = r.get("mcnemar")
        mc = f"{m['b']} / {m['c']} | {fmt_p(m['p'], m['log10_p'], undefined=NA_MCNEMAR)}" if m else "– | –"
        lines.append(f"| {r['task']} | {r['model']} | {r['comparison']} | {r['seed']} | {r['n']} | "
                     f"{r['undefended']:.2f} | {r['defended']:.2f} | {r['diff']:+.2f} | {_ci(r['diff_ci95'])} | "
                     f"{fmt_p(r['bootstrap_p'], n_boot=n_boot, undefined=NA_BOOTSTRAP)} | {mc} |")
    return "\n".join(lines) + "\n"


def cossim_markdown(result):
    s = result["settings"]
    lines = [f"# CosSim statistics ({s['csv']})", "",
             f"n = {s['n']} images ({s['dropped']} dropped), {s['n_boot']} resamples, BCa 95% CI, "
             f"baseline `{s['baseline']}`.", "",
             "| Column | Mean | 95% CI (BCa) |", "|---|---|---|"]
    lines += [f"| {r['column']} | {r['value']:.4f} | {_ci(r['ci95'], 4)} |" for r in result["ci"]]
    lines += ["", "| Column − baseline | Δ | 95% CI (Δ, BCa) | p (bootstrap) |", "|---|---|---|---|"]
    lines += [f"| {r['column']} | {r['diff']:+.4f} | {_ci(r['diff_ci95'], 4)} | "
              f"{fmt_p(r['bootstrap_p'], n_boot=s['n_boot'], undefined=NA_BOOTSTRAP)} |"
              for r in result["paired"]]
    return "\n".join(lines) + "\n"


def write(output, stem, result, text):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{stem}.json").write_text(json.dumps(result, indent=1))
    (output / f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("a3", help="McNemar / paired bootstrap / CIs from official A3 runs")
    a.add_argument("--results", type=Path, default=Path("results/a3"))
    c = sub.add_parser("cossim", help="CI and paired bootstrap for a per-image CosSim CSV (A2)")
    c.add_argument("--csv", type=Path, required=True)
    c.add_argument("--baseline", required=True, help="Column used as the undefended baseline")
    for s in (a, c):
        s.add_argument("--output", type=Path, default=Path("results/a6"))
        s.add_argument("--n-boot", type=int, default=N_BOOT)
        s.add_argument("--seed", type=int, default=BOOT_SEED)
    args = p.parse_args()
    if args.command == "a3":
        result = analyze(args.results, args.n_boot, args.seed)
        write(args.output, "stats", result, markdown(result))
    else:
        result = cossim(args.csv, args.baseline, args.n_boot, args.seed)
        write(args.output, f"cossim_{args.csv.stem}", result, cossim_markdown(result))


if __name__ == "__main__":
    main()
