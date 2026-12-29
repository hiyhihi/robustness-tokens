"""Mean and sample standard deviation across seeds, preserving missing-run counts."""
import csv
from pathlib import Path

import numpy as np

from src.common import MODELS, PROTOCOL, read_json, run_dir, write_json
from src.attacks.features import recipe_of


def mean_sd(values):
    return {"n": len(values), "mean": float(np.mean(values)) if values else None,
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def summarize_runs(output, attack_target="t1"):
    output = Path(output)
    a1, c1 = {}, {}
    for model in MODELS:
        completed = []
        for seed in (0, 1, 2):
            folder = run_dir(output, model, seed)
            if not (folder / "metadata.json").exists():
                continue
            meta = read_json(folder / "metadata.json")
            if meta.get("complete") and meta.get("protocol") == PROTOCOL and (meta.get("task_budget_complete") or meta.get("official_a1")):
                with (folder / "training.csv").open(encoding="utf-8") as file:
                    logs = list(csv.DictReader(file))
                completed.append((seed, meta, logs[-1]))
        a1[model] = {"seeds": [seed for seed, _, _ in completed],
                     "complete": len(completed) == 3}
        recipes = sorted({recipe_of(meta) for _, meta, _ in completed})
        a1[model]["recipes"] = recipes
        a1[model]["mixed_recipes"] = len(recipes) > 1
        a1[model]["paper_complete"] = len(completed) == 3 and all(meta.get("paper_protocol_compliant") for _, meta, _ in completed)
        if len(recipes) > 1:
            completed = []  # Never average legacy and paper measurements.
        for key in ("train_seconds", "peak_memory_bytes"):
            a1[model][key] = mean_sd([meta[key] for _, meta, _ in completed if meta.get(key) is not None])
        for key in ("loss", "loss_inv", "loss_adv", "cos_inv", "cos_adv"):
            a1[model][f"final_{key}"] = mean_sd([float(log[key]) for _, _, log in completed])
    seed_summaries = []
    for seed in (0, 1, 2):
        folder = output / "c1_paper" / f"seed{seed}_t1"
        if (folder / "metadata.json").exists():
            meta = read_json(folder / "metadata.json")
            if meta.get("complete") and meta.get("schema") == "c1_paper_v2":
                seed_summaries.append(seed)
    c1 = {"seeds": seed_summaries, "complete": len(seed_summaries) == 3,
          "source": str(output / "c1_paper"),
          "note": "See the per-seed mechanism summaries under c1_paper/"}
    result = {"protocol": PROTOCOL, "a1": a1, "c1": c1,
              "complete_a1": all(m["complete"] for m in a1.values()),
              "complete_paper_a1": all(m["paper_complete"] for m in a1.values()),
              "note": "sd is sample SD across seeds (ddof=1); C1 uses c1_paper summaries"}
    write_json(output / "summary.json", result)
    print(f"Saved {output / 'summary.json'}; complete_a1={result['complete_a1']}; complete_c1={c1['complete']}")
