"""Table 4/6 and Figure 3/7 exports from completed A2/A4 runs."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common import read_json, write_json


def report(output, task):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(output) / task
    runs = []
    for path in sorted(root.glob("*/metadata.json")):
        meta = read_json(path)
        if meta.get("complete") and meta.get("task") == task:
            runs.append((path.parent, meta, read_json(path.parent / "summary.json")))
    if not runs:
        raise ValueError(f"No completed {task.upper()} runs under {root}")
    table, figure = (4, 3) if task == "a2" else (6, 7)
    rows = []
    for folder, meta, summary in runs:
        for attack, result in summary.items():
            for scenario, metric in result["aggregate"].items():
                rows.append({"model": meta["model"], "attack": attack, "scenario": scenario,
                             **metric, "official": meta["official"], "n_images": meta["n_images"]})
    with (root / f"table{table}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / f"table{table}.json", rows)
    lines = [f"# Table {table}: {task.upper()}", "", "Cosine similarity; sample s.d. across token seeds.",
             "Undefended is a single attack run; its seed s.d. is undefined.", "",
             "| Model | Attack | Setting | Mean | s.d. | Seeds | Images | Official |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sd = f"{r['sd']:.5f}" if r["sd"] is not None else "n/a"
        lines.append(f"| {r['model']} | {r['attack']} | {r['scenario']} | {r['mean']:.5f} | "
                     f"{sd} | {r['n_seeds']} | {r['n_images']} | {r['official']} |")
    (root / f"table{table}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if task == "a2":
        fig, ax = plt.subplots(figsize=(max(7, len(runs) * 1.2), 4.5))
        for offset, scenario in enumerate(("undefended", "t1", "t2", "t3")):
            points = [next((r for r in rows if r["model"] == meta["model"] and r["scenario"] == scenario), None)
                      for _, meta, _ in runs]
            valid = [(i, r) for i, r in enumerate(points) if r is not None]
            if valid:
                ax.bar([i + (offset - 1.5) * .2 for i, _ in valid], [r["mean"] for _, r in valid],
                       width=.2, yerr=[r["sd"] or 0 for _, r in valid], label=scenario.upper(), capsize=2)
        ax.set_xticks(range(len(runs)), [m["model"] for _, m, _ in runs], rotation=30, ha="right")
        ax.set_ylabel("Feature cosine similarity (mean +/- seed s.d.)")
        ax.legend()
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        for folder, meta, summary in runs:
            for attack in summary:
                grouped = defaultdict(lambda: [0., 0])
                with (folder / attack / "iterations.csv").open(newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        # Figure 7: adaptive trajectories, weighted by batch size;
                        # aggregate the attacker seeds, not individual image s.d.
                        if not row["scenario"].startswith("token_seed"):
                            continue
                        step = int(row["restart"]) * (next(a["steps"] for a in meta["attacks"]
                                                         if a["name"] == attack) + 1) + int(row["iteration"])
                        n = int(row["n"])
                        grouped[step][0] += float(row["best_loss"]) * n
                        grouped[step][1] += n
                if grouped:
                    xs = sorted(grouped)
                    ax.plot(xs, [grouped[x][0] / grouped[x][1] for x in xs], label=attack)
        ax.set(xlabel="Attack iteration (concatenated restarts)",
               ylabel="Best attacker feature loss (1 - cosine)")
        if ax.lines:
            ax.legend()
    if not all(meta["official"] for _, meta, _ in runs):
        ax.set_title("DEBUG / SMOKE or incomplete seed/scenario selection")
    fig.tight_layout()
    fig.savefig(root / f"figure{figure}.png", dpi=180)
    fig.savefig(root / f"figure{figure}.pdf")
    plt.close(fig)
    print(f"Saved Table {table} and Figure {figure} to {root}")
    return rows
