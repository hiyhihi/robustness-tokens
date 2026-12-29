import csv
import json
import math

import numpy as np
import pytest

from src.downstream.data import dataset_miou
from src.analysis.statistics import (NA_MCNEMAR, aligned, analyze, bootstrap, count_blocks, cossim, jackknife, markdown,
                      mcnemar, paired, percentile_interval, point, single)


def test_mcnemar_exact_matches_binomial():
    base = np.array([1] * 3 + [0] * 12 + [1] * 20)
    dfd = np.array([0] * 3 + [1] * 12 + [1] * 20)
    r = mcnemar(base, dfd)
    expected = 2 * sum(math.comb(15, i) for i in range(4)) / 2 ** 15
    assert (r["b"], r["c"]) == (3, 12) and r["p"] == pytest.approx(expected)
    assert r["log10_p"] == pytest.approx(math.log10(expected))
    assert mcnemar([1] * 10, [0] * 10)["p"] == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar([1] * 5 + [0] * 5, [0] * 5 + [1] * 5)["p"] == 1.0
    assert mcnemar([0, 0], [0, 0]) == {"b": 0, "c": 0, "p": None, "log10_p": None, "chi2_cc": None}


def test_mcnemar_tiny_p_does_not_underflow():
    r = mcnemar([0] * 5000, [1] * 5000)
    assert r["p"] == 0.0 and r["log10_p"] == pytest.approx(math.log10(2) - 5000 * math.log10(2))


def test_resamples_are_multiplicities_and_deterministic():
    a = np.concatenate(list(count_blocks(7, n_boot=250, seed=3)))
    b = np.concatenate(list(count_blocks(7, n_boot=250, seed=3)))
    assert a.shape == (250, 7) and (a.sum(1) == 7).all() and np.array_equal(a, b)


def test_point_miou_matches_a3():
    rng = np.random.default_rng(0)
    inter = rng.integers(0, 50, (20, 6))
    union = inter + rng.integers(0, 50, (20, 6))
    union[:, 5] = inter[:, 5] = 0  # class never present -> NaN, skipped
    stats = np.stack([inter, union, union], axis=1)
    assert point("miou", stats) == pytest.approx(dataset_miou(stats))


def test_paired_bootstrap_identity_and_shift():
    x = np.random.default_rng(1).integers(0, 2, 500)
    same = paired("acc", x, x, n_boot=200)
    assert same["diff"] == 0 and same["diff_ci95"] == [0.0, 0.0] and same["bootstrap_p"] is None
    better = paired("acc", np.zeros(500), np.ones(500), n_boot=200)
    assert better["diff"] == 100 and better["bootstrap_p"] == 0.0 and better["diff_ci95"] == [100.0, 100.0]
    boot = bootstrap("acc", [x], n_boot=200)[:, 0]
    assert boot.min() <= point("acc", x) <= boot.max()


def _seg_stats(rng, n=300, classes=30):
    """Per-image I/U with rare classes that are also falsely predicted elsewhere: a resample
    that misses their few true images gives IoU 0, so the bootstrap of dataset mIoU is skewed low."""
    present = rng.random((n, classes)) < np.linspace(0.9, 0.005, classes)
    area = rng.integers(50, 500, (n, classes)) * present
    inter = (area * rng.uniform(0.2, 0.9, (n, classes))).astype(int)
    false_pos = rng.integers(1, 100, (n, classes)) * (~present & (rng.random((n, classes)) < 0.3))
    union = area + (area - inter) // 2 + false_pos
    return np.stack([inter, union, area], axis=1)


def test_jackknife_matches_bruteforce():
    rng = np.random.default_rng(2)
    stats, x = _seg_stats(rng, n=25), rng.integers(0, 2, 25)
    jack = jackknife("miou", [stats])[:, 0]
    jack_acc = jackknife("acc", [x])[:, 0]
    for i in (0, 7, 24):
        keep = np.arange(25) != i
        assert jack[i] == pytest.approx(point("miou", stats[keep]))
        assert jack_acc[i] == pytest.approx(point("acc", x[keep]))


def test_bca_equals_percentile_when_symmetric_and_covers_skewed_miou():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 4000)
    r = single("mean", x, n_boot=2000)
    assert np.allclose(r["ci95"], r["ci95_percentile"], atol=0.01)
    stats = _seg_stats(rng)
    r = single("miou", stats, n_boot=1000)
    assert r["ci95"][0] <= r["value"] <= r["ci95"][1]
    # the skew that motivated BCa: resampled mIoU is biased low, BCa moves the interval up
    assert np.median(bootstrap("miou", [stats], n_boot=1000)[:, 0]) < r["value"]
    assert r["ci95"][0] >= r["ci95_percentile"][0]


def test_bootstrap_p_agrees_with_bca_interval():
    rng = np.random.default_rng(4)
    base = rng.normal(0, 1, 800)
    for shift in (0.0, 0.3):
        r = paired("mean", base, base + shift + rng.normal(0, 0.5, 800), n_boot=1000)
        excludes_zero = r["diff_ci95"][0] > 0 or r["diff_ci95"][1] < 0
        assert (r["bootstrap_p"] < 0.05) == excludes_zero
    boot = bootstrap("mean", [base], n_boot=50)[:, 0]
    assert percentile_interval(boot)[0] <= percentile_interval(boot)[1]


def test_aligned_reorders_and_rejects_mismatch():
    a, b = aligned(np.array([3, 1, 2]), np.array([30, 10, 20]), np.array([2, 3, 1]), np.array([2, 3, 1]))
    assert a.tolist() == [10, 20, 30] and b.tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        aligned(np.array([1, 2]), np.zeros(2), np.array([1, 3]), np.zeros(2))


def _run(root, task, scenario, variants, official=True, n=40, seed=0):
    folder = root / task / "dinov2_vitb14" / scenario
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    summary = {}
    if task == "cls":
        ids = np.arange(n, 0, -1)  # reversed order: analysis must align by id
        cols = {v: rng.integers(0, 2, n) for v in variants}
        with (folder / "per_image.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "label"] + [f"{v}_correct" for v in variants] + [f"{v}_pred" for v in variants])
            for i in range(n):
                w.writerow([ids[i], 0] + [cols[v][i] for v in variants] + [0 for _ in variants])
        summary = {v: {"top1": float(cols[v].mean() * 100)} for v in variants}
    else:
        stats = {}
        for v in variants:
            inter = rng.integers(0, 20, (n, 4))
            union = inter + rng.integers(0, 20, (n, 4))
            stats[v] = np.stack([inter, union, union], axis=1)
        np.savez_compressed(folder / "per_image_stats.npz", image_index=np.arange(n), **stats)
        summary = {v: {"miou": dataset_miou(stats[v])} for v in variants}
    (folder / "summary.json").write_text(json.dumps({"variants": summary}))
    (folder / "metadata.json").write_text(json.dumps({"complete": True, "official": official}))


def test_analyze_end_to_end(tmp_path):
    rt = [f"rt_seed{s}" for s in (0, 1, 2)]
    _run(tmp_path, "cls", "clean", ["undefended"] + rt, seed=1)
    _run(tmp_path, "cls", "na", ["undefended"] + rt, seed=2)
    _run(tmp_path, "cls", "adaptive", rt, seed=3)
    _run(tmp_path, "cls", "gb_smoke8", rt, seed=4)              # smoke: ignored
    _run(tmp_path, "seg", "na", ["undefended"] + rt, seed=5)
    _run(tmp_path, "seg", "adaptive", rt, official=False, seed=6)  # not official: ignored
    result = analyze(tmp_path, n_boot=100)
    labels = {(r["task"], r["comparison"]) for r in result["comparisons"]}
    assert labels == {("cls", "Clean (E-full)"), ("cls", "T1 NA-PGD-CE vs Attacked"),
                      ("cls", "T3 A-PGD-CE vs Attacked"), ("seg", "T1 NA-PGD-CE vs Attacked")}
    assert len(result["comparisons"]) == 12
    assert {(r["task"], r["scenario"]) for r in result["undefended_ci"]} == {("cls", "clean"), ("cls", "na"), ("seg", "na")}
    for r in result["comparisons"]:
        assert ("mcnemar" in r) == (r["task"] == "cls")
        assert r["diff_ci95"][0] <= r["diff_ci95"][1]
    assert len(result["summary"]) == 4
    for s in result["summary"]:
        assert s["seeds"] == [0, 1, 2] and s["diff_min"] <= s["diff_mean"] <= s["diff_max"]
    text = markdown(result)
    assert "T3 A-PGD-CE" in text and "Summary over seeds" in text and "Δ = " in text


def test_identical_zero_accuracy_is_reported_as_na(tmp_path):
    for scenario in ("aa_undef", "aa_adaptive"):
        folder = tmp_path / "cls" / "dinov2_vitb14" / scenario
        folder.mkdir(parents=True)
        variants = ["undefended"] if scenario == "aa_undef" else ["rt_seed0", "rt_seed1"]
        with (folder / "per_image.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "label"] + [f"{v}_correct" for v in variants] + [f"{v}_pred" for v in variants])
            for i in range(1, 21):
                w.writerow([i, 0] + [0] * len(variants) + [1] * len(variants))
        (folder / "summary.json").write_text(json.dumps({"variants": {v: {"top1": 0.0} for v in variants}}))
        (folder / "metadata.json").write_text(json.dumps({"complete": True, "official": True}))
    result = analyze(tmp_path, n_boot=50)
    assert all(r["mcnemar"]["p"] is None and r["bootstrap_p"] is None for r in result["comparisons"])
    (s,) = result["summary"]
    assert s["mcnemar_p_max"] is None and s["mcnemar_undefined_seeds"] == 2
    text = markdown(result)
    assert NA_MCNEMAR in text and "| 1.0000 |" not in text and "McNemar undefined" in text


def test_analyze_rejects_summary_mismatch(tmp_path):
    _run(tmp_path, "cls", "clean", ["undefended", "rt_seed0"])
    path = tmp_path / "cls" / "dinov2_vitb14" / "clean" / "summary.json"
    path.write_text(json.dumps({"variants": {"undefended": {"top1": -1.0}, "rt_seed0": {"top1": -1.0}}}))
    with pytest.raises(ValueError, match="summary.json"):
        analyze(tmp_path, n_boot=10)


def test_cossim_csv(tmp_path):
    path = tmp_path / "cossim.csv"
    rng = np.random.default_rng(0)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "undefended", "rt_seed0"])
        for i in range(50):
            w.writerow([i, rng.random() * 0.5, "nan" if i == 0 else 0.5 + rng.random() * 0.5])
    r = cossim(path, "undefended", n_boot=100)
    assert r["settings"]["n"] == 49 and r["settings"]["dropped"] == 1
    assert r["paired"][0]["diff"] > 0 and r["paired"][0]["bootstrap_p"] == 0.0
    assert r["ci"][0]["ci95"][0] <= r["ci"][0]["value"] <= r["ci"][0]["ci95"][1]
