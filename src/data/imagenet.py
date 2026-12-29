"""Persist and validate ImageFolder-relative sample identities, not just indices."""
import os
from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from src.data.transforms import default_transform
from src.common import PROTOCOL, digest, read_json, write_json


def image_root(value=None):
    # No fallback to val, even when the train directory is absent.
    value = value or os.environ.get("IMAGENET_DIR")
    if not value:
        raise ValueError("Pass --imagenet or set IMAGENET_DIR (train/ and val/ required)")
    root = Path(value).resolve()
    if not (root / "train").is_dir() or not (root / "val").is_dir():
        raise ValueError(f"ImageNet root must contain both train/ and val/: {root}")
    return root


def datasets(root):
    root = image_root(root)
    train = ImageFolder(root / "train", transform=default_transform)
    val = ImageFolder(root / "val", transform=default_transform)
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("train and val class-to-index mappings differ")
    if len(val) != 50000 or len(train.classes) != 1000:
        raise ValueError("Revision requires 50,000 validation images and 1,000 classes")
    return train, val


def identities(dataset):
    if hasattr(dataset, "_revision_identities"):
        return dataset._revision_identities
    root = Path(dataset.root)
    records = [[Path(path).relative_to(root).as_posix(), int(label)]
               for path, label in dataset.samples]
    dataset._revision_identities = records
    dataset._revision_sha256 = digest(records)
    return records


def make_manifest(dataset, indices, split, seed=None):
    records = identities(dataset)
    indices = list(indices)
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(records) for i in indices):
        raise ValueError("Manifest indices must be unique and within dataset bounds")
    manifest = {"protocol": PROTOCOL, "split": split, "seed": seed,
            "dataset_sha256": dataset._revision_sha256, "class_to_idx": dataset.class_to_idx,
            "ordering": "torchvision ImageFolder sorted classes/paths",
            "indices": indices, "samples": [records[i] for i in indices]}
    if hasattr(dataset, "source_metadata"):
        manifest["source"] = dataset.source_metadata
        manifest["ordering"] = "cached Hugging Face streaming selection order"
    return manifest


def save_manifest(path, manifest):
    path = Path(path)
    if path.exists() and read_json(path) != manifest:
        raise ValueError(f"Existing manifest differs; choose a new output directory: {path}")
    write_json(path, manifest)


def subset_from_manifest(dataset, path, expected_split, expected_count=None):
    manifest = read_json(path)
    if manifest.get("protocol") != PROTOCOL or manifest.get("split") != expected_split:
        raise ValueError(f"Wrong protocol or split in {path}")
    expected = make_manifest(dataset, manifest["indices"], expected_split, manifest["seed"])
    if manifest != expected:
        raise ValueError(f"Dataset/order/sample identity changed since prepare: {path}")
    if expected_count is not None and len(manifest["indices"]) != expected_count:
        raise ValueError(f"Expected {expected_count} samples in {path}")
    return Subset(dataset, manifest["indices"]), digest(manifest)


def prepare(root, output, seeds=(0, 1, 2)):
    train, val = datasets(root)
    if len(train) < 2400:
        raise ValueError("Need at least 2,400 ImageNet-train images")
    folder = Path(output) / "manifests"
    for seed in seeds:
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed)).tolist()
        for family, count in (("dinov2", 800), ("deit3", 2400)):
            save_manifest(folder / f"train_{family}_seed{seed}.json",
                          make_manifest(train, order[:count], "train", seed))
    ids = {}
    from src.analysis.mechanism_data import validation_id
    for index, (path, _) in enumerate(val.samples):
        identity = validation_id(path)
        if identity is None or identity in ids:
            raise ValueError("Validation needs unique original ILSVRC2012_val filenames, not class-folder order")
        ids[identity] = index
    if set(ids) != set(range(1, 50001)):
        raise ValueError("Validation filename IDs must cover 1..50000")
    for name, count in (("e1", 10000), ("clean", 50000)):
        save_manifest(folder / f"{name}.json", make_manifest(val, [ids[i] for i in range(1, count+1)], "val"))
    print(f"Saved strict train/E1/clean/C1 sample manifests to {folder}")
