"""ImageNet-val (E1 / E-full, by original filename id) and ADE20K P-seg datasets.

E1: ILSVRC2012_val_00000001..00010000; E-full: all 50,000 (Section 4.2).
P-seg: all 2,000 ADE20K validation images, short side resized to 518 (keep ratio),
one 518x518 crop whose position is drawn once with numpy seed 0 and stored in
``pseg_crops.json`` so that every run uses the same pixels.
"""
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from src.downstream.models import ASSETS, sha256

IMNET_REPO, IMNET_REVISION = "ILSVRC/imagenet-1k", "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
CROP = 518
IGNORE = 255


# ----------------------------------------------------------------------------- ImageNet
def validation_index(assets=ASSETS):
    """Check all labels and filenames in validation ID order before scoring."""
    path = Path(assets) / "imagenet_val" / "index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    if (index.get("repo"), index.get("revision")) != (IMNET_REPO, IMNET_REVISION):
        raise ValueError(f"Unexpected validation source: {path}")
    samples = index["samples"]
    if len(samples) != 50000:
        raise ValueError("Expected all 50,000 ImageNet validation images")
    rows = [f"{s['file']},{s['label']}\n" for s in samples]
    if hashlib.sha256("".join(rows).encode()).hexdigest() != "5ad20b7a33652501cab6d2fd8138c8c68edcc6bd4166c517952ae2a4eef3f0be":
        raise ValueError("Validation filenames, order or labels differ from the reference set")
    return index


def prepare_imagenet(assets=ASSETS):
    """Extract the 50,000 original validation JPEGs from the pinned HF parquet files."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    folder = Path(assets) / "imagenet_val"
    index_path = folder / "index.json"
    if index_path.exists():
        return validation_index(assets)
    snapshot = Path(snapshot_download(IMNET_REPO, repo_type="dataset", revision=IMNET_REVISION,
                                      allow_patterns=["data/validation-*"]))
    files = sorted(snapshot.glob("data/validation-*.parquet"))
    if not files:
        raise FileNotFoundError("No HF validation parquet files")
    (folder / "images").mkdir(parents=True, exist_ok=True)
    records = {}
    for file in files:
        table = pq.read_table(file, columns=["image", "label"])
        for row in table.to_pylist():
            source = row["image"]["path"]
            match = re.search(r"ILSVRC2012_val_(\d{8})", source or "")
            if not match:
                raise ValueError(f"Unexpected validation filename: {source}")
            identity = int(match[1])
            if identity in records:
                raise ValueError(f"Duplicate validation id {identity}")
            name = f"ILSVRC2012_val_{identity:08d}.JPEG"
            (folder / "images" / name).write_bytes(row["image"]["bytes"])
            records[identity] = {"file": name, "label": int(row["label"]), "source_path": source}
        print(f"extracted {file.name}: {len(records)} images", flush=True)
    if sorted(records) != list(range(1, 50001)):
        raise ValueError("Validation ids must be exactly 1..50000")
    index = {"repo": IMNET_REPO, "revision": IMNET_REVISION,
             "samples": [records[i] for i in range(1, 50001)]}
    index_path.write_text(json.dumps(index))
    return validation_index(assets)


def cls_transform(name):
    """Official eval transforms without Normalize (normalization is inside TaskModel)."""
    if name.startswith("deit3"):  # timm pretrained_cfg: crop_pct 0.9, bicubic
        return T.Compose([T.Resize(int(224 / 0.9), interpolation=T.InterpolationMode.BICUBIC),
                          T.CenterCrop(224), T.ToTensor()])
    # dinov2/data/transforms.py: make_classification_eval_transform
    return T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                      T.CenterCrop(224), T.ToTensor()])


class ImageNetVal(Dataset):
    """Items (image, label, image_id) in filename order; split e1 or efull."""

    def __init__(self, name, split, assets=ASSETS):
        self.folder = Path(assets) / "imagenet_val"
        index = validation_index(assets)
        count = {"e1": 10000, "efull": 50000}[split]
        self.samples = index["samples"][:count]
        self.transform = cls_transform(name)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        record = self.samples[i]
        with Image.open(self.folder / "images" / record["file"]) as image:
            return self.transform(image.convert("RGB")), record["label"], i + 1


# ----------------------------------------------------------------------------- ADE20K
def prepare_ade(assets=ASSETS, seed=0):
    """Unzip ADE20K validation and fix one crop per image with ``seed``."""
    root = Path(assets) / "ade"
    data = root / "ADEChallengeData2016"
    crops_path = root / "pseg_crops.json"
    # Extract even when an earlier pseg_crops.json was copied in (rebuild on a new server).
    if not (data / "images" / "validation").is_dir():
        with zipfile.ZipFile(root / "ADEChallengeData2016.zip") as archive:
            members = [m for m in archive.namelist() if "/validation/" in m]
            archive.extractall(root, members)
    images = sorted((data / "images" / "validation").glob("*.jpg"))
    if len(images) != 2000:
        raise ValueError(f"Expected 2,000 ADE20K validation images, found {len(images)}")
    if crops_path.exists():
        spec = json.loads(crops_path.read_text())
        for c in spec["crops"]:  # the stored crops must describe exactly these pixels
            if (sha256(data / "images" / "validation" / c["image"]) != c["image_sha256"]
                    or sha256(data / "annotations" / "validation" / c["label"]) != c["label_sha256"]):
                raise ValueError(f"ADE20K file differs from pseg_crops.json: {c['image']}")
        verify_crops(spec)
        return spec
    rng = np.random.default_rng(seed)
    crops = []
    for path in images:
        label = data / "annotations" / "validation" / (path.stem + ".png")
        with Image.open(path) as image:
            w, h = image.size
        scale = CROP / min(w, h)
        rw, rh = max(CROP, round(w * scale)), max(CROP, round(h * scale))
        top, left = int(rng.integers(0, rh - CROP + 1)), int(rng.integers(0, rw - CROP + 1))
        crops.append({"image": path.name, "label": label.name, "original": [h, w],
                      "resized": [rh, rw], "top": top, "left": left,
                      "image_sha256": sha256(path), "label_sha256": sha256(label)})
    spec = {"protocol": "P-seg", "crop": CROP, "seed": seed,
            "resize": "short side to 518, keep ratio; image bilinear (align_corners=False, no antialias), label nearest",
            "label": "reduce_zero_label: 0 -> 255 (ignored), k -> k-1", "crops": crops}
    verify_crops(spec)
    crops_path.write_text(json.dumps(spec, indent=1))
    return spec


def verify_crops(spec):
    reference = Path(__file__).resolve().parents[2] / "splits/ade20k/validation_seed0.csv"
    with reference.open(newline="", encoding="utf-8") as stream:
        expected = list(csv.reader(stream))[1:]
    actual = [[c["image"], *map(str, c["resized"]), str(c["top"]), str(c["left"])]
              for c in spec["crops"]]
    if spec["seed"] != 0 or spec["crop"] != CROP or len(actual) != 2000 or actual != expected:
        raise ValueError("ADE20K validation crops differ from the released seed-0 split")


class ADEPseg(Dataset):
    def __init__(self, assets=ASSETS, limit=None):
        root = Path(assets) / "ade"
        self.spec = json.loads((root / "pseg_crops.json").read_text())
        verify_crops(self.spec)
        self.data = root / "ADEChallengeData2016"
        self.crops = self.spec["crops"][:limit] if limit else self.spec["crops"]

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        c = self.crops[i]
        (rh, rw), top, left = c["resized"], c["top"], c["left"]
        with Image.open(self.data / "images" / "validation" / c["image"]) as image:
            x = T.functional.to_tensor(image.convert("RGB"))
        x = F.interpolate(x[None], size=(rh, rw), mode="bilinear", align_corners=False)[0].clamp(0, 1)
        with Image.open(self.data / "annotations" / "validation" / c["label"]) as label:
            y = np.asarray(label.resize((rw, rh), Image.NEAREST), dtype=np.int64)
        y = torch.from_numpy(y.copy())
        y = torch.where(y == 0, torch.full_like(y, IGNORE), y - 1)
        sl = (slice(top, top + CROP), slice(left, left + CROP))
        return x[:, sl[0], sl[1]].contiguous(), y[sl].contiguous(), i


# ----------------------------------------------------------------------------- metrics
def intersect_union(pred, label, num_classes=150, ignore=IGNORE):
    """Per-image (intersection, union, label area) per class, as mmseg intersect_and_union."""
    out = []
    for p, l in zip(pred, label):
        mask = l != ignore
        p, l = p[mask], l[mask]
        inter = torch.bincount(p[p == l], minlength=num_classes)
        area_p = torch.bincount(p, minlength=num_classes)
        area_l = torch.bincount(l, minlength=num_classes)
        out.append(torch.stack([inter, area_p + area_l - inter, area_l]))
    return torch.stack(out).cpu().numpy()  # (B, 3, C)


def dataset_miou(stats):
    """mmseg mIoU: per-class sum(I)/sum(U) over images, NaN for classes never present, nanmean."""
    total = stats.sum(0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = total[0] / total[1]
    iou[total[1] == 0] = np.nan
    return float(np.nanmean(iou) * 100)


def image_miou(stats):
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = stats[:, 0] / stats[:, 1]
    iou[stats[:, 1] == 0] = np.nan
    return np.nanmean(iou, axis=1) * 100
