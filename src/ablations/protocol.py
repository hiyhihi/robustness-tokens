"""Image lists, run definitions, and A1 handoff for Tables 8 and 9."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


REPO = Path(__file__).resolve().parents[2]
MODEL = "dinov2_vitb14"
SEEDS = (0, 1, 2)
TRAIN_SIZE, TRAIN_BATCH = 800, 8
VAL_SIZE, E1_SIZE = 50_000, 10_000
EPS = 8 / 255
TRAIN_PGD = (4, 2 / 255)
EVAL_PGD = (30, 1 / 255)
LEARNING_RATE = 1e-3
VAL_NAME = re.compile(r"ILSVRC2012_val_(\d{8})\.jpeg", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}
STREAM_PROTOCOL = "imagenet_train_revision_v1"
STREAM_SAMPLING = "streaming buffer shuffle; unique encoded-byte hashes"
STREAM_IMAGE = re.compile(r"images/([0-9a-f]{64})\.img")


@dataclass(frozen=True)
class Method:
    name: str
    tables: tuple[int, ...]
    kind: str
    kappa: int = 0
    objective: str | None = None

    @property
    def train(self):
        return self.objective is not None

    @property
    def saves_checkpoint(self):
        return self.train or self.name == "random-frozen"

    @property
    def single_run(self):
        return self.kind in {"base", "blur", "jpeg"}

    @property
    def labels(self):
        return self.kind in {"vpt", "probe"}


METHODS = (
    Method("undefended", (8, 9), "base"),
    Method("kappa1", (8,), "rt", 1, "full"),
    Method("kappa10-a1", (8, 9), "a1", 10),
    Method("kappa20", (8,), "rt", 20, "full"),
    Method("kappa50", (8,), "rt", 50, "full"),
    Method("random-frozen", (8,), "rt", 10),
    Method("inv-only", (8,), "rt", 10, "inv"),
    Method("adv-only", (8,), "rt", 10, "adv"),
    Method("gaussian-blur", (9,), "blur"),
    Method("jpeg", (9,), "jpeg"),
    Method("rt-at", (9,), "rt", 10, "adaptive"),
    Method("vpt-adv", (9,), "vpt", 10, "ce"),
    Method("adv-linear-probe", (9,), "probe", objective="ce"),
    Method("lora-adv", (9,), "lora", objective="full"),
    Method("fare-style", (9,), "fare", objective="adaptive"),
)


@dataclass(frozen=True)
class ImageEntry:
    path: str
    label: int

    @property
    def image_id(self):
        return PurePosixPath(self.path).stem


def file_hash(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def manifest_text(entries):
    return "".join(f"{entry.path}\n" for entry in entries)


def manifest_hash(entries):
    return hashlib.sha256(manifest_text(entries).encode()).hexdigest()


def stream_manifest_path(project, seed):
    return project / "results" / "a1_stream" / "manifests" / f"train_dinov2_seed{seed}.json"


def stream_manifest_hash(manifest):
    # Same canonical encoding used by src.common.digest.
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def stream_cache_root(project):
    return project / "data" / "a1_stream"


def load_stream_train(project, seed):
    path = stream_manifest_path(project, seed)
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    source = manifest.get("source", {})
    if (
        manifest.get("protocol") != STREAM_PROTOCOL or manifest.get("split") != "train"
        or manifest.get("seed") != seed or source.get("seed") != seed
        or source.get("repo") != "ILSVRC/imagenet-1k" or source.get("split") != "train"
        or source.get("sampling") != STREAM_SAMPLING
        or not re.fullmatch(r"[0-9a-f]{40}", source.get("revision", ""))
    ):
        raise ValueError(f"{path}: expected an ImageNet-1K streaming train manifest for seed {seed}")
    samples = manifest.get("samples", [])
    if len(samples) != TRAIN_SIZE or manifest.get("indices") != list(range(TRAIN_SIZE)):
        raise ValueError(f"{path}: expected the {TRAIN_SIZE} DINOv2 samples in cached order")
    root = stream_cache_root(project)
    entries, seen = [], set()
    for sample in samples:
        if not isinstance(sample, list) or len(sample) != 2:
            raise ValueError(f"{path}: expected [relative_image_path, label] samples")
        relative, label = sample
        match = STREAM_IMAGE.fullmatch(relative) if isinstance(relative, str) else None
        if not match or type(label) is not int or not 0 <= label < 1000 or relative in seen:
            raise ValueError(f"{path}: malformed or duplicate streaming sample {sample!r}")
        seen.add(relative)
        entry = ImageEntry(f"seed{seed}/{relative}", label)
        image_path = root / entry.path
        if not image_path.is_file():
            raise FileNotFoundError(f"{path}: missing {image_path}")
        if file_hash(image_path) != match[1]:
            raise ValueError(f"{image_path}: image bytes do not match the SHA256 filename")
        entries.append(entry)
    return entries, manifest


def read_manifest(source, labels, split, expected):
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    entries = []
    for line_number, line in enumerate(lines, start=1):
        parts = PurePosixPath(line.strip().replace("\\", "/")).parts
        if (
            len(parts) != 3 or parts[0] != split or parts[1] not in labels
            or parts[-1] == ".." or PurePosixPath(parts[-1]).suffix.lower() not in IMAGE_SUFFIXES
        ):
            raise ValueError(f"{source}:{line_number}: expected {split}/<wnid>/<image>")
        if split == "train" and parts[-1].lower().startswith("ilsvrc2012_val_"):
            raise ValueError(f"{source}:{line_number}: validation filename in train")
        entries.append(ImageEntry("/".join(parts), labels[parts[1]]))
    if len(entries) != expected or len({e.path for e in entries}) != expected:
        raise ValueError(f"{source}: expected {expected:,} unique {split} paths")
    return entries


def imagenet_labels():
    rows = (REPO / "splits/imagenet/wnids.txt").read_text(encoding="utf-8").splitlines()
    return {wnid: i for i, wnid in enumerate(rows)}


def validation_list(root, labels, directory="val"):
    # Reuse the downstream JPEG cache while keeping the ablation's own resize.
    index = root / "imagenet_val" / "index.json"
    if index.is_file():
        from src.downstream.data import validation_index
        records = validation_index(root)["samples"]
        entries = [ImageEntry("imagenet_val/images/" + row["file"], row["label"]) for row in records]
        for entry in entries:
            if not (root / entry.path).is_file():
                raise FileNotFoundError(root / entry.path)
        return entries
    val = root / directory
    class_dirs = {path.name for path in val.iterdir() if path.is_dir()}
    if class_dirs != labels.keys():
        raise ValueError(f"{val}: expected the 1,000 official ImageNet WNID folders")
    by_id = {}
    for wnid, label in labels.items():
        photos = [p for p in (val / wnid).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        if len(photos) != VAL_SIZE // len(labels):
            raise ValueError(f"{val / wnid}: expected 50 validation images")
        for path in photos:
            match = VAL_NAME.fullmatch(path.name)
            if not path.is_file() or match is None:
                raise ValueError(f"{path}: expected original ILSVRC2012_val_########.JPEG")
            val_id = int(match[1])
            if val_id in by_id:
                raise ValueError(f"Duplicate original validation ID {val_id}: {path}")
            by_id[val_id] = ImageEntry(path.relative_to(root).as_posix(), label)
    if by_id.keys() != set(range(1, VAL_SIZE + 1)):
        raise ValueError(f"{val}: expected all original IDs 1 to {VAL_SIZE}")
    return [by_id[idx] for idx in range(1, VAL_SIZE + 1)]


def check_e1(entries, labels):
    reference = (REPO / "splits/imagenet/e1.txt").read_text(encoding="utf-8").splitlines()
    expected = [(PurePosixPath(p).stem.lower(), labels[PurePosixPath(p).parent.name]) for p in reference]
    if [(e.image_id.lower(), e.label) for e in entries] != expected:
        raise ValueError("E1 IDs or labels differ from the released validation list")


def load_lists(root, manifest_dir, seeds, include_validation=True):
    labels = imagenet_labels()
    full = validation_list(root, labels) if include_validation else []
    e1 = full[:E1_SIZE]
    if include_validation:
        check_e1(e1, labels)
    e1_source = manifest_dir / "e1.txt"
    if include_validation and e1_source.exists():
        lines = e1_source.read_text(encoding="utf-8-sig").splitlines()
        if all("/" not in line and "\\" not in line for line in lines):
            present = {PurePosixPath(line.strip()).stem.lower() for line in lines}
            expected = {entry.image_id.lower() for entry in e1}
            matches = len(lines) == E1_SIZE and present == expected
        else:
            expected = read_manifest(e1_source, labels, "val", E1_SIZE)
            matches = {(e.image_id, e.label) for e in expected} == {(e.image_id, e.label) for e in e1}
        if not matches:
            raise ValueError(f"{e1_source}: must match original validation IDs 1–10,000 and their paths")

    trains = {}
    for seed in seeds:
        source = manifest_dir / f"dinov2_seed{seed}.txt"
        if source.is_file():
            entries = read_manifest(source, labels, "train", TRAIN_SIZE)
        else:
            from src.data.imagenet import datasets, subset_from_manifest
            dataset, _ = datasets(root)
            source = manifest_dir / f"train_dinov2_seed{seed}.json"
            subset, _ = subset_from_manifest(dataset, source, "train", TRAIN_SIZE)
            entries = [ImageEntry(Path(path).relative_to(root).as_posix(), label)
                       for path, label in (dataset.samples[i] for i in subset.indices)]
        for entry in entries:
            if not (root / entry.path).is_file():
                raise FileNotFoundError(f"{source}: missing {root / entry.path}")
        trains[seed] = entries
    return trains, e1, full


def a1_handoff(root, seed, train_entries, manifest_source, *, stream_manifest=None):
    model_dir = root / "a1" / MODEL
    if not model_dir.is_dir():
        model_dir = root / MODEL
    folder = model_dir / f"seed{seed}" / "kappa10"
    token_file = folder / "rtokens.pt"
    if not token_file.is_file():
        raise FileNotFoundError(
            f"Missing A1 DINOv2-B seed {seed}: {token_file}. "
            "Set --a1-root to the A1 output or use --without-a1 for the other rows."
        )
    metadata_path = folder / "metadata.json"
    data = json.loads(metadata_path.read_text(encoding="utf-8-sig")) if metadata_path.exists() else {}
    for fields, expected in (
        (("seed",), seed),
        (("kappa", "n_rtokens"), 10),
        (("model", "model_name", "backbone"), MODEL),
    ):
        for field in fields:
            value = data.get(field)
            if isinstance(value, (int, str)) and str(value) != str(expected):
                raise ValueError(f"{metadata_path}: {field}={value!r}, expected {expected!r}")
    if (
        data.get("complete") is False or data.get("completed") is False
        or data.get("status") in {"failed", "running", "incomplete"}
    ):
        raise ValueError(f"{metadata_path}: A1 run is incomplete")
    if data.get("train_split") in {"val", "validation", "test"}:
        raise ValueError(f"{metadata_path}: A1 tokens must be trained on ImageNet-train")
    token_hash = file_hash(token_file)
    if stream_manifest is not None or manifest_source.suffix == ".json":
        if stream_manifest is None:
            stream_manifest = json.loads(manifest_source.read_text(encoding="utf-8"))
            if stream_manifest.get("seed") != seed or stream_manifest.get("split") != "train":
                raise ValueError("Local manifest does not match the training seed")
        if data.get("complete") is not True or data.get("protocol") != STREAM_PROTOCOL:
            raise ValueError(f"{metadata_path}: expected a complete A1 run")
        if data.get("tokens_sha256") != token_hash:
            raise ValueError(f"{token_file}: SHA256 does not match A1 metadata")
        if (
            data.get("train_images") != TRAIN_SIZE or data.get("batch_size") != TRAIN_BATCH
            or data.get("steps") != TRAIN_SIZE // TRAIN_BATCH
            or data.get("training_protocol_compliant") is not True
        ):
            raise ValueError(f"{metadata_path}: expected the matched DINOv2-B training budget")
        accepted_hashes = {stream_manifest_hash(stream_manifest)}
        declared_hash = data.get("manifest_sha256")
        if declared_hash not in accepted_hashes:
            raise ValueError(f"{metadata_path}: manifest_sha256 does not match {manifest_source}")
    else:
        accepted_hashes = {manifest_hash(train_entries), file_hash(manifest_source)}
        declared_hash = data.get("train_manifest_sha256")
    if declared_hash is not None and declared_hash not in accepted_hashes:
        raise ValueError(f"{metadata_path}: train_manifest_sha256 does not match {manifest_source}")
    if declared_hash is None:
        print(f"A1 seed {seed}: no train_manifest_sha256 in metadata. Verify the train list against the A1 run.")
    seconds = next(
        (data[key] for key in ("train_wall_seconds", "training_seconds", "train_seconds")
         if isinstance(data.get(key), (int, float)) and data[key] > 0),
        None,
    )
    handoff = {
        "token_path": str(token_file),
        "token_sha256": token_hash,
        "metadata_sha256": file_hash(metadata_path) if metadata_path.exists() else None,
        "train_manifest_verified": declared_hash in accepted_hashes,
        "train_seconds": seconds,
    }
    if stream_manifest is not None and "source" in stream_manifest:
        handoff.update({
            "train_manifest_sha256": declared_hash,
            "train_source": stream_manifest["source"],
            "paper_protocol_compliant": data.get("paper_protocol_compliant"),
        })
    return handoff


def write_text(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(path)


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, fields, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    temp.replace(path)
