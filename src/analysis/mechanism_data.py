"""Verified 1,000-image subset of filename-defined E1; separate from legacy C1."""
import hashlib
import re
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import default_transform
from src.common import read_json, write_json
from src.data.imagenet import make_manifest, save_manifest

REPO = "ILSVRC/imagenet-1k"
SELECTION = "first 1000 E1 members encountered in pinned unshuffled HF validation stream"


def validation_id(path):
    # HF embeds the class synset before the extension; official local files may not.
    match = re.search(r"(?:^|[\\/])ILSVRC2012_val_(\d{8})(?:_n\d{8})?\.jpe?g(?:$|[?#])", str(path), re.IGNORECASE)
    value = int(match[1]) if match else None
    return value if value is not None and 1 <= value <= 50000 else None


def e1_id(path):
    value = validation_id(path)
    return value if value is not None and 1 <= value <= 10000 else None


class PaperValidation(Dataset):
    def __init__(self, folder):
        root = Path(folder).resolve()
        metadata = read_json(root / "dataset.json")
        self.root, self.source_metadata = str(root), metadata["source"]
        self.class_to_idx, self.records = metadata["class_to_idx"], metadata["samples"]
        if (self.source_metadata.get("repo") != REPO or self.source_metadata.get("split") != "validation"
                or self.source_metadata.get("selection") != SELECTION or len(self.records) != 1000):
            raise ValueError("Not a verified 1,000-image C1 E1 cache")
        ids, hashes, self.samples = set(), set(), []
        for record in self.records:
            identity = e1_id(record["source_path"])
            path = (root / record["path"]).resolve()
            if (identity is None or identity != record["e1_id"] or identity in ids
                    or not path.is_relative_to(root) or record["sha256"] in hashes
                    or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]):
                raise ValueError("C1 image identity/hash/E1 membership changed")
            ids.add(identity)
            hashes.add(record["sha256"])
            self.samples.append((str(path), int(record["label"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return default_transform(image.convert("RGB")), label


def prepare_paper_validation(cache, output, revision=None):
    cache, output = Path(cache), Path(output)
    a1 = read_json(output / "manifests/train_dinov2_seed0.json")
    revision = revision or a1.get("source", {}).get("revision")
    if (cache / "dataset.json").exists():
        dataset = PaperValidation(cache)
        if revision not in (None, "main", dataset.source_metadata["revision"]):
            raise ValueError("C1 cache revision differs from requested source")
    else:
        from datasets import Image as HFImage, load_dataset
        from huggingface_hub import HfApi
        commit = HfApi().dataset_info(REPO, revision=revision or "main", token=True).sha
        stream = load_dataset(REPO, split="validation", revision=commit, streaming=True, token=True)
        names = stream.features["label"].names
        stream = stream.cast_column("image", HFImage(decode=False))
        records, ids, hashes = [], set(), set()
        (cache / "images").mkdir(parents=True, exist_ok=True)
        for position, sample in enumerate(stream):
            source = sample["image"].get("path")
            if validation_id(source) is None:
                raise ValueError("Unrecognized HF validation filename; expected ILSVRC2012_val_########[_n########].JPEG. Stopping before scanning the split.")
            identity = e1_id(source)
            if identity is not None and identity not in ids:
                raw = sample["image"].get("bytes")
                if not raw:
                    raise ValueError("Expected encoded original validation image")
                checksum = hashlib.sha256(raw).hexdigest()
                if checksum in hashes:
                    raise ValueError("Duplicate image bytes in C1 E1 selection")
                relative = f"images/ILSVRC2012_val_{identity:08d}_{checksum}.img"
                path = cache / relative
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"Conflicting cached image: {path}")
                if not path.exists():
                    path.write_bytes(raw)
                records.append({"path": relative, "source_path": source, "e1_id": identity,
                                "sha256": checksum, "label": int(sample["label"]), "stream_position": position})
                ids.add(identity)
                hashes.add(checksum)
            if (position + 1) % 500 == 0 or len(records) == 1000:
                print(f"C1 E1 scan: {position+1} validation rows; selected {len(records)}/1000", flush=True)
            if len(records) == 1000:
                break
        if len(records) != 1000:
            raise ValueError("Could not identify 1,000 unique E1 images")
        write_json(cache / "dataset.json", {"source": {"repo": REPO, "revision": commit,
                   "split": "validation", "selection": SELECTION, "e1_filename_range": [1, 10000]},
                   "class_to_idx": dict(zip(names, range(len(names)))), "samples": records})
        dataset = PaperValidation(cache)
    save_manifest(output / "manifests/mechanism_paper.json", make_manifest(dataset, range(1000), "val"))
    return dataset


def prepare_local_validation(dataset, output):
    indices = [i for i, (path, _) in enumerate(dataset.samples) if e1_id(path) is not None][:1000]
    if len(indices) != 1000 or len({e1_id(dataset.samples[i][0]) for i in indices}) != 1000:
        raise ValueError("Local validation must provide 1,000 distinct original E1 filenames")
    save_manifest(Path(output) / "manifests/mechanism_paper.json", make_manifest(dataset, indices, "val"))
