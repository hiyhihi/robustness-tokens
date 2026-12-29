"""Cache only the A1 ImageNet-train subset, with immutable source and byte hashes."""
import csv
import hashlib
import io
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import default_transform
from src.common import read_json, write_json
from src.data.imagenet import make_manifest, save_manifest

REPO = "ILSVRC/imagenet-1k"
REVISION = "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
SAMPLING = "streaming buffer shuffle; unique encoded-byte hashes"


def verify_selection(dataset, seed):
    """DINOv2 uses the first 800 entries of each 2,400-image DeiT-III list."""
    path = Path(__file__).resolve().parents[2] / "splits/imagenet" / f"train_seed{seed}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2400 or len(dataset.records) != len(rows):
        raise ValueError(f"Expected 2,400 images for seed {seed}")
    for i, (record, row) in enumerate(zip(dataset.records, rows)):
        if (record["sha256"] != row["sha256"] or record["label"] != int(row["label"])
                or row["dinov2"] != str(int(i < 800)) or row["deit3"] != "1"):
            raise ValueError(f"Training selection differs from {path.name} at row {i + 1}")


class CachedTrain(Dataset):
    def __init__(self, folder):
        self.root = str(Path(folder).resolve())
        meta = read_json(Path(folder) / "dataset.json")
        self.source_metadata = meta["source"]
        if self.source_metadata.get("repo") != REPO or self.source_metadata.get("split") != "train":
            raise ValueError("A1 requires the original ImageNet-1K train split")
        self.records = meta["samples"]
        if len(self.records) != 2400:
            raise ValueError("Incomplete cache: expected 2,400 distinct train images")
        if self.source_metadata.get("sampling") == "uniform_global_rows_without_replacement_v1":
            expected = random.Random(self.source_metadata["seed"]).sample(
                range(self.source_metadata["total_rows"]), 2400)
            if [record.get("global_index") for record in self.records] != expected:
                raise ValueError("Uniform cache rows/order differ from the recorded seed")
        elif len({r["sha256"] for r in self.records}) != 2400:
            raise ValueError("Duplicate images in train cache")
        self.class_to_idx = meta["class_to_idx"]
        self.samples = []
        for record in self.records:
            path = (Path(self.root) / record["path"]).resolve()
            if not path.is_relative_to(Path(self.root)):
                raise ValueError("Cache path escapes dataset directory")
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Cached image changed: {path}")
            self.samples.append((str(path), int(record["label"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return default_transform(image.convert("RGB")), label


def prepare_seed(cache, output, seed, revision="main", buffer_size=1000):
    """Read only a streaming prefix after seeded buffer/shard shuffle; stop at 2400.

    This is NOT global uniform sampling. Keep original encoded bytes and identities.
    """
    if buffer_size < 1:
        raise ValueError("Shuffle buffer must be positive")
    folder = Path(cache) / f"seed{seed}"
    destination, progress = folder / "dataset.json", folder / "partial.json"
    manifests = [Path(output) / "manifests" / f"train_{family}_seed{seed}.json" for family in ("dinov2", "deit3")]
    for path in manifests:
        if path.exists() and read_json(path).get("source", {}).get("sampling") != SAMPLING:
            raise ValueError("Existing manifest uses another selection; keep it and use a new --output")
    # A copied result manifest is authoritative when restoring images on a new VM.
    # Never send /revision/ with an empty value or silently switch its data to main.
    saved = set()
    for path in [*manifests, destination, progress]:
        if path.exists():
            recorded = read_json(path).get("source", {}).get("revision")
            if not isinstance(recorded, str) or not recorded.strip():
                raise ValueError(f"Missing saved HF revision in {path}; restore the original manifest/cache metadata")
            saved.add(recorded.strip())
    if len(saved) > 1:
        raise ValueError("Manifest/cache HF revisions disagree; old files were not modified")
    revision = revision.strip() if isinstance(revision, str) else ""
    if saved:
        recorded = next(iter(saved))
        if revision not in ("", "main", recorded):
            raise ValueError("Requested HF revision differs from the saved A1 source")
        revision = recorded
    elif not revision:
        raise ValueError("HF revision is empty and no saved manifest exists; copy the A1 manifests or pass a valid --revision")
    if destination.exists():
        dataset = CachedTrain(folder)
        source = dataset.source_metadata
        if (source.get("sampling") != SAMPLING or source.get("seed") != seed
                or source.get("buffer_size") != buffer_size or revision not in ("main", source["revision"])):
            raise ValueError("Existing cache differs; use a new streaming --cache")
        print(f"Reusing verified streaming cache: {folder}", flush=True)
    else:
        from datasets import Image as HFImage, load_dataset
        from huggingface_hub import HfApi
        partial = read_json(progress) if progress.exists() else None
        requested = partial["source"]["revision"] if partial else revision
        commit = HfApi().dataset_info(REPO, revision=requested, token=True).sha
        source = {"repo": REPO, "revision": commit, "split": "train", "seed": seed,
                  "buffer_size": buffer_size, "sampling": SAMPLING}
        if partial and (partial["source"] != source or revision not in ("main", commit)):
            raise ValueError("Partial streaming cache configuration differs")
        stream = load_dataset(REPO, split="train", revision=commit, streaming=True, token=True)
        names = stream.features["label"].names
        stream = stream.cast_column("image", HFImage(decode=False)).shuffle(seed=seed, buffer_size=buffer_size)
        records = partial["samples"] if partial else []
        seen = set()
        previous = -1
        for record in records:
            path = (folder / record["path"]).resolve()
            if (not path.is_relative_to(folder.resolve()) or record["sha256"] in seen
                    or record["shuffled_stream_position"] <= previous
                    or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]):
                raise ValueError("Partial streaming image/hash/order changed")
            seen.add(record["sha256"])
            previous = record["shuffled_stream_position"]
        if len(records) > 2400:
            raise ValueError("Partial cache exceeds the image budget")
        (folder / "images").mkdir(parents=True, exist_ok=True)
        class_to_idx = dict(zip(names, range(len(names))))
        def snapshot():
            write_json(progress, {"source": source, "class_to_idx": class_to_idx, "samples": records})
        snapshot()
        print(f"Streaming ImageNet-train seed={seed}: {len(records)}/2400; buffer={buffer_size}; no global Parquet scan", flush=True)
        try:
            if len(records) < 2400:
                for position, sample in enumerate(stream):
                    if position <= previous:
                        continue
                    raw = sample["image"]["bytes"]
                    if not raw:
                        raise ValueError("Expected original encoded image bytes")
                    checksum = hashlib.sha256(raw).hexdigest()
                    if checksum in seen:
                        continue
                    with Image.open(io.BytesIO(raw)) as image:
                        image.convert("RGB").load()
                    relative = f"images/{checksum}.img"
                    path = folder / relative
                    if not path.resolve().is_relative_to(folder.resolve()):
                        raise ValueError("Image path escapes cache")
                    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                        raise ValueError("Conflicting cached image bytes")
                    if not path.exists():
                        path.write_bytes(raw)
                    records.append({"path": relative, "label": int(sample["label"]), "sha256": checksum,
                                    "source_path": sample["image"].get("path"), "shuffled_stream_position": position})
                    seen.add(checksum)
                    if len(records) % 100 == 0:
                        snapshot()
                        print(f"ImageNet-train seed={seed}: {len(records)}/2400", flush=True)
                    if len(records) == 2400:
                        break
        finally:
            snapshot()
        if len(records) != 2400:
            raise ValueError("Stream ended before 2400 distinct images")
        write_json(destination, {"source": source, "class_to_idx": class_to_idx, "samples": records})
        dataset = CachedTrain(folder)
    if dataset.source_metadata["revision"] == REVISION and buffer_size == 1000:
        verify_selection(dataset, seed)
    write_json(folder / "selection.json", {"source": dataset.source_metadata,
        "images": [{key: record.get(key) for key in ("sha256", "source_path", "shuffled_stream_position")} for record in dataset.records]})
    for path, count in zip(manifests, (800, 2400)):
        save_manifest(path, make_manifest(dataset, range(count), "train", seed))
    return dataset
