"""E1 from the A1 local manifest or an already prepared A3 validation cache."""
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from src.common import digest, read_json
from src.data.imagenet import subset_from_manifest
from src.data.transforms import resize, to_tensor


class E1Images(Dataset):
    def __init__(self, samples, provenance):
        self.samples, self.provenance = samples, provenance

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, _, identity = self.samples[index]
        with Image.open(path) as image:
            # Same 224x224 bilinear resize as A1 feature evaluation, not A3's
            # classification crop; normalization happens inside FeatureModel.
            pixels = to_tensor(resize(image.convert("RGB")))
        return pixels, identity


def load_e1(a1_output, imagenet=None, assets=None):
    from src.analysis.mechanism_data import validation_id
    if (imagenet is None) == (assets is None):
        raise ValueError("Choose exactly one of --imagenet or --assets")
    if imagenet is not None:
        from torchvision.datasets import ImageFolder
        val = ImageFolder(Path(imagenet) / "val")
        source = Path(a1_output) / "manifests/e1.json"
        subset, checksum = subset_from_manifest(val, source, "val", 10000)
        samples = [(val.samples[i][0], val.samples[i][1], validation_id(val.samples[i][0]))
                   for i in subset.indices]
        provenance = {"kind": "A1 local E1 manifest", "manifest": str(source.resolve()),
                      "manifest_sha256": checksum}
    else:
        from src.downstream.data import validation_index
        records = validation_index(assets)["samples"][:10000]
        samples = [(str(Path(assets) / "imagenet_val/images" / row["file"]), row["label"],
                    validation_id(row["file"])) for row in records]
        provenance = {"kind": "verified A3 original ImageNet validation cache",
                      "assets": str(Path(assets).resolve()), "records_sha256": digest(records)}
        # Streaming A1 does not create e1.json; if one exists, verify identities.
        source = Path(a1_output) / "manifests/e1.json"
        if source.exists():
            manifest = read_json(source)
            expected = [(validation_id(row[0]), row[1]) for row in manifest["samples"]]
            from src.common import PROTOCOL
            if (manifest.get("protocol") != PROTOCOL or manifest.get("split") != "val"
                    or expected != [(s[2], s[1]) for s in samples]):
                raise ValueError("A3 E1 cache differs from A1 E1 manifest")
            provenance["a1_manifest_sha256"] = digest(manifest)
    if [row[2] for row in samples] != list(range(1, 10001)):
        raise ValueError("E1 must contain original validation IDs 1..10000 in order")
    for path, _, _ in samples:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    return E1Images(samples, provenance)
