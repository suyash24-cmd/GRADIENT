"""Fixed splits and hash-checked UCI data. No fitted preprocessing."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
HASHES = {"uci.zip": "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
          "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
          "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"}


def digits(cache, member):
    archive = cache / "uci.zip"
    if not archive.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as response:
            content = response.read()
        if sha256(content).hexdigest() != HASHES["uci.zip"]:
            raise ValueError("downloaded archive hash mismatch")
        archive.write_bytes(content)
    content = archive.read_bytes()
    if sha256(content).hexdigest() != HASHES["uci.zip"]:
        raise ValueError("cached UCI archive hash mismatch")
    with ZipFile(BytesIO(content)) as files:
        raw = files.read(member)
    if sha256(raw).hexdigest() != HASHES[member]:
        raise ValueError(f"unexpected bytes in {member}")
    rows = np.loadtxt(BytesIO(raw), delimiter=",", dtype=np.int32)
    return rows[:, :-1].astype(np.float32) / PROTOCOL["digits"]["feature_divisor"], rows[:, -1].astype(np.int64)


def moons(rng, dtype):
    cfg = PROTOCOL["moons"]
    n = cfg["samples_per_class"]
    angle = np.linspace(0, np.pi, n)
    upper = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    lower = np.stack((1 - np.cos(angle), .5 - np.sin(angle)), axis=1)
    features = np.concatenate((upper, lower)) + rng.normal(0, cfg["noise_std"], (2*n, 2))
    return features.astype(dtype), np.repeat(np.arange(2, dtype=np.int64), n)


def split_indices(labels, rng, validation_fraction, test_fraction=0):
    """Per-class nearest integer counts, then preserve source order within each split."""
    train, val, test = [], [], []
    for cls in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == cls))
        a = round(len(indices) * validation_fraction)
        b = a + round(len(indices) * test_fraction)
        val.extend(indices[:a])
        test.extend(indices[a:b])
        train.extend(indices[b:])
    return {k: np.sort(np.array(v, np.intp)) for k, v in
            (("train", train), ("validation", val), ("test", test))}


def build_model(widths, rng, dtype):
    from gradient import nn

    layers = []
    for i, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        hidden = i < len(widths) - 2
        layers.append(nn.Linear(inputs, outputs, rng=rng, dtype=dtype, init="he" if hidden else "xavier"))
        if hidden:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)
