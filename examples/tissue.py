"""Finds tumours in pictures of tissue, with a small network for images.

    python examples/tissue.py [IMAGES.h5 LABELS.h5]

The files are those of PatchCamelyon, see https://github.com/basveeling/pcam. Without them, it makes small ones that are
arranged in the same way.
"""

import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

import torchhdf5 as h5


def make_files(folder):
    """Noise, with a brighter place in the middle if there is a tumour."""
    labels = torch.randint(0, 2, (1000, 1, 1, 1), dtype=torch.uint8)
    images = torch.randint(0, 200, (1000, 96, 96, 3), dtype=torch.uint8)
    images[:, 40:56, 40:56] += 55 * labels
    h5.save(folder / "x.h5", {"x": images}, chunks=(32, 96, 96, 3), compression="gzip")
    h5.save(folder / "y.h5", {"y": labels})
    return folder / "x.h5", folder / "y.h5"


def network():
    layers, width = [], 3
    for wider in 16, 32, 64:
        layers += [nn.Conv2d(width, wider, 3, stride=2), nn.GroupNorm(1, wider), nn.ReLU()]
        width = wider
    return nn.Sequential(*layers, nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(width, 1), nn.Flatten(0))


def main(images, labels, epochs=3):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    samples = h5.Samples(image=h5.File(images, device=device)["x"], label=h5.File(labels, device=device)["y"])
    numbers = torch.randperm(len(samples))
    tests, train = samples.only(numbers[: len(samples) // 5]), samples.only(numbers[len(samples) // 5 :])

    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

    def found(images):
        """The whole numbers of the pictures become floats on the GPU, which is quicker than to bring floats there."""
        return model(images.permute(0, 3, 1, 2) / 128 - 1)

    for epoch in range(epochs):
        for batch in train.batches(32, seed=epoch):
            loss = nn.functional.binary_cross_entropy_with_logits(
                found(batch["image"]), batch["label"].flatten().float()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            right = [
                (found(batch["image"]) > 0) == batch["label"].flatten() for batch in tests.batches(256, shuffle=False)
            ]
        share = torch.cat(right).float().mean().item()
        print(f"epoch {epoch}: {share:.1%} of {len(tests)} new pictures are right")
    return share


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(*(sys.argv[1:3] or make_files(Path(folder))))
