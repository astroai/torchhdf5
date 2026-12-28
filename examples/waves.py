"""Finds out from the waves of a brain if the eyes are open, a second at a time.

    python examples/waves.py [FILE.h5]

The file is an electroencephalogram, https://zenodo.org/records/6596516: a table for each of two recordings, one with open
and one with closed eyes. A row is a moment, and each electrode has a part of its own. Without the file, it makes a small
one that is arranged in the same way.
"""

import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

import torchhdf5 as h5

RATE = 250  # moments in a second


def make_file(path):
    """With closed eyes, there are waves ten times a second at the back of the head."""
    time = torch.arange(60 * RATE) / RATE
    with h5.Writer(path) as file:
        for name in "open", "closed":
            waves = torch.sin(2 * torch.pi * 10 * time) * (name == "closed")
            parts = {"dblock_ticks": torch.arange(len(time)).to(torch.uint32)}
            parts |= {place: 5 * torch.randn(len(time)) for place in ("MiPf", "MiCe", "HEOG")}
            parts |= {place: 5 * torch.randn(len(time)) + 5 * waves for place in ("MiPa", "MiOc")}
            file.write(f"{name}/dblock_0", parts, table=True)
    return path


def main(path, epochs=5):
    torch.manual_seed(0)
    with h5.File(path) as file:
        recordings = [file["open/dblock_0"], file["closed/dblock_0"]]
        # The electrodes on the head, without those at the eyes.
        places = [name for name in recordings[0].fields if name[:2] in ("LL", "RL", "LM", "RM", "LD", "RD", "Mi")]
        seconds = [h5.Samples(seen=recording, window=RATE, stride=RATE // 10) for recording in recordings]

        def both(first, last, size, **options):
            """Batches with as many seconds of one kind as of the other, from this part of both recordings."""
            parts = [one.only(slice(int(first * len(one)), int(last * len(one)))) for one in seconds]
            for batches in zip(*(part.batches(size, **options) for part in parts)):
                waves = [torch.stack([batch["seen"][place] for place in places], 1).float() for batch in batches]
                labels = torch.cat([torch.full((len(one),), float(i)) for i, one in enumerate(waves)])
                waves = torch.cat(waves)
                yield waves - waves.mean(2, keepdim=True), labels

        # A second has another scale in each recording, so only the form of the waves counts.
        model = nn.Sequential(
            nn.GroupNorm(1, len(places)),
            nn.Conv1d(len(places), 32, 25, stride=2), nn.GELU(), nn.Conv1d(32, 32, 9, stride=2), nn.GELU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(32, 1), nn.Flatten(0),
        )  # fmt: skip
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for epoch in range(epochs):
            for waves, labels in both(0, 0.75, 16, seed=epoch):
                loss = nn.functional.binary_cross_entropy_with_logits(model(waves), labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            # The end of both recordings is for the tests. No second of it was seen before, not even a part.
            with torch.inference_mode():
                right = [(model(waves) > 0) == labels.bool() for waves, labels in both(0.8, 1, 64, shuffle=False)]
            share = torch.cat(right).float().mean().item()
            print(f"epoch {epoch}: {share:.1%} of {sum(map(len, right))} new seconds are right")
    return share


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(*(sys.argv[1:2] or [make_file(Path(folder) / "waves.h5")]))
