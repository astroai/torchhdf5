"""Arranges cells by the genes that are active in them, with a variational autoencoder.

    python examples/cells.py [FILE.h5]

The file is a matrix of 10x Genomics, see https://www.10xgenomics.com/datasets: how often each gene was found in each
cell. Nearly all of these numbers are 0, so the file only has the others: `data` has the numbers, `indices` the genes, and
`indptr` says where each cell begins. Without a file, it makes a small one that is arranged in the same way.
"""

import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

import torchhdf5 as h5


def make_file(path, cells=3000, genes=500, kinds=5):
    """Some kinds of cells, in each of which other genes are active."""
    activity = torch.rand(kinds, genes) ** 6
    kind = torch.randint(0, kinds, (cells,))
    counts = torch.poisson(8 * activity[kind]).int()
    _, indices = torch.nonzero(counts, as_tuple=True)
    ends = (counts > 0).sum(1).cumsum(0)
    matrix = {
        "data": counts[counts > 0],
        "indices": indices,
        "indptr": torch.cat([torch.zeros(1, dtype=torch.int64), ends]),
        "shape": torch.tensor([genes, cells], dtype=torch.int32),
        "features": {"name": [f"gene {i}" for i in range(genes)]},
    }
    h5.save(path, {"matrix": matrix}, compression="gzip")
    return path


class Autoencoder(nn.Module):
    def __init__(self, genes, places=8):
        super().__init__()
        self.inside = nn.Sequential(nn.Linear(genes, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 2 * places))
        self.outside = nn.Sequential(nn.Linear(places, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, genes))

    def forward(self, counts):
        """The loss, and where each cell is."""
        total = counts.sum(1, keepdim=True)
        mean, spread = self.inside(torch.log1p(counts / total * 1e4)).chunk(2, dim=1)
        places = mean + torch.randn_like(mean) * torch.exp(spread / 2)
        # How likely these numbers are, if each gene has its share of the total.
        shares = self.outside(places).log_softmax(1)
        unlikely = -(counts * shares).sum(1) / total.squeeze(1)
        distance = 0.5 * (mean**2 + spread.exp() - 1 - spread).sum(1)
        return (unlikely + 1e-3 * distance).mean(), mean


def main(path, epochs=5, least=200, size=128):
    torch.manual_seed(0)
    matrix = h5.File(path)["matrix"]
    genes = int(matrix["shape"][0])
    begin = matrix["indptr"][...]
    # Most of the drops that were measured have no cell in them.
    cells = torch.nonzero(begin.diff() >= least).squeeze(1)
    print(f"{len(cells)} cells with at least {least} of {genes} genes")

    def counts_of(cells):
        """These cells as a matrix with a column for each gene. All of them are read at once."""
        indices, data = (matrix[name].ranges(begin[cells], begin[cells + 1]) for name in ("indices", "data"))
        counts = torch.zeros(len(cells), genes)
        counts[torch.arange(len(cells)).repeat_interleave(data.offsets.diff()), indices.values] = data.values.float()
        return counts

    model = Autoencoder(genes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for epoch in range(epochs):
        losses = []
        for some in cells[torch.randperm(len(cells))].split(size):
            loss, _ = model(counts_of(some))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        loss = sum(losses) / len(losses)
        print(f"epoch {epoch}: the loss is {loss:.4f}")
    with torch.inference_mode():
        places = torch.cat([model(counts_of(some))[1] for some in cells.split(size)])
    return loss, places


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        made = [] if sys.argv[1:] else [make_file(Path(folder) / "cells.h5")]
        main(*(sys.argv[1:2] or made), **({"least": 1} if made else {}))
