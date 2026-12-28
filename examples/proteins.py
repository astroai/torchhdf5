"""Finds the proteins that are most like each other, and writes them into a table.

    python examples/proteins.py [FILE.h5 [RESULT.h5]]

The file has a dataset for each protein, with numbers that a language model for proteins has found for it. Those of many
kinds of living things are at https://www.uniprot.org/help/downloads#embeddings, for example of the bacterium E. coli.
Without a file, it makes a small one that is arranged in the same way.
"""

import sys
import tempfile
from pathlib import Path

import torch

import torchhdf5 as h5


def make_file(path, families=100, size=8):
    """Families of proteins, which are close to each other."""
    centers = torch.randn(families, 1, 256)
    members = (centers + 0.3 * torch.randn(families, size, 256)).half()
    h5.save(path, {f"P{i:02}{j}": members[i, j] for i in range(families) for j in range(size)})
    return path


def main(path, result, count=5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # All datasets are read at the same time, straight to the device.
    proteins = h5.load(path, device=device)
    names = list(proteins)
    places = torch.nn.functional.normalize(torch.stack(list(proteins.values())).float(), dim=1)
    print(f"{len(names)} proteins with {places.shape[1]} numbers each")

    with h5.File(result, "w") as file:
        table = file.create_dataset(
            "alike",
            shape=(0,),
            maxshape=(None,),
            dtype={"protein": str, "other": str, "alike": "float32"},
        )
        table.attrs["source"] = Path(path).name
        for start in range(0, len(names), 1024):
            alike = places[start : start + 1024] @ places.T
            # Everything is most like itself.
            alike[torch.arange(len(alike)), start + torch.arange(len(alike))] = -1
            best, others = alike.topk(count, dim=1)
            table.append(
                {
                    "protein": [names[start + i] for i in range(len(best)) for _ in range(count)],
                    "other": [names[i] for i in others.flatten().tolist()],
                    "alike": best.flatten().cpu(),
                }
            )
        first = table[: 2 * count]
        for protein, other, alike in zip(first["protein"], first["other"], first["alike"].tolist()):
            print(f"{protein} {other} {alike:.3f}")
        return len(table)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        source = sys.argv[1] if sys.argv[1:] else make_file(Path(folder) / "proteins.h5")
        main(source, *(sys.argv[2:3] or [Path(folder) / "alike.h5"]))
