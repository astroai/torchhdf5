"""Makes a picture of the raw data of a scanner for magnetic resonance.

    python examples/scanner.py [FILE.h5 [PICTURE.pgm]]

The file is in the format of https://ismrmrd.github.io, such as https://zenodo.org/records/807635. Each row is a table of
what is known about one line of the scan, and a list of complex numbers: those of all antennas, one after the other.
Without a file, it makes a small one that is arranged in the same way.
"""

import sys
import tempfile
from pathlib import Path

import torch

import torchhdf5 as h5

NOISE = 1 << 18  # The flag of lines that only measure the noise.
CENTERED = {"dim": (-2, -1), "norm": "ortho"}


def make_file(path, lines=64, antennas=4):
    """A bright disk, as four antennas around it hear it."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, lines), torch.linspace(-2, 2, 2 * lines), indexing="ij")
    disk = ((x**2 + y**2) < 0.5).float()
    places = [(-1, -1), (-1, 1), (1, -1), (1, 1)][:antennas]
    heard = torch.stack([disk * torch.exp(-((x - a) ** 2) - (y - b) ** 2) for a, b in places])
    waves = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(heard.to(torch.complex64), (-2, -1)), **CENTERED), (-2, -1)
    )
    order = torch.randperm(lines)
    head = {
        "flags": torch.zeros(lines, dtype=torch.uint64),
        "number_of_samples": torch.full((lines,), 2 * lines, dtype=torch.uint16),
        "active_channels": torch.full((lines,), antennas, dtype=torch.uint16),
        "idx": {"kspace_encode_step_1": order.to(torch.uint16)},
    }
    values = torch.view_as_real(waves[:, order].transpose(0, 1)).reshape(lines, -1)
    with h5.Writer(path) as file:
        file.write("dataset/data", {"head": head, "data": h5.Ragged.of(list(values))}, table=True)
    return path


def main(path, picture):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with h5.File(path, device=device) as file:
        rows = file["dataset/data"][...]
    head, values = rows["head"], rows["data"]
    antennas, samples = (int(head[name][-1]) for name in ("active_channels", "number_of_samples"))
    lines = head["idx"]["kspace_encode_step_1"].long()
    is_wanted = (head["flags"].long() & NOISE) == 0

    # The lists are one tensor in memory, in which all of them have the same length here.
    waves = torch.view_as_complex(values.values.reshape(-1, antennas, samples, 2))[is_wanted]
    lines = lines[is_wanted]
    # Some lines come more than once, so take their mean.
    count = int(lines.max()) + 1
    total = torch.zeros(count, antennas, samples, dtype=torch.complex64, device=device).index_add_(0, lines, waves)
    total /= lines.bincount(minlength=count).clamp(min=1)[:, None, None]

    space = torch.fft.ifftshift(total.transpose(0, 1), (-2, -1))
    pictures = torch.fft.fftshift(torch.fft.ifft2(space, **CENTERED), (-2, -1))
    # The scanner looks at twice the width that is wanted, and all antennas together make one picture.
    seen = pictures[:, :, samples // 4 : -(samples // 4)].abs().square().sum(0).sqrt()
    print(f"{len(lines)} lines of {antennas} antennas make a picture with {seen.shape[0]} x {seen.shape[1]} points")

    grey = (255 * (seen / seen.quantile(0.99)).clamp(max=1)).to(torch.uint8).cpu()
    Path(picture).write_bytes(f"P5 {grey.shape[1]} {grey.shape[0]} 255\n".encode() + bytes(grey.flatten().tolist()))
    return seen


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        source = sys.argv[1] if sys.argv[1:] else make_file(Path(folder) / "scan.h5")
        main(source, *(sys.argv[2:3] or [Path(folder) / "picture.pgm"]))
