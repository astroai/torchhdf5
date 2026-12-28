"""Says how the pressure of the air will be in six hours, everywhere on Earth.

    python examples/weather.py [FILE.nc]

The file is netCDF-4, which is HDF5. It has one map for every six hours, such as
https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis2/surface/pres.sfc.2020.nc. Without a file, it makes a small one that
is arranged in the same way.
"""

import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

import torchhdf5 as h5


def make_file(path, count=400):
    """Waves that go around the Earth with different speeds."""
    lat, lon, time = torch.linspace(90, -90, 19), torch.arange(0, 360, 10.0), torch.arange(count) * 6.0
    pressure = torch.full((count, len(lat), len(lon)), 1e5)
    for waves, speed in (2, 1.0), (3, 2.0), (5, 3.0):
        angle = torch.deg2rad(waves * lon - speed * time[:, None])
        pressure += 800 * torch.sin(angle)[:, None] * torch.deg2rad(lat).cos()[None, :, None]
    with h5.File(path, "w") as file:
        file.create_dataset("pres", data=pressure, chunks=(1, len(lat), len(lon)), compression="gzip")
        for axis, (name, values) in enumerate({"time": time, "lat": lat, "lon": lon}.items()):
            file[name] = values
            file[name].make_scale(name)
            file["pres"].dims[axis].attach_scale(file[name])
    return path


class Around(nn.Module):
    """A convolution on a map whose left side goes on at its right side."""

    def __init__(self, before, after):
        super().__init__()
        self.convolution = nn.Conv2d(before, after, 5, padding=(2, 0))

    def forward(self, maps):
        return self.convolution(nn.functional.pad(maps, (2, 2, 0, 0), mode="circular"))


def main(path, epochs=3):
    torch.manual_seed(0)
    with h5.File(path) as file:
        pressure = h5.Decoded(file["pres"])
        # Three maps in a row: two that are known, and the one after them.
        samples = h5.Samples(maps=pressure, window=3)
        train, valid = samples.only(slice(0, len(samples) * 3 // 4)), samples.only(slice(len(samples) * 3 // 4, None))
        some = pressure[:200]
        mean, spread = some.mean(0), (some[1:] - some[:-1]).std()
        # A map has as many points at the poles as at the equator, but the places are smaller.
        area = torch.deg2rad(file["pres"].dims[1][0][...]).cos().clamp(min=0)[:, None]
        area = area / area.mean()

        model = nn.Sequential(Around(2, 32), nn.GELU(), Around(32, 32), nn.GELU(), Around(32, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

        def errors(maps):
            """How wrong the model is about the change, and how wrong somebody is who says that nothing changes."""
            maps = (maps - mean) / spread
            change = maps[:, 2] - maps[:, 1]
            now, before = maps[:, 1], maps[:, 1] - maps[:, 0]
            found = model(torch.stack([now / 10, before], 1)).squeeze(1)
            return ((found - change) ** 2 * area).mean(), (change**2 * area).mean()

        for epoch in range(epochs):
            for batch in train.batches(8, seed=epoch):
                loss, _ = errors(batch["maps"])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.inference_mode():
                found = torch.tensor([errors(batch["maps"]) for batch in valid.batches(32, shuffle=False)])
            model_error, no_change = (found.mean(0).sqrt() * spread).tolist()
            print(f"epoch {epoch}: it is wrong by {model_error:.0f} Pa, and without a change by {no_change:.0f} Pa")
    return model_error / no_change


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(*(sys.argv[1:2] or [make_file(Path(folder) / "pres.nc")]))
