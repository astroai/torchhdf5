"""Trains a model, and goes on where it was if somebody stops it at any moment.

    python examples/go_on.py [FOLDER]

Start it, stop it with Ctrl-C or in any other way, and start it again with the same folder. It ends with the same numbers
as without a stop. In the folder, `state.h5` has everything that is needed to go on, and `log.h5` has the losses.
"""

import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

import torchhdf5 as h5


def make_data(path):
    inputs = torch.randn(20_000, 32, generator=torch.Generator().manual_seed(1))
    h5.save(path, {"input": inputs, "output": inputs[:, :4].sum(1).sin()}, chunks=1000)


def main(folder, steps=600, every=100, stop_at=None):
    folder = Path(folder)
    if not (folder / "data.h5").exists():
        make_data(folder / "data.h5")
    file = h5.File(folder / "data.h5")
    samples = h5.Samples(input=file["input"], output=file["output"])
    each_epoch = len(samples.batches(128))

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    step = 0
    if (folder / "state.h5").exists():
        state = h5.load(folder / "state.h5")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"it goes on after step {step}")

    losses = []
    while step < steps:
        # The seed says in which order the rows of an epoch come, and `start` leaves out the batches that were there already.
        for batch in samples.batches(128, seed=step // each_epoch, start=step % each_epoch):
            loss = nn.functional.mse_loss(model(batch["input"]).squeeze(1), batch["output"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            step += 1
            if step % every == 0:
                with h5.File(folder / "log.h5", "a") as log:
                    if "loss" not in log:
                        log.create_dataset("loss", shape=(0,), maxshape=(None,), dtype="float32")
                    # If it was stopped between the two files, the log has some steps more than the state.
                    log["loss"].resize(step - every, axis=0)
                    log["loss"].append(torch.stack(losses))
                losses = []
                # The new file gets the name of the old one when it is complete, so one of them is always there.
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
                h5.save(folder / "state.h5", state, replace=True)
                print(f"step {step}: the loss is {loss.item():.4f}")
            if step == stop_at:
                raise KeyboardInterrupt
            if step == steps:
                break
    return h5.load(folder / "log.h5")["loss"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(*(sys.argv[1:2] or [folder]))
