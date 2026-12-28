"""Teaches a robot arm to do what a person has shown it, from recorded episodes.

    python examples/robot.py [FILE.hdf5]

The file is one of robomimic, see https://robomimic.github.io: a group for each episode, and in it a dataset for the
actions and one for each thing that was measured. Without it, it makes a small one that is arranged in the same way.
"""

import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

import torchhdf5 as h5

SEEN = "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"
WINDOW = 10


def make_file(path):
    """The arm goes to the object, and the action is the way that is left."""
    with h5.File(path, "w") as file:
        for i in range(200):
            steps = int(torch.randint(20, 30, ()))
            goal, place = torch.rand(3), torch.rand(3)
            seen, actions = [], []
            for _ in range(steps):
                action = 0.2 * (goal - place)
                seen.append(place)
                actions.append(torch.cat([action, torch.zeros(3), torch.tensor([1.0 if action.norm() < 0.01 else -1])]))
                place = place + action
            file[f"data/demo_{i}"] = {
                "actions": torch.stack(actions),
                "obs": {
                    "robot0_eef_pos": torch.stack(seen),
                    "robot0_eef_quat": torch.tensor([[0.0, 0, 0, 1]]).repeat(steps, 1),
                    "robot0_gripper_qpos": torch.randn(steps, 2) * 0.01,
                    "object": torch.cat([goal, torch.zeros(7)]).repeat(steps, 1),
                },
            }
        names = file["data"].keys()
        file["mask"] = {"train": names[:160], "valid": names[160:]}
    return path


def main(path, epochs=5):
    torch.manual_seed(0)
    file = h5.File(path)

    def windows(which):
        """Some steps in a row, which are all of the same episode."""
        episodes = [file["data"][name] for name in file[f"mask/{which}"][...]]
        parts = {name: [episode[f"obs/{name}"] for episode in episodes] for name in SEEN}
        parts["actions"] = [episode["actions"] for episode in episodes]
        return h5.Samples(parts, window=WINDOW, dtypes=dict.fromkeys(parts, "float32"))

    train, valid = windows("train"), windows("valid")
    inputs = sum(train.datasets[name].shape[1] for name in SEEN)
    outputs = train.datasets["actions"].shape[1]

    # It looks at one step, and says what to do in all steps of the window.
    model = nn.Sequential(
        nn.BatchNorm1d(inputs), nn.Linear(inputs, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
        nn.Linear(256, WINDOW * outputs), nn.Unflatten(1, (WINDOW, outputs)),
    )  # fmt: skip
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def loss_of(batch):
        seen = torch.cat([batch[name][:, 0] for name in SEEN], 1)
        return nn.functional.smooth_l1_loss(model(seen), batch["actions"])

    for epoch in range(epochs):
        model.train()
        for batch in train.batches(64, seed=epoch):
            optimizer.zero_grad()
            loss_of(batch).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            losses = [loss_of(batch).item() for batch in valid.batches(64, shuffle=False)]
        loss = sum(losses) / len(losses)
        print(f"epoch {epoch}: the loss for new episodes is {loss:.4f}")
    return loss


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(*(sys.argv[1:2] or [make_file(Path(folder) / "robot.hdf5")]))
