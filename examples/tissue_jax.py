"""The same as tissue.py, with JAX: finds tumours in pictures of tissue.

python examples/tissue_jax.py [IMAGES.h5 LABELS.h5]
"""

import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp

import torchhdf5 as h5

WIDTHS = 3, 16, 32, 64


def make_files(folder):
    """Noise, with a brighter place in the middle if there is a tumour."""
    one, other = jax.random.split(jax.random.key(1))
    labels = jax.random.randint(one, (1000, 1, 1, 1), 0, 2, jnp.uint8)
    images = jax.random.randint(other, (1000, 96, 96, 3), 0, 200, jnp.uint8)
    images = images.at[:, 40:56, 40:56].add(55 * labels)
    h5.save(folder / "x.h5", {"x": images}, chunks=(32, 96, 96, 3), compression="gzip")
    h5.save(folder / "y.h5", {"y": labels})
    return folder / "x.h5", folder / "y.h5"


def network(weights, images):
    values = images / 255 - 0.5
    for kernel, bias in weights["layers"]:
        layout = ("NHWC", "HWIO", "NHWC")
        values = jax.lax.conv_general_dilated(values, kernel, (2, 2), "SAME", dimension_numbers=layout) + bias
        # Each channel gets the same spread, so that the network learns quickly.
        mean, spread = values.mean((1, 2, 3), keepdims=True), values.std((1, 2, 3), keepdims=True)
        values = jax.nn.relu((values - mean) / (spread + 1e-5))
    return values.max((1, 2)) @ weights["last"]


def first_weights(key):
    layers = []
    for a, b in zip(WIDTHS, WIDTHS[1:]):
        key, own = jax.random.split(key)
        layers.append((jax.random.normal(own, (3, 3, a, b)) * (2 / (9 * a)) ** 0.5, jnp.zeros(b)))
    return {"layers": layers, "last": jnp.zeros(WIDTHS[-1])}


@jax.jit
def step(weights, speeds, images, labels):
    def loss(weights):
        found = network(weights, images)
        return jnp.mean(jnp.logaddexp(0, found) - found * labels.reshape(-1))

    speeds = jax.tree.map(lambda speed, change: 0.9 * speed - 0.02 * change, speeds, jax.grad(loss)(weights))
    return jax.tree.map(jnp.add, weights, speeds), speeds


def main(images, labels, epochs=3):
    samples = h5.Samples(image=h5.File(images, library="jax")["x"], label=h5.File(labels, library="jax")["y"])
    numbers = jax.random.permutation(jax.random.key(0), len(samples))
    tests, train = samples.only(numbers[: len(samples) // 5]), samples.only(numbers[len(samples) // 5 :])

    weights = first_weights(jax.random.key(0))
    speeds = jax.tree.map(jnp.zeros_like, weights)
    for epoch in range(epochs):
        # Batches of the same size, so that JAX compiles the step only once.
        for batch in train.batches(32, seed=epoch, drop_last=True):
            weights, speeds = step(weights, speeds, batch["image"], batch["label"])
        right = [
            (network(weights, batch["image"]) > 0) == batch["label"].reshape(-1)
            for batch in tests.batches(200, shuffle=False)
        ]
        share = jnp.concatenate(right).mean().item()
        print(f"epoch {epoch}: {share:.1%} of {len(tests)} new pictures are right")
    return share


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(*(sys.argv[1:3] or make_files(Path(folder))))
