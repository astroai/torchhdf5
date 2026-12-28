# Examples

Whole programs, one for each kind of data. Without a file, each of them makes a small one that is arranged like the real
ones, so they run at once:

```
pip install torch torchhdf5
python examples/robot.py
```

| program | what it does | what it shows |
| --- | --- | --- |
| [tissue.py](tissue.py) | finds tumours in pictures of tissue (PatchCamelyon) | images and labels in two files, samples for training and for tests, the GPU |
| [tissue_jax.py](tissue_jax.py) | the same with JAX | `library="jax"` |
| [robot.py](robot.py) | teaches a robot arm what a person has shown it (robomimic) | windows of steps from many episodes |
| [cells.py](cells.py) | arranges cells by their active genes (10x Genomics) | a sparse matrix, of which any rows are read at once |
| [waves.py](waves.py) | finds out from the waves of a brain if the eyes are open | windows of a long recording, tables with a part for each electrode |
| [weather.py](weather.py) | says how the pressure of the air will be in six hours | netCDF files, and the axes of a dataset |
| [proteins.py](proteins.py) | finds the proteins that are most like each other (UniProt) | thousands of small datasets at once, writing a table |
| [scanner.py](scanner.py) | makes a picture of the raw data of a scanner (ISMRMRD) | lists in a table, complex numbers |
| [go_on.py](go_on.py) | trains, and goes on after a stop at any moment | checkpoints, a log in a file that grows |
| [follow.py](follow.py) | learns from an instrument that is still measuring | a file that one program writes and another one reads |

At the top of each program is where its real files come from. This is what comes out with them, on four cores and without
a GPU:

- `tissue.py` with 1,639 pictures of the validation file: 80.7% of the pictures that it has not seen are right after 3
  epochs, in 3 seconds together.
- `cells.py` with 6.8 million drops, 11,938 of which have a cell: 5 epochs in 36 seconds, nearly all of it for the network.
- `waves.py`: 80% of single seconds are right, from a person that it knows and moments that it does not.
- `weather.py`: wrong by 164 Pa. It would be 261 Pa for somebody who says that nothing changes.
- `scanner.py`: a picture of a heart, from 576 lines of 26 antennas, in 1.3 seconds.

[`rows.rs`](rows.rs) is for Rust, and times single rows of a dataset: `cargo run --release --example rows FILE DATASET`.
