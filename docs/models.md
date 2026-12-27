# Models and checkpoints

```python
import torch
import torchhdf5 as h5

model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2))
optimizer = torch.optim.AdamW(model.parameters())
model(torch.randn(4, 8)).sum().backward()
optimizer.step()
```

## Checkpoints

```python
h5.save("checkpoint.h5", {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 3})

checkpoint = h5.load("checkpoint.h5")
checkpoint["epoch"]  # 3
optimizer.load_state_dict(checkpoint["optimizer"])
model.load_state_dict(checkpoint["model"])  # <All keys matched successfully>
```

`h5.save` takes a dict of tensors, numbers, texts, None, types, devices, and of lists, tuples and dicts of all that,
such as the state of a model, an optimizer, a scheduler, and of the random numbers. `h5.load` gives back the same. A
tensor that is there twice is in the file once, and comes back as one. Sparse tensors, `bfloat16` and floats of 8 bits
work too.

There is no pickle in the file, so a file from somebody else runs no code. An object of any other class is an error when
you save it.

The file gets its name when it is complete. If the program ends too early, there is no half file, and with
`replace=True` the old one is still there.

Tensors are plain datasets under the names of the dict, so every other program with HDF5 reads them. What HDF5 has no
type for, such as whether something was a list or a tuple, is in the attribute `torchhdf5 notes` as JSON.

## Weights alone

```python
h5.save_model(model, "model.h5")
h5.load_model(model, "model.h5")  # <All keys matched successfully>
h5.load_model(model, "checkpoint.h5", group="model")  # <All keys matched successfully>
```

`h5.load_model` reads right into the memory that the model has, on whatever device that is, so there is no second copy
of the weights. It has the same answer and errors as `model.load_state_dict`. A model that was made without memory gets
it here:

```python
with torch.device("meta"):
    large = torch.nn.Linear(8, 16)
h5.save_model(torch.nn.Linear(8, 16), "large.h5")
h5.load_model(large, "large.h5", device="cpu")  # <All keys matched successfully>
large.weight.device  # torch.device('cpu')
```

One weight, or a part of it, or some of them:

```python
file = h5.File("model.h5")
file["0.weight"][:2, :3].shape  # (2, 3)
sorted(file.load(["0.bias", "2.bias"]))  # ['0.bias', '2.bias']
```

## Models of Keras

`h5.load_keras(model, path, names)` takes the weights that Keras has written into a model of PyTorch with the same
layers, and turns their axes: from `.weights.h5`, `.h5` and `.keras` files, and the `tf_model.h5` of Hugging Face. A
module gets the layer whose name ends with its own, and `names` says it for the others. `h5.keras_layers(path)` lists
the layers.

```python no-test
names = dict(zip(["conv1", "norm1", "fc"], h5.keras_layers("model.keras")))
h5.load_keras(model, "model.keras", names)
```
