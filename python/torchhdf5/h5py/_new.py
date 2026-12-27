"""New datasets: what the arguments of h5py mean for torchhdf5."""

from collections.abc import Mapping

import numpy as np

from .. import _native
from . import _dataset
from ._base import Empty, HLObject, kind_and_array
from ._types import Kind, Number, convert, raw_of


class FilterRefBase(Mapping):
    """A compression with its options, as an argument: `create_dataset(..., **filter)`."""

    filter_id = None
    filter_options = ()

    @property
    def _kwargs(self):
        return {"compression": self.filter_id, "compression_opts": self.filter_options}

    def __hash__(self):
        return hash((self.filter_id, self.filter_options))

    def __eq__(self, other):
        return isinstance(other, FilterRefBase) and hash(self) == hash(other)

    def __len__(self):
        return len(self._kwargs)

    def __iter__(self):
        return iter(self._kwargs)

    def __getitem__(self, name):
        return self._kwargs[name]


class Gzip(FilterRefBase):
    """The compression gzip with a level."""

    filter_id = 1

    def __init__(self, level=4):
        self.filter_options = (level,)


# What HDF5 has for a dataset, and nothing changes here. Chunks are kept by all datasets together, for example.
TUNING = {"rdcc_nbytes", "rdcc_nslots", "rdcc_w0", "allow_unknown_filter", "efile_prefix"}
TUNING |= {"virtual_prefix", "dapl", "lcpl"}


def create(group, name, shape, dtype, data, options, config):
    """Makes a dataset in a group of torchhdf5."""
    if isinstance(data, HLObject) and not isinstance(data, _dataset.Dataset):
        raise TypeError(f"no dataset can be made of {data!r}")
    # What says it to the file: a type with a name, of which there is one for all, or else a message.
    named = dtype._it if isinstance(dtype, HLObject) and isinstance(dtype._it, _native.Datatype) else None
    if isinstance(dtype, HLObject):
        dtype = dtype.dtype
    has_order = options.pop("track_order", None)
    has_order = bool(config.track_order if has_order is None else has_order)
    if data is None and shape is None:
        if dtype is None:
            raise TypeError("One of data, shape or dtype must be specified")
        data = Empty(dtype)
    if isinstance(data, Empty):
        _check(None, options)
        kind = Kind.of(data.dtype if dtype is None else dtype)
        group.create_dataset(name, data=None, dtype=named or kind.message(), track_order=has_order)
        return
    if isinstance(data, _dataset.Dataset):
        data = data[()]
    kind, array = kind_and_array(data, dtype)
    own = kind.axes
    if array is None:
        shape = _axes(shape)
    else:
        array = _elements(kind, array, data)
        known = array.shape[: array.ndim - len(own)]
        shape = known if shape is None else _axes(shape)
        if int(np.prod(shape, dtype=object)) != int(np.prod(known, dtype=object)):
            raise ValueError("Shape tuple is incompatible with data")
        array = array.reshape(shape + own)
    options = _options(kind, shape, options, group.file)
    value = None
    if array is not None:
        # Plain numbers are written from where they are.
        is_direct = isinstance(kind, Number) and kind.is_usual and array.dtype == kind.dtype
        is_direct = is_direct and array.dtype.kind != "c" and array.ndim > 0
        value = np.ascontiguousarray(array) if is_direct else raw_of(kind, array, group.file)
    group.create_dataset(name, shape, named or kind.message(), value, track_order=has_order, **options)


def _axes(shape):
    return (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(length) for length in shape)


def _elements(kind, array, data):
    """The elements of something new with the type that the file gets."""
    base = kind.dtype.base
    if kind.is_plain:
        return convert(array, base)
    if array.dtype != base and array.dtype.kind != "O":
        return np.asarray(_dataset.values_for(array if array.dtype.names is not None else data, kind))
    return array


def _check(shape, options):
    """Whether a dataset without axes, or without any elements, has only options that it can have."""
    what = "Empty" if shape is None else "Scalar"
    names = ("chunks", "compression", "compression_opts", "shuffle", "fletcher32")
    if any(options.get(name) for name in names) or options.get("scaleoffset") is not None:
        raise TypeError(f"{what} datasets don't support chunk/filter options")
    if options.get("maxshape") not in (None, ()):
        raise TypeError(f"{what} datasets cannot be extended")


def _options(kind, shape, options, file):
    """The arguments of torchhdf5 for a new dataset."""
    options = dict(options)
    chunks, most, fill = options.pop("chunks", None), options.pop("maxshape", None), options.pop("fillvalue", None)
    if shape == ():
        _check(shape, {"chunks": chunks, "maxshape": most, **options})
        chunks = most = None
    codec = _codec(options)
    shuffle, checksum = bool(options.pop("shuffle", None)), bool(options.pop("fletcher32", None))
    fill_time, has_times = options.pop("fill_time", None), options.pop("track_times", None)
    if fill_time not in (None, "alloc", "never", "ifset"):
        raise ValueError(f"fill_time must be 'alloc', 'never' or 'ifset', but it is {fill_time!r}")
    if has_times not in (None, True, False):
        raise TypeError("track_times must be either True or False")
    found = {name: options.pop(name) for name in ("scaleoffset", "external") if options.get(name) is not None}
    found |= {"fill_time": fill_time, "track_times": has_times}
    if found.get("scaleoffset") is not None:
        found["scaleoffset"] = _places(kind, found["scaleoffset"], checksum)
    for name in options:
        if name not in TUNING and name not in ("scaleoffset", "external"):
            raise TypeError(f"create_dataset() got an unexpected keyword argument {name!r}")
    if most is True:
        most = (None,) * len(shape)
    chunks, most = _fitting("chunks", chunks, shape), _fitting("maxshape", most, shape)
    if most is not None and any(one is not None and one < length for one, length in zip(most, shape)):
        raise ValueError('"maxshape" must be at least as large as the shape')
    is_packed = codec["compression"] is not None or shuffle or checksum or "scaleoffset" in found
    if chunks is False and (is_packed or most not in (None, shape)):
        raise ValueError("Chunked format required for given storage options")
    if isinstance(chunks, tuple):
        limits = shape if most is None else [max(a, b or 0) if b else None for a, b in zip(shape, most)]
        if any(limit is not None and chunk > max(limit, 1) for chunk, limit in zip(chunks, limits)):
            raise ValueError(
                "Chunk shape must not be greater than data shape in any dimension. "
                f"{chunks} is not compatible with {shape}"
            )
    elif chunks is True or chunks is None and (is_packed or most and "external" not in found):
        chunks = _dataset.guess_chunk(shape, most, kind.dtype.itemsize)
    found |= {"chunks": chunks or None, "maxshape": most, "shuffle": shuffle, "fletcher32": checksum, **codec}
    if fill is not None:
        has_parts = isinstance(fill, tuple) or getattr(getattr(fill, "dtype", None), "names", None) is not None
        if kind.dtype.names is not None and not has_parts:
            raise ValueError(f"{fill!r} is no value for elements with the parts {kind.dtype.names}")
        array = np.asarray(_dataset.values_for(fill, kind))
        found["fillvalue"] = raw_of(kind, np.broadcast_to(array, kind.axes or array.shape), file)
    return found


def _fitting(name, value, shape):
    """The chunks or the limits of a shape, which have a number for each axis."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return value if value is None else bool(value)
    if isinstance(value, (int, np.integer)):
        value = (value,)
    try:
        value = tuple(value)
    except TypeError:
        raise TypeError(f"{name!r} argument must be None or a sequence object") from None
    if len(value) != len(shape):
        raise ValueError(f"{name!r} must have same rank as dataset shape")
    return value


def _codec(options):
    """How the chunks become smaller."""
    codec, more = options.pop("compression", None), options.pop("compression_opts", None)
    if isinstance(codec, FilterRefBase):
        codec, more = codec.filter_id, codec.filter_options
    if codec is None or codec is False:
        if more is not None:
            raise TypeError("Compression method must be specified")
        return {"compression": None}
    if codec is True:
        codec = "gzip"
    elif isinstance(codec, (int, np.integer)):
        if codec in _dataset._LEGACY_GZIP_COMPRESSION_VALS and more is None:
            codec, more = "gzip", int(codec)
        elif codec == Gzip.filter_id:
            codec, more = "gzip", tuple(more or ())[0]
    if codec == "gzip":
        if more is not None and more not in range(10):
            raise ValueError(f"GZIP setting must be an integer from 0-9, not {more!r}")
    elif codec == "lzf":
        if more is not None:
            raise ValueError("LZF compression filter accepts no options")
    elif codec == "szip":
        raise NotImplementedError("szip is read here, and not written. gzip and zstd make smaller files")
    elif isinstance(codec, str):
        raise ValueError(f'Compression filter "{codec}" is unavailable')
    elif codec < 0:
        raise ValueError(f"Invalid filter identification number {codec}")
    elif codec not in WRITTEN:
        raise ValueError(f"Unknown compression filter number: {codec}")
    return {"compression": codec, "compression_opts": more}


# The numbers of the filters that new datasets can have.
WRITTEN = {1, 32000, 32004, 32015}


def _places(kind, scale, checksum):
    """How many bits or how many digits of numbers stay."""
    if scale < 0:
        raise ValueError("scale factor must be >= 0")
    if kind.dtype.kind == "f" and scale is True:
        raise ValueError("integer scaleoffset must be provided for floating point types")
    if kind.dtype.kind not in "iuf":
        raise TypeError("scale/offset filter only supported for integer and floating-point types")
    if checksum:
        raise ValueError("fletcher32 cannot be used with potentially lossy scale/offset filter")
    # The filter finds the number of bits by itself for 0.
    return 0 if scale is True else int(scale)
