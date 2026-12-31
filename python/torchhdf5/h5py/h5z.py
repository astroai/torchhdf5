"""The low-level functions about filters."""

from .. import _native
from .._filters import Plugin, h5py_file, meet_hdf5

CLASS_T_VERS = 1
FILTER_ERROR = -1
FILTER_NONE = FILTER_ALL = 0
FILTER_DEFLATE, FILTER_SHUFFLE, FILTER_FLETCHER32, FILTER_SZIP, FILTER_NBIT, FILTER_SCALEOFFSET = range(1, 7)
FILTER_RESERVED, FILTER_LZF, FILTER_MAX = 256, 32000, 65535
FLAG_DEFMASK, FLAG_INVMASK, FLAG_MANDATORY, FLAG_OPTIONAL = 0x00FF, 0xFF00, 0, 1
FLAG_REVERSE, FLAG_SKIP_EDC = 0x0100, 0x0200
SZIP_ALLOW_K13_OPTION_MASK, SZIP_CHIP_OPTION_MASK, SZIP_EC_OPTION_MASK, SZIP_NN_OPTION_MASK = 1, 2, 4, 32
SZIP_MAX_PIXELS_PER_BLOCK = 32
SO_FLOAT_DSCALE, SO_FLOAT_ESCALE, SO_INT = range(3)
SO_INT_MINBITS_DEFAULT = 0
FILTER_CONFIG_ENCODE_ENABLED, FILTER_CONFIG_DECODE_ENABLED = 1, 2
ERROR_EDC, DISABLE_EDC, ENABLE_EDC, NO_EDC = range(-1, 3)

# The names of the filters that are a part of torchhdf5.
NAMES = {
    1: b"deflate", 2: b"shuffle", 3: b"fletcher32", 4: b"szip", 5: b"nbit", 6: b"scaleoffset", 307: b"bzip2",
    32000: b"lzf", 32001: b"blosc", 32004: b"lz4", 32008: b"bitshuffle", 32013: b"zfp", 32015: b"zstd", 32018: b"fcidecomp",
    32020: b"vbz", 32022: b"bitgroom", 32023: b"granular bitround", 32026: b"blosc2", 32032: b"bitround",
}  # fmt: skip

# The package hdf5plugin tells its filters to find the HDF5 library through this file of h5py. They need it for new datasets.
__file__ = h5py_file("h5z") or __file__
meet_hdf5()


def filter_avail(filter_code):
    """Whether chunks with this filter can be read or written."""
    return 0 < filter_code <= FILTER_MAX and any(_native._knows_filter(filter_code))


def get_filter_info(filter_code):
    """Whether a filter can read and write, as FILTER_CONFIG_ flags."""
    can_read, can_write = filter_avail(filter_code) and _native._knows_filter(filter_code) or (False, False)
    if not can_read and not can_write:
        raise RuntimeError(f"Filter info not retrieved (required filter {filter_code} is not registered)")
    return FILTER_CONFIG_DECODE_ENABLED * can_read | FILTER_CONFIG_ENCODE_ENABLED * can_write


def register_filter(cls_pointer_address):
    """Registers a filter that was written in C, which is at this address. torchhdf5 uses it for what it cannot do itself."""
    Plugin(cls_pointer_address).register()
    return True


def unregister_filter(filter_code):
    """Forgets a filter. Those that are a part of torchhdf5 stay."""
    if not _native._register_filter(filter_code) and filter_code not in NAMES:
        raise RuntimeError("Unable to unregister filter (filter is not registered)")
    return True
