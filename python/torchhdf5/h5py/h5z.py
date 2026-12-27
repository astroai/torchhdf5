"""The low-level functions about filters."""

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

# The filters whose chunks can be read, and those with which new datasets can be written.
NAMES = {
    1: b"deflate", 2: b"shuffle", 3: b"fletcher32", 4: b"szip", 5: b"nbit", 6: b"scaleoffset", 307: b"bzip2",
    32000: b"lzf", 32001: b"blosc", 32004: b"lz4", 32008: b"bitshuffle", 32013: b"zfp", 32015: b"zstd", 32018: b"fcidecomp",
    32020: b"vbz", 32026: b"blosc2",
}  # fmt: skip
WRITTEN = {1, 2, 3, 6, 32000, 32004, 32015}


def filter_avail(filter_code):
    """Whether chunks with this filter can be read."""
    return filter_code in NAMES


def get_filter_info(filter_code):
    """Whether a filter can read and write, as FILTER_CONFIG_ flags."""
    if filter_code not in NAMES:
        raise ValueError(f"Can't get filter info (filter {filter_code} is not registered)")
    return FILTER_CONFIG_DECODE_ENABLED | (FILTER_CONFIG_ENCODE_ENABLED if filter_code in WRITTEN else 0)


def register_filter(cls_pointer_address):
    raise NotImplementedError("filters that are written for the HDF5 library")


def unregister_filter(filter_code):
    raise NotImplementedError("the filters are a part of torchhdf5")
