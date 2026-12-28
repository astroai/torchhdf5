"""Writes files with everything that the format has, by way of h5py."""

import h5py
import hdf5plugin
import numpy as np

VERSIONS = ["earliest", "v108", "v110", "v112", "v114", "latest"]


def numbers(dice, shape, dtype):
    """Numbers that are neither all alike nor all different, so that every filter has something to do."""
    dtype = np.dtype(dtype)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        some = dice.integers(info.min, info.max, shape, dtype.newbyteorder("="), endpoint=True)
        few = dice.integers(0, 100, shape).astype(dtype.newbyteorder("="))
        return np.where(dice.random(shape) < 0.1, some, few).astype(dtype)
    if dtype.kind == "f":
        some = dice.normal(size=shape).round(2) * 10.0 ** dice.integers(-3, 4, shape)
        some = np.where(dice.random(shape) < 0.05, dice.choice([np.nan, np.inf, -np.inf, 0, -0.0], shape), some)
        with np.errstate(over="ignore"):
            return some.astype(dtype)
    if dtype.kind == "c":
        return (numbers(dice, shape, "f8") + 1j * dice.normal(size=shape)).astype(dtype)
    return dice.random(shape) < 0.3


def write_types(file, dice):
    kinds = [
        f"{order}{kind}"
        for order in "<>"
        for kind in ["i2", "i4", "i8", "u2", "u4", "u8", "f2", "f4", "f8", "c8", "c16"]
    ]
    for kind in ["i1", "u1", "?", *kinds]:
        name = kind.replace("<", "little_").replace(">", "big_").replace("?", "bool")
        data = numbers(dice, (37, 11), kind)
        file.create_dataset(f"plain/{name}", data=data)
        file.create_dataset(f"chunked/{name}", data=data, chunks=(5, 4), shuffle=True, compression="gzip")
        file.create_dataset(f"one/{name}", data=data[3, 5])
        file["plain"].attrs[name] = data[:4]
        file["plain"].attrs[f"{name}_one"] = data[0, 0]


def write_texts(file, dice):
    words = ["", "a", "Größe", "日本語", "x" * 300, "tab\there", "\udcff\udc80"]
    some = [words[i] for i in dice.integers(0, len(words), 60)]
    raw = [word.encode("utf-8", "surrogateescape") for word in some]
    file.create_dataset("long", data=raw, dtype=h5py.string_dtype())
    file.create_dataset("long_ascii", data=raw, dtype=h5py.string_dtype("ascii"), chunks=(7,), compression="gzip")
    file.create_dataset("grid", data=np.array(raw, object).reshape(3, 4, 5), dtype=h5py.string_dtype())
    file.create_dataset("fixed", data=np.array([word[:20] for word in raw]), chunks=(11,))
    file.create_dataset("fixed_utf8", data=np.array(raw, h5py.string_dtype("utf-8", 300)))
    file.create_dataset("empty", (0,), h5py.string_dtype())
    file.create_dataset("unwritten", (4,), h5py.string_dtype())
    file["scalar"] = "one text"
    for name, padding in (("spaces", h5py.h5t.STR_SPACEPAD), ("ends", h5py.h5t.STR_NULLTERM)):
        kind = h5py.h5t.C_S1.copy()
        kind.set_size(8)
        kind.set_strpad(padding)
        dataset = h5py.h5d.create(file.id, name.encode(), kind, h5py.h5s.create_simple((4,)))
        texts = [text.ljust(8, b" " if name == "spaces" else b"\0") for text in (b"ab", b" c", b"1234567", b"")]
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array(texts, "S8"), kind)
    file.attrs["text"] = "Größe"
    file.attrs["texts"] = ["a", "", "ccc"]
    file.attrs["bytes"] = np.bytes_(b"fixed")
    file.attrs["fixed"] = np.array([b"a", b"bcd"])
    file.attrs["nothing"] = h5py.Empty("S1")
    file.attrs["nothing_f"] = h5py.Empty("f4")
    file["null"] = h5py.Empty("f8")


def write_compounds(file, dice):
    inner = np.dtype([("x", ">f4"), ("y", "<i2", (2, 3))])
    kind = np.dtype([("id", "<i8"), ("name", "S7"), ("inner", inner), ("flag", "?"), ("pair", inner, (2,))])
    table = np.zeros(101, kind)
    table["id"], table["flag"] = np.arange(101), dice.random(101) < 0.5
    table["name"] = [b"n%d" % i for i in range(101)]
    table["inner"]["x"], table["inner"]["y"] = dice.normal(size=101), dice.integers(-9, 9, (101, 2, 3))
    table["pair"]["x"] = dice.normal(size=(101, 2))
    file.create_dataset("table", data=table)
    file.create_dataset("table_chunked", data=table, chunks=(10,), shuffle=True, compression="gzip", maxshape=(None,))
    gaps = np.dtype({"names": ["b", "a"], "formats": ["<f8", "u1"], "offsets": [9, 3], "itemsize": 24})
    data = np.zeros((6, 5), gaps)
    data["a"], data["b"] = dice.integers(0, 255, (6, 5)), dice.normal(size=(6, 5))
    file.create_dataset("gaps", data=data, chunks=(4, 2))
    mixed = np.dtype([("text", h5py.string_dtype()), ("list", h5py.vlen_dtype("f4")), ("number", "u2")])
    rows = np.zeros(9, mixed)
    for i in range(9):
        rows[i] = ("t" * i, np.arange(i, dtype="f4"), i)
    file.create_dataset("mixed", data=rows, chunks=(4,))
    file.create_dataset("array_type", (7,), np.dtype(("<i4", (2, 3))))[...] = dice.integers(0, 99, (7, 2, 3))
    file.create_dataset("whole_pairs", data=np.ones((5, 4), [("r", "i4"), ("i", "i4")]))
    file.attrs["row"] = table[3]
    file.attrs["rows"] = table[:3]


def write_others(file, dice):
    colors = h5py.enum_dtype({"RED": 0, "GREEN": 1, "BLUE": 42}, "i2")
    file.create_dataset("enum", data=np.array([0, 42, 1, 1]), dtype=colors)
    file.attrs.create("color", 42, dtype=colors)
    lists = file.create_dataset("lists", (6, 3), h5py.vlen_dtype("<i4"), chunks=(2, 2))
    for i in range(6):
        for j in range(3):
            if (i + j) % 4:
                lists[i, j] = dice.integers(0, 99, (i + 2 * j) % 7)
    texts = file.create_dataset("list_of_big", (5,), h5py.vlen_dtype("<f8"))
    for i in range(5):
        texts[i] = dice.normal(size=3 * i)
    file.create_dataset("opaque", data=np.array([b"abc", b"de\0"], "V3"))
    file["group/below"] = np.arange(12).reshape(3, 4)
    places = [file["enum"].ref, file["group"].ref, h5py.Reference(), file["group/below"].ref]
    file.create_dataset("references", data=np.array(places, h5py.ref_dtype), dtype=h5py.ref_dtype)
    below = file["group/below"]
    regions = file.create_dataset("regions", (3,), h5py.regionref_dtype)
    regions[0], regions[1] = below.regionref[1:3, ::2], below.regionref[2, 1]
    file.attrs["reference"] = below.ref
    file.attrs["region"] = below.regionref[0:2, 1:3]
    file["type"] = np.dtype([("a", "i4"), ("b", "f8")])
    file.create_dataset("of_type", (4,), file["type"], fillvalue=np.array((3, 4.5), file["type"].dtype))
    file["group"].attrs.create("of_type", np.array((1, 2.5), file["type"].dtype), dtype=file["type"])
    for bits, at, is_signed in ((12, 0, True), (5, 3, False), (17, 9, True)):
        kind = {12: h5py.h5t.STD_I16LE, 5: h5py.h5t.STD_U8LE, 17: h5py.h5t.STD_I32BE}[bits].copy()
        kind.set_precision(bits)
        kind.set_offset(at)
        kind.set_sign(h5py.h5t.SGN_2 if is_signed else h5py.h5t.SGN_NONE)
        data = dice.integers(-(2 ** (bits - 1)) if is_signed else 0, 2 ** (bits - 1), (20, 9)).astype("i4")
        for name, plist in (("plain", None), ("nbit", nbit())):
            space = h5py.h5s.create_simple((20, 9))
            dataset = h5py.h5d.create(file.id, f"bits_{bits}_{name}".encode(), kind, space, plist)
            dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, data)


def nbit():
    plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    plist.set_chunk((6, 4))
    plist.set_filter(h5py.h5z.FILTER_NBIT, h5py.h5z.FLAG_OPTIONAL)
    return plist


def write_chunks(file, dice):
    """Every kind of index, also with chunks that are missing."""
    data = numbers(dice, (150, 90), "i4")
    shapes = {"fixed": None, "rows": (None, 90), "columns": (150, None), "both": (None, None), "long": (1000, 90)}
    for name, most in shapes.items():
        for filters, options in (("plain", {}), ("gzip", {"compression": "gzip", "compression_opts": 1})):
            for size, chunks in (("small", (7, 4)), ("large", (64, 50)), ("whole", (150, 90))):
                file.create_dataset(f"{name}/{filters}/{size}", data=data, chunks=chunks, maxshape=most, **options)
            part = file.create_dataset(
                f"{name}/{filters}/part", (150, 90), "i4", chunks=(7, 4), maxshape=most, fillvalue=-7, **options
            )
            part[20:33, 41:59] = 5
            part[140, 89] = 6
            file.create_dataset(
                f"{name}/{filters}/none", (150, 90), "i4", chunks=(7, 4), maxshape=most, fillvalue=-7, **options
            )
    early = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    early.set_chunk((7, 4))
    early.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    dataset = h5py.h5d.create(file.id, b"implicit", h5py.h5t.STD_I32LE, h5py.h5s.create_simple((150, 90)), early)
    dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, data.astype("i4"))
    # So many that the indexes have pages, blocks of blocks and several levels.
    many = np.arange(40_000, dtype="i4")
    for name, most in (("fixed", None), ("endless", (None,))):
        file.create_dataset(f"many/{name}", data=many, chunks=(3,), maxshape=most)
        file.create_dataset(f"many/{name}_filter", data=many[:12_000], chunks=(2,), maxshape=most, fletcher32=True)
    grid = many[:20_000].reshape(100, 200)
    file.create_dataset("many/both", data=grid, chunks=(2, 3), maxshape=(None, None))
    file.create_dataset("many/both_filter", data=grid, chunks=(2, 3), maxshape=(None, None), compression="lzf")
    # Longer once, and longer than what was written.
    changed = file.create_dataset("changed", data=data, chunks=(16, 16), maxshape=(None, None), fillvalue=9)
    changed.resize((70, 40))
    changed.resize((200, 100))
    file.create_dataset("cube", data=numbers(dice, (9, 8, 7, 6), "f4"), chunks=(4, 3, 7, 2), compression="lzf")
    file.create_dataset("zero", (0, 5), "f4", chunks=(3, 5), maxshape=(None, 5))
    file.create_dataset("empty_contiguous", (5, 6), "f4", fillvalue=2.5)
    skipped = file.create_dataset("skipped", (20,), "<i8", chunks=(5,), shuffle=True, compression="gzip")
    skipped[...] = np.arange(20)
    skipped.id.write_direct_chunk((5,), np.arange(100, 105, dtype="<i8").tobytes(), filter_mask=0b11)
    compact = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    compact.set_layout(h5py.h5d.COMPACT)
    dataset = h5py.h5d.create(file.id, b"compact", h5py.h5t.STD_I32BE, h5py.h5s.create_simple((5, 6)), compact)
    dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, data[:5, :6].astype("i4"))


def filters():
    """Names of filters, and what h5py wants to hear for them."""
    yield "gzip", {"compression": "gzip", "compression_opts": 9}
    yield "lzf", {"compression": "lzf"}
    yield "shuffle", {"shuffle": True}
    yield "fletcher32", {"fletcher32": True}
    yield "all", {"compression": "gzip", "shuffle": True, "fletcher32": True}
    # Not every h5py can write it.
    if "szip" in h5py.filters.encode:
        yield "szip_nn", {"compression": "szip", "compression_opts": ("nn", 8)}
        yield "szip_ec", {"compression": "szip", "compression_opts": ("ec", 32)}
    for name in ("none", "lz4", "zstd"):
        yield f"bitshuffle_{name}", hdf5plugin.Bitshuffle(cname=name)
    yield "bitshuffle_64", hdf5plugin.Bitshuffle(nelems=64, cname="lz4")
    for name in ("blosclz", "lz4", "lz4hc", "zlib", "zstd"):
        for shuffle in (0, 1, 2):
            yield f"blosc_{name}_{shuffle}", hdf5plugin.Blosc(cname=name, clevel=5, shuffle=shuffle)
            yield f"blosc2_{name}_{shuffle}", hdf5plugin.Blosc2(cname=name, clevel=5, filters=shuffle)
    yield "blosc2_delta", hdf5plugin.Blosc2(cname="zstd", clevel=5, filters=hdf5plugin.Blosc2.DELTA)
    yield "blosc_0", hdf5plugin.Blosc(cname="lz4", clevel=0)
    yield "lz4", hdf5plugin.LZ4()
    yield "lz4_100", hdf5plugin.LZ4(nbytes=100)
    yield "zstd", hdf5plugin.Zstd()
    yield "bzip2", hdf5plugin.BZip2()
    yield "zstd_shuffle", {"shuffle": True, **hdf5plugin.Zstd()}


def write_filters(file, dice):
    for kind in ("u1", "<i2", ">i4", "<f4", "<f8", "c16", "S5"):
        if kind == "S5":
            data = dice.integers(65, 70, (83, 61, 5), "u1").view("S5")[..., 0]
        else:
            data = numbers(dice, (83, 61), kind)
        for name, options in filters():
            if name.startswith("szip") and kind in ("c16", "S5"):
                continue
            for chunks in ((83, 61), (20, 17)):
                path = f"{kind[-2:]}/{name}_{chunks[0]}"
                file.create_dataset(path, data=data, chunks=chunks, **dict(options))
        if kind[-2] in "iu":
            for bits in (0, 7):
                file.create_dataset(f"{kind[-2:]}/scale_{bits}", data=data % 90, chunks=(20, 17), scaleoffset=bits)
            part = file.create_dataset(
                f"{kind[-2:]}/scale_fill", (83, 61), kind, chunks=(20, 17), scaleoffset=0, fillvalue=3
            )
            part[10:40, 20:50] = data[10:40, 20:50] % 50
        if kind in ("<f4", "<f8"):
            data = np.nan_to_num(data, posinf=1, neginf=2)
            file.create_dataset(f"{kind[-2:]}/scale_2", data=data, chunks=(20, 17), scaleoffset=2)
    large = np.cumsum(dice.integers(-3, 4, 300_000)).astype("i4")
    for name, options in filters():
        file.create_dataset(f"large/{name}", data=large, chunks=(200_000,), **dict(options))


def write_tree(file, dice, version):
    """Groups and links of all kinds, and many attributes."""
    for name, count in (("few", 5), ("some", 40), ("many", 900)):
        for is_tracked in (False, True):
            group = file.create_group(f"{name}_{is_tracked}", track_order=is_tracked)
            for i in dice.permutation(count):
                group[f"link {i}"] = h5py.SoftLink("/few_False/link 3") if i % 3 else h5py.SoftLink("/nowhere")
            for i in range(3):
                group.create_group(f"group {i}")
    below = file.create_group("a/b/c/d")
    below["value"] = 3
    file["other name"] = below
    file["a/around"] = file["a"]
    file["soft"] = h5py.SoftLink("a/b/c/../../b/c/./d")
    file["few_False/link 3x"] = h5py.SoftLink("/a/b/c/d/value")
    file["Ä/ö"] = [1, 2]
    for is_tracked in (False, True):
        for count in (6, 200):
            group = file.create_group(f"attributes_{is_tracked}_{count}", track_order=is_tracked)
            for i in dice.permutation(count):
                group.attrs[f"attribute {i}"] = i
    if version != "earliest":
        group.attrs["large"] = np.arange(30_000)
        group.attrs["long"] = ["text" * 100] * 1000
    file["scale"] = np.arange(5.0)
    file["scale"].make_scale("x")
    file["scaled"] = np.ones((5, 5))
    file["scaled"].dims[0].attach_scale(file["scale"])


def write_zfp(file, dice):
    modes = {
        "rate": hdf5plugin.Zfp(rate=2.5),
        "precision": hdf5plugin.Zfp(precision=13),
        "accuracy": hdf5plugin.Zfp(accuracy=1e-3),
        "exact": hdf5plugin.Zfp(reversible=True),
        "expert": hdf5plugin.Zfp(minbits=20, maxbits=300, maxprec=20, minexp=-20),
    }
    for kind in ("<f4", "<f8", "<i4", "<i8"):
        for shape, chunks in (
            ((37,), (37,)),
            ((29, 33), (16, 20)),
            ((13, 9, 11), (7, 9, 4)),
            ((6, 7, 9, 5), (6, 5, 9, 5)),
        ):
            smooth = np.cumsum(dice.normal(size=shape), axis=-1)
            # All zeros in some blocks, very large numbers, tiny ones, and numbers without any order.
            some = {"smooth": smooth * 1000, "half": np.where(smooth > 0, smooth * 90, 0)}
            some["large"] = np.clip(smooth * 2.0**27, -(2**30), 2**30)
            some["wild"] = dice.integers(-(2**30), 2**30, shape)
            if kind[1] == "f":
                some["tiny"] = smooth * 1e-41
            for what, data in some.items():
                for mode, options in modes.items():
                    if mode != "accuracy" or kind[1] == "f":
                        path = f"{kind[1:]}/{len(shape)}/{what}/{mode}"
                        file.create_dataset(path, data=data.astype(kind), chunks=chunks, **options)


def write_jpegls(file, dice):
    # What the filter wants: bits, components, how those are mixed, the largest error, and the parameters of JPEG-LS.
    usual = (0, 0, 0, 0, 0)
    for kind, some_bits in (("u1", (8, 5)), ("<u2", (16, 12))):
        for shape in ((1, 70), (40, 60), (3, 21, 41), (4, 9, 33)):
            for bits in some_bits:
                most = 2**bits - 1
                # Without the first number the original library forgets the last one.
                own = (most, 7, 12, 25, 31)
                smooth = np.cumsum(np.cumsum(dice.normal(size=shape), axis=-1), axis=-2)
                smooth = (smooth - smooth.min()) / np.ptp(smooth)
                some = {"smooth": smooth * most, "steps": (smooth * 6).astype(int) * (most // 6)}
                some["dots"] = np.where(dice.random(shape) < 0.02, dice.integers(0, most, shape), most // 2)
                for what, data in some.items():
                    for error, preset in ((0, usual), (0, own), (1, usual), (3, own)):
                        for mix in (0, 1, 2) if len(shape) > 2 else (0,):
                            # The original library writes behind its memory for mixed bytes and another last number.
                            preset = (*preset[:4], 0 if mix == 2 else preset[4])
                            plan = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
                            plan.set_chunk(shape)
                            count = shape[0] if len(shape) > 2 else 1
                            plan.set_filter(32018, h5py.h5z.FLAG_OPTIONAL, (bits, count, mix, error, *preset))
                            name = f"{kind[-2:]}/{len(shape)}_{shape[0]}/{bits}/{what}/{error}_{preset[1]}_{mix}"
                            create(file, name, data.astype(kind), plan)


def create(file, name, data, plan):
    group = file.require_group(name.rpartition("/")[0])
    space = h5py.h5s.create_simple(data.shape)
    kind = h5py.h5t.py_create(data.dtype)
    dataset = h5py.h5d.create(group.id, name.rpartition("/")[2].encode(), kind, space, plan)
    dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, data)


WRITERS = {
    "types": write_types,
    "texts": write_texts,
    "compounds": write_compounds,
    "others": write_others,
    "chunks": write_chunks,
    "filters": write_filters,
    "zfp": write_zfp,
    "jpegls": write_jpegls,
}


def write(path, what, version, seed=0, **options):
    with h5py.File(path, "w", libver=(version, "latest") if version != "earliest" else "earliest", **options) as file:
        dice = np.random.default_rng(seed)
        if what == "tree":
            write_tree(file, dice, version)
        else:
            WRITERS[what](file, dice)
    return path
