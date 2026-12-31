"""The low-level numbers of drivers."""

MEM_DEFAULT, MEM_SUPER, MEM_BTREE, MEM_DRAW, MEM_GHEAP, MEM_LHEAP, MEM_OHDR, MEM_NTYPES = range(8)
MPIO_INDEPENDENT, MPIO_COLLECTIVE = range(2)
_FIRST = 1 << 59
CORE, FAMILY, LOG, MULTI, SEC2, STDIO, fileobj_driver = (_FIRST + one for one in (0, 1, 2, 3, 5, 7, 8))
MPIO = MPIPOSIX = DIRECT = ROS3D = WINDOWS = -1

# The numbers of the drivers by their names.
DRIVERS = {
    "sec2": SEC2,
    "stdio": STDIO,
    "core": CORE,
    "family": FAMILY,
    "split": MULTI,
    "fileobj": fileobj_driver,
    "ros3": ROS3D,
}
