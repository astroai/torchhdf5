"""The settings of what the HDF5 library keeps in memory. They are kept too, and change nothing."""


class CacheConfig:
    """Such settings, as attributes."""

    def __init__(self):
        self.version = 1
        self.rpt_fcn_enabled = self.set_initial_size = self.evictions_enabled = True
        self.initial_size, self.min_clean_fraction = 1 << 21, 0.3
        self.max_size, self.min_size, self.epoch_length = 1 << 25, 1 << 20, 50000
