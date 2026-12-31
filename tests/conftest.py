"""What has to be set before any test begins."""

import os

# JAX has several devices then, though all of them are this processor.
os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=3"
