"""Deterministic random stream management from a single master seed."""

from __future__ import annotations

import hashlib
import numpy as np


class SeedManager:
    """Derives independent, reproducible NumPy RNG streams from one master seed.

    Using SHA-256 over (master_seed, stream_name) guarantees that adding or
    reordering a sensor/fault stream does not perturb unrelated random streams.
    """

    def __init__(self, master_seed: int) -> None:
        self.master_seed = int(master_seed)
        self._streams: dict[str, np.random.Generator] = {}

    def stream(self, name: str) -> np.random.Generator:
        """Return a deterministic Generator for the given named subsystem."""
        if name not in self._streams:
            digest = hashlib.sha256(f"{self.master_seed}:{name}".encode("utf-8")).digest()
            # Use 128 bits of the SHA-256 digest to seed PCG64 unambiguously.
            seed_int = int.from_bytes(digest[:16], byteorder="little", signed=False)
            self._streams[name] = np.random.default_rng(seed_int)
        return self._streams[name]

    def spawn_seed(self, name: str) -> int:
        """Return a deterministic 32-bit integer seed for child processes or SALib."""
        digest = hashlib.sha256(f"{self.master_seed}:child:{name}".encode("utf-8")).digest()
        return int.from_bytes(digest[:4], byteorder="little", signed=False)
