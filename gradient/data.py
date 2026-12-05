"""First-axis mini-batches of aligned NumPy arrays."""

import numpy as np


def batches(X, y, *, batch_size, shuffle, rng):
    """Yield each sample once per call, including the final short batch."""
    if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
        raise TypeError("batches expects two NumPy arrays")
    if X.ndim == 0 or y.ndim == 0 or len(X) != len(y):
        raise ValueError("batches requires equal-length sample axes")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not isinstance(shuffle, (bool, np.bool_)) or not isinstance(rng, np.random.Generator):
        raise TypeError("shuffle must be boolean and rng a NumPy Generator")
    batch_size = int(batch_size)
    order = rng.permutation(len(X)) if shuffle else None
    for start in range(0, len(X), batch_size):
        span = slice(start, start + batch_size)
        indices = span if order is None else order[span]
        yield X[indices], y[indices]
