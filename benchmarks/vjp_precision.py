"""Compare installed wheels on retained float32 multiplication and division VJPs."""

import operator
import tracemalloc
from importlib.metadata import version
from statistics import median
from timeit import repeat

import numpy as np

from gradient import Tensor


def measure(op, tracked_left, broadcast, data, seed):
    shape = (1, data.shape[1]) if broadcast else data.shape
    x = Tensor(np.ones(shape, np.float32), requires_grad=True)
    other = Tensor(data)
    result = op(x, other) if tracked_left else op(other, x)

    def backward():
        x.zero_grad()
        result.backward(seed, retain_graph=True)

    for _ in range(5):
        backward()
    seconds = median(repeat(backward, number=20, repeat=7)) / 20
    x.zero_grad()
    tracemalloc.start()
    backward()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return seconds * 1000, peak / 2**20


def main():
    rng = np.random.default_rng(2203)
    data = rng.uniform(0.5, 2.0, (512, 512)).astype(np.float32)
    seed = rng.normal(size=data.shape).astype(np.float32)
    print(f"GRADIENT {version('GRADIENT')}, NumPy {np.__version__}")
    print("VJP          layout      median_ms  traced_peak_MiB")
    cases = [("multiply", operator.mul, True), ("numerator", operator.truediv, True),
             ("denominator", operator.truediv, False)]
    for name, op, tracked_left in cases:
        for layout in ("dense", "broadcast"):
            ms, mib = measure(op, tracked_left, layout == "broadcast", data, seed)
            print(f"{name:12} {layout:10} {ms:9.3f} {mib:16.3f}")


if __name__ == "__main__":
    main()
