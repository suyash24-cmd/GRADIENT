"""Emit JSON lines for fresh-process matmul timing and memory runs on Linux."""

import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns
import tracemalloc

import numpy as np

from gradient import Tensor
from gradient._ops import sum_to_shape

CASES = {
    "dense64": ((64, 64), (64, 64)),
    "dense256": ((256, 256), (256, 256)),
    "transposed256": ((256, 256), (256, 256)),
    "broadcast": ((16, 1, 32, 128), (16, 128, 64)),
}


def worker(case, mode):
    rng = np.random.default_rng(3500)
    a, b = [rng.standard_normal(shape, dtype=np.float32) for shape in CASES[case]]
    if case == "transposed256":
        a, b = a.T, b.T
    x, w = Tensor(a, requires_grad=True), Tensor(b, requires_grad=True)
    shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1])
    seed = rng.standard_normal(shape, dtype=np.float32)
    result = dict(case=case, mode=mode, strides=[a.strides, b.strides])

    if mode == "memory":
        y = x @ w
        result["before_backward_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        tracemalloc.start()
        y.backward(seed)
        result["backward_traced_peak_bytes"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        result["process_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return result

    timings = {key: [] for key in ("numpy_forward", "native_vjps", "tracked_forward", "backward")}
    for rep in range(25):
        x.zero_grad()
        w.zero_grad()
        # Alternate backend order. Raw native VJPs omit graph and leaf bookkeeping.
        for backend in (("numpy", "gradient") if rep % 2 else ("gradient", "numpy")):
            start = perf_counter_ns()
            if backend == "numpy":
                y_np = a @ b
                mid = perf_counter_ns()
                da = sum_to_shape(seed @ b.swapaxes(-1, -2), a.shape)
                db = sum_to_shape(a.swapaxes(-1, -2) @ seed, b.shape)
                end = perf_counter_ns()
                del y_np, da, db
                forward, reverse = "numpy_forward", "native_vjps"
            else:
                y = x @ w
                mid = perf_counter_ns()
                y.backward(seed)
                end = perf_counter_ns()
                del y
                forward, reverse = "tracked_forward", "backward"
            if rep >= 5:
                timings[forward].append(mid - start)
                timings[reverse].append(end - mid)
    result["samples_ns"] = timings
    return result


def main():
    if len(sys.argv) == 3:
        print(json.dumps(worker(sys.argv[1], sys.argv[2])))
        return
    for case in CASES:
        for mode in ["timing"] * 5 + ["memory"]:
            subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), case, mode], check=True)


if __name__ == "__main__":
    main()
