# Phase 7 CPU performance and qualification

On the Ryzen 5 3500U, a8 reduced median backward time for float32 `(16,1,32,128) @ (16,128,64)` from **34.32 to 30.21 ms**. Peak traced allocation fell **61%**, from **23.75 to 9.25 MiB**. Checking eligibility also added **3.10 µs** to tracked forward on the small asymmetric case. The release keeps the packed kernel. [Paired measurements](../artifacts/phase7/results/paired-summary.csv) · [Allocation measurements](../artifacts/phase7/results/matmul-memory.csv)

## Machine and protocol

| Setting | Recorded value |
|---|---|
| Frozen baseline | 0.1.0a7, clean commit `64aa23525783e1fbe0e4a827e538a9de54c1ff8b`, wheel SHA-256 `aef36797ad7c632fa91d23695f434ea8aaff0313a04fc0e5b25a2d727b02a223` |
| Release candidate | 0.1.0a8 from the uncommitted Phase 7 workspace. The measured packed wheel and final wheel contain the same 14 Python modules. |
| Host | AMD Ryzen 5 3500U, 5,981,212 KiB OS-visible RAM, Fedora Linux 44, kernel 7.3.3-200.fc44.x86_64 |
| Execution | Logical CPU 2, schedutil governor, AC offline for every worker. Frequency and temperature were uncontrolled. |
| Libraries | CPython 3.14.10, NumPy 2.5.5 with scipy-openblas 0.3.34.237.2, CPU PyTorch 2.15.0+cpu |
| Parallelism | OpenBLAS, OMP and MKL limits set to 1 before imports. Each worker reported one NumPy BLAS thread. PyTorch reported one intra-op and one inter-op thread. |
| Inputs | NumPy Generator seed 3500, identical initial inputs and weights across backends, contiguous and last-two-axis-transposed matmul fixtures |

Five fresh processes per timing cell each ran five warmups and twenty measured samples with `perf_counter_ns`. The three-backend sweep rotated backend order. The paired a7/a8 sweep alternated it. Odd replicates reversed case order. Small operations used 4–32 independent workloads per clock interval. We divided each process median by its loop count, then computed the median and inclusive quartiles across five processes. These quartiles describe observed run-to-run dispersion. [Worker settings and clock boundaries](../benchmarks/phase7/worker.py) · [Actual process order](../artifacts/phase7/results/execution-index.csv)

Input creation, conversion, model construction and validation occur outside the timers. Inference disables graph recording. Tracked-forward timings keep outputs alive through the clock read. Backward starts with fresh graphs and cleared leaf gradients. For the 64→64→10 ReLU MLP, forward returns logits, backward differentiates mean cross-entropy, and the complete step includes clearing gradients, forward, loss, backward and Adam. On each supported backend we checked initial outputs, all tracked gradients and, for training, logits and parameters after 25 updates. NumPy supplies inference timings. The harness checks exact shape and dtype and uses absolute/relative tolerances of 2e-5/2e-4 for float32 and 1e-10/1e-8 for float64. [Inputs and model](../benchmarks/phase7/workload.py) · [Saved validation arrays](../artifacts/phase7/results/validation)

## Timing results

The table reports float32 medians in microseconds. The a7/a8 columns use the paired sweep. NumPy and PyTorch use the three-backend sweep. The complete table includes both floating dtypes for the elementary and standard matmul cases, both memory layouts, each timing scope, and all five process medians. [Timing CSV](../artifacts/phase7/results/timing-summary.csv) · [Matmul inference](../artifacts/phase7/results/matmul.svg) · [Matmul backward](../artifacts/phase7/results/matmul-backward.svg)

| Workload | NumPy | a7 | a8 | PyTorch |
|---|---:|---:|---:|---:|
| Broadcast add, inference | 4.46 | 7.79 | 7.55 | 4.71 |
| Broadcast multiply and sum, inference | 45.51 | 88.43 | 99.29 | 20.88 |
| Eight multiply-add pairs, tracked forward | — | 167.49 | 171.38 | 77.62 |
| Dense 256², inference | 2,261.06 | 1,088.28 | 1,108.37 | 1,112.92 |
| Dense 256², backward | — | 6,594.28 | 7,554.79 | 2,495.54 |
| Batch-32 MLP, inference | 38.55 | 93.38 | 91.60 | 67.85 |
| Batch-32 MLP, complete Adam step | — | 1,213.49 | 1,181.39 | 1,046.18 |

| MLP batch | a7 Adam step, ms | a8 Adam step, ms | PyTorch Adam step, ms | a8 examples/s | PyTorch examples/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.071 | 1.092 | 0.969 | 916 | 1,032 |
| 32 | 1.213 | 1.181 | 1.046 | 27,087 | 30,587 |
| 128 | 1.496 | 1.467 | 1.191 | 87,266 | 107,479 |

PyTorch had higher complete-step throughput at all three batch sizes. GRADIENT's float32 matmul backward widens its contractions to float64 and casts each finished operand gradient to float32. Native PyTorch float32 timings include a different precision contract. Dense inference calls into BLAS. The raw NumPy 256² inference quartiles spanned 1.156–2.293 ms on battery, so the observed median difference does not establish a wrapper speed advantage. [Training throughput](../artifacts/phase7/results/training-throughput.svg)

## Profile and kernel decision

- **Allocation and contraction.** Across eight large forward/backward iterations, the baseline profiler spent 0.291 of 0.347 seconds in the matmul VJP. Its uncontracted right gradient alone occupied 16 MiB. The final right gradient occupies 0.5 MiB. [Baseline profiles](../artifacts/phase7/results/profile-a7---0.json)
- **Precision and ownership.** Two manual 256² adjoints took 2.432 ms in native float32, 7.199 ms with casts and wide contractions, and 5.203 ms with pre-widened inputs. At 64² the medians were 46.82, 119.38 and 109.89 µs. Constructing an owned 256² Tensor and exporting an independent copy cost 18.84 and 12.70 µs respectively. These isolated diagnostics separate copy and arithmetic costs from the public operation timers. [Diagnostic workload](../benchmarks/phase7/diagnostics.py)
- **Dispatch and optimizer state.** In 100 short chain runs, 1,600 binary dispatch calls consumed 0.042 s inclusive and backward consumed 0.081 of the total 0.127 s. For 100 batch-32 MLP steps, Adam consumed 0.059 s, backward 0.053 s and model forward 0.048 s of 0.185 s total. A warmed Adam update peaked at 297,352 traced bytes with 38,480 persistent moment bytes. Profiling and tracing were separate from latency sampling. [Representative diagnostic process](../artifacts/phase7/results/diagnostic-a7---0.json)

The predeclared gate required at least 20% lower traced allocation, lower process peak RSS, and no repeatable targeted backward regression over 10% or material MLP step regression. Blocking in 2 MiB pieces reduced traced peak to 9.38 MiB but increased backward from 34.86 to 42.43 ms (+21.7%). That candidate was rejected. Its patch, measurements and execution order are preserved separately. [Rejected trial](../artifacts/phase7/results/rejected-blocks)

The retained kernel packs the upstream gradient by left and right batch coordinates. Each operand gradient is a float64 matrix product that also contracts the opposing broadcast axes. This avoids the large intermediate and changes floating-point summation order. Dispatch requires disjoint non-singleton batch axes on the two float32 operands and an estimated wide raw gradient of at least 8 MiB. Dense MLP arithmetic follows the existing path. Regression cases exercise strided inputs, both operand positions, subnormal results, cancellation, retained graphs and the shared-axis fallback. [Implementation](../gradient/_ops.py) · [Kernel regressions](../tests/core/test_matmul_packing.py)

| Large asymmetric case | a7 median [Q1, Q3] | a8 median [Q1, Q3] |
|---|---:|---:|
| Backward, ms | 34.32 [33.94, 35.76] | 30.21 [30.10, 31.59] |
| Forward and backward, ms | 40.74 [40.62, 40.82] | 38.93 [37.06, 39.76] |
| Backward traced peak, MiB | 23.75 [23.75, 23.75] | 9.25 [9.25, 9.25] |
| Absolute process peak RSS, MiB (median) | 70.96 | 57.63 |

A five-pair follow-up measured the small asymmetric float32 tracked-forward cost at **22.73 [22.69, 22.88] → 25.83 [25.61, 26.13] µs**. Eligibility is checked during construction of the backward record even when the workload is too small to pack. The main sweep also flagged slower dense backward and reduction inference. In the follow-up, 256² float32 backward measured 7.195 → 7.228 ms and broadcast multiply-sum inference measured 88.40 → 87.58 µs. Both sweeps remain in the timing CSV under `pair` and `focus`. [Full timing records](../artifacts/phase7/results/timings.jsonl)

## Memory and graph lifetime

Each memory scenario ran in its own process. The table shows median absolute process peak RSS in MiB. The parenthesized value is the median within-replicate difference against a fresh import-and-input process. The baseline excludes model construction. PyTorch optimizer setup alone brought median peak RSS to 321.59 MiB in the 1,000-step scenario. [Memory table with quartiles](../artifacts/phase7/results/memory-summary.csv) · [Peak RSS plot](../artifacts/phase7/results/memory.svg)

| Backend | Inputs | Inference | One step | 1,000 steps |
|---|---:|---:|---:|---:|
| NumPy | 37.93 | 38.44 (+0.48) | — | — |
| a7 | 41.16 | 41.75 (+0.63) | 43.18 (+2.02) | 43.34 (+2.14) |
| a8 | 42.36 | 43.04 (+0.66) | 45.02 (+2.63) | 45.10 (+2.72) |
| PyTorch | 236.79 | 241.95 (+5.04) | 331.66 (+94.94) | 331.80 (+94.96) |

Current a8 RSS at steps 0, 1, 100 and 1,000 was 42.54, 45.08, 45.20 and 45.21 MiB. Each final model had 19,240 parameter bytes, 19,240 leaf gradient bytes and 38,480 Adam moment bytes. PyTorch also held 16 counter bytes. Across all five a8 repetitions, all eight sampled nonleaf weak references expired and zero GC-visible operation records remained after cleanup. PyTorch's two sampled output/loss handles also expired. Process RSS includes interpreter, libraries and cached allocator pages. Peak RSS is a high-water mark, while the trace samples current RSS via procfs. These observations cover this workload and 1,000-step horizon. [Repeated-step trace](../artifacts/phase7/results/memory-trace.svg)

## Qualification and reproduction

The exact final wheel was installed in a fresh venv under `/tmp`. Core tests, doctests and all five examples ran outside the source checkout. The CPU reference installation passed 216 existing tests and one additional packed-path case. Local reviewer suites for Phases 1 and 2 ran unchanged against the installed a8 release. Later reviewer suites were unavailable locally.

| Gate | Observed result |
|---|---|
| Project-owned core | 380 passed, including nine new kernel tests and all eight optimizer/dtype resume cases |
| Native PyTorch CPU | 217 distinct tests passed across two invocations |
| Architecture and examples | 16 doctests and five executable examples passed |
| Locally available reviewer tests | 38 Phase 1 and 24 Phase 2 passed |
| Digits resume | All 162 minibatch losses, orders, validation logits, final weights, moments, counters and future RNG agreed between uninterrupted and resumed runs. The full result record also matches a7. |
| Benchmark provenance | 156 successful workers, including 35 for the rejected trial. Four summary tables, 2,030 retained timing records and five SVGs regenerated from raw records. All 14 final runtime modules matched the packed trial wheel, measured fingerprint, workspace and installed package. |

The release reuses the completed timing, profiling, digits and project qualification runs. The recovery audit executed the local reviewer suites, checked module bytes, and reproduced the tables and figures from the saved measurements. [Core and example log](../artifacts/phase7/results/core.log) · [CPU reference](../artifacts/phase7/results/reference.log) · [Additional packed case](../artifacts/phase7/results/reference-packed.log) · [Doctests](../artifacts/phase7/results/doctest.log) · [Reviewer results](../artifacts/phase7/results/reviewer.log) · [Digits replay](../artifacts/phase7/results/resume/results.json) · [Runtime byte audit](../artifacts/phase7/results/runtime-audit.json)

Check the Downloads manifest and extract both archives in the same directory. The source archive contains the harness. The results archive contains the frozen baseline, packed trial, measurements, audit scripts and validation snapshots. The following commands verify the final wheel and reproduce the evidence using the local Python 3.14.10 environments. On another host, provision the CPU reference environment using the README's pinned requirements and set `wheels` to the local dependency wheelhouse. [Environment setup](../README.md)

```sh
(cd ~/Downloads && sha256sum -c gradient-0.1.0a8-SHA256SUMS)
repo=$PWD
py="$repo/.venv/bin/python"
a7="$repo/artifacts/phase6/env/bin/python"
a8="$repo/artifacts/phase7/env/bin/python"
ref="$repo/artifacts/phase1/torch-cpu/bin/python"
wheels=/tmp/gradient-phase1-0OlzVVCv/wheels
wheel="$repo/dist/gradient-0.1.0a8-py3-none-any.whl"
ev="$repo/artifacts/phase7/results"

# In an extracted source tree, place the submitted wheel in dist/.
# To create separate benchmark environments on a fresh machine:
"$py" -m venv "$repo/artifacts/phase6/env"
"$a7" -m pip install --no-index --find-links "$wheels" "$repo"/artifacts/phase7/frozen/*.whl
"$py" -m venv "$repo/artifacts/phase7/env"
"$a8" -m pip install --no-index --find-links "$wheels" "$wheel" pytest==9.2.0
(cd /tmp && "$ref" -m pip install --no-index --no-deps "$wheel" && "$ref" -m pip check)

# Inspect the release and derive the tables from existing records (no timers).
(cd /tmp && "$a8" -I "$ev/verify_runtime.py" "$repo")
"$py" "$ev/verify_evidence.py" "$repo"

# Reproduce the installed-release gates.
(cd /tmp && "$a8" -I -m pytest -q --import-mode=importlib "$repo/tests/core")
(cd /tmp && "$ref" -I -m pytest -q --import-mode=importlib "$repo/tests/reference")
(cd /tmp && "$a8" -I -m doctest -v "$repo/docs/architecture.md")
(cd /tmp && for f in tensor_foundation autograd linear_loss train resume; do
    "$a8" -I "$repo/examples/$f.py" || exit 1
done)
(cd /tmp && "$ref" -I -B -m pytest -p no:cacheprovider --import-mode=importlib -q --tb=short -rA \
    ~/Downloads/gradient_phase1_acceptance.py ~/Downloads/gradient_phase2_acceptance.py)
```

The original clean-build gate used `PIP_NO_INDEX=1 PIP_FIND_LINKS="$wheels" PYTHON="$py" bash scripts/verify-wheel.sh`. It built and tested the wheel whose digest appears in the manifest. That script also writes its output wheel to `dist/`. For a fresh benchmark or digits reproduction use a new output directory. The focused confirmation includes the runner/source fingerprint. The earlier sweeps retain per-worker metadata, wheel provenance and execution logs. Historical records are kept intact.

```sh
out=$(mktemp -d /tmp/gradient-phase7-bench-XXXXXXXX)
"$py" benchmarks/phase7/run.py baseline --cpu 2 --a7 "$a7" --torch "$ref" --output "$out"
"$py" benchmarks/phase7/run.py candidate --cpu 2 --a7 "$a7" --a8 "$a8" --torch "$ref" --output "$out"
"$py" benchmarks/phase7/run.py confirm --cpu 2 --a7 "$a7" --a8 "$a8" --torch "$ref" --output "$out"
"$py" benchmarks/phase7/summarize.py "$out"
digits=$(mktemp -d /tmp/gradient-phase7-digits-XXXXXXXX)
(cd /tmp && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 "$a8" -I \
    "$repo/experiments/phase6/evidence.py" --cache "$repo/artifacts/phase5/cache" --output "$digits")
```

Local Phase 7 qualification passed. The independent Phase 7 decision is pending.
