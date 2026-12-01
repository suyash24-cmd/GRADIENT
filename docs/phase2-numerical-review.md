# Phase 2 numerical correction verification

Candidate `0.1.0a3` was built and installed on Fedora x86-64 with CPython 3.14.10 and NumPy 2.5.5. Its wheel SHA-256 is `002ef9c23d17543464ed8be275f2e3120a0f79f606d71ccfdb45a2de3c43911e`. The baseline was the submitted `0.1.0a2` wheel with SHA-256 `44a0bb8ed3ee6b999a9d7cc73385a1190409c40ff4fd8d17f2bf39d78a262d44`.

## Reproduced gradients

| Reviewer input | Baseline gradient | Candidate gradient | Cause and correction |
|---|---:|---:|---|
| Scalar times [2, 2], seeds ±2e38 | NaN | 0.0 | The float32 products overflowed with opposite signs. Compute products in float64 for a broadcasted operand and keep that precision through its sum. |
| Scalar divided by [0.1, 0.1], seeds ±1e38 | NaN | 0.0 | The numerator VJP divided in float32 before the sum. Widen the division itself when a slot receives multiple contributions. |
| 1e−38 divided by 1e10, seed 1e38, denominator tracked | −0.0 | −9.999998874861658e−21 | The public quotient rounded to zero. Compute −((g×a)/b)/b from the original operands in float64, then reduce and cast. The public forward still returns zero. |

All three gradients have scalar shape and dtype float32. The regression suite also checks multiplication with the slots swapped, reflected multiplication and division, underflow before summation, and a finite denominator derivative with an infinite forward quotient. A genuinely out-of-range final derivative overflows on cast. Raising on overflow preserves the leaf gradient and permits retrying the graph. The graph engine and its tolerances were carried forward from the submitted wheel.

## Test evidence

| Run | Result |
|---|---|
| New 12-case project suite against the submitted wheel | 7 failed, 5 passed, reproducing all three reviewer findings |
| Same suite against the corrected wheel | 12 passed |
| Corrected wheel in a fresh install outside the checkout | 164 core tests passed, including all 152 existing tests and the 12 new tests |
| Graph suite alone, included above | 19 passed, including retained and released graphs, stale parameters, transactional failures, and the 10,000-operation chain |
| CPU differential suite against PyTorch 2.15.0+cpu | 102 passed |
| Architecture and examples | 16 doctest examples passed. Both executable examples completed. |
| Separate reviewer-owned suites | Pending receipt of the original suites. The project checkout and the two supplied Phase 1/2 source archives contained project-owned tests. The previous reviewer counts apply to the earlier wheel. |

## Backward time and temporary memory

The workload uses one tracked input, one constant, and a seeded 512×512 float32 output. The tracked input is either dense or a broadcast row of shape (1,512). Each timed call resets the gradient and reuses the forward graph. On a Ryzen 5 3500U the runs were pinned to logical CPU 2. Each process warmed up with 5 calls and took the median of 7 batches of 20 calls. The table lists the medians from two separate processes per wheel, in baseline/candidate/candidate/baseline execution order. A separate untimed call measured peak newly traced allocations using tracemalloc. Process RSS and end-to-end training were outside this measurement.

| VJP and tracked layout | Baseline ms, runs 1 / 2 | Candidate ms, runs 1 / 2 | Baseline peak MiB | Candidate peak MiB |
|---|---:|---:|---:|---:|
| Multiply, dense | 0.795 / 0.742 | 0.720 / 0.677 | 3.001 | 3.001 |
| Multiply, broadcast | 0.749 / 0.688 | 1.328 / 1.260 | 2.068 | 3.127 |
| Numerator, dense | 0.768 / 0.732 | 0.722 / 0.737 | 3.001 | 3.001 |
| Numerator, broadcast | 0.711 / 0.700 | 1.324 / 1.466 | 2.068 | 3.126 |
| Denominator, dense | 8.762 / 8.530 | 6.515 / 6.628 | 7.064 | 4.001 |
| Denominator, broadcast | 8.937 / 9.163 | 2.194 / 2.156 | 7.064 | 3.126 |

Broadcasted products and numerator quotients have an output-sized float64 temporary. On this workload that adds about 1.06 MiB of traced peak allocation and increases backward time. Dense single-operation derivatives use their native dtype. The denominator path reuses one private work array for its divisions and negation, removing full-size temporaries from the earlier implementation. These measurements describe these shapes and this host.

## Reproduction commands

Run from the project root. The commands below use the local dependency wheelhouse and CPU reference environment used for qualification. The README includes setup commands for another machine.

```sh
repo=$PWD
wheels=/tmp/gradient-phase1-0OlzVVCv/wheels
old="$repo/artifacts/phase2-correction/baseline/bin/python"
new="$repo/artifacts/phase2-correction/candidate/bin/python"
ref="$repo/artifacts/phase1/torch-cpu/bin/python"

.venv/bin/python -m venv artifacts/phase2-correction/baseline
"$old" -m pip install --no-index --find-links "$wheels" \
    dist/gradient-0.1.0a2-py3-none-any.whl pytest==9.2.0
(cd /tmp && "$old" -I -m pytest -q --tb=line "$repo/tests/core/test_vjp_precision.py")

PIP_NO_INDEX=1 PIP_FIND_LINKS="$wheels" PYTHON="$repo/.venv/bin/python" \
    bash scripts/verify-wheel.sh
sha256sum dist/gradient-0.1.0a3-py3-none-any.whl

.venv/bin/python -m venv artifacts/phase2-correction/candidate
"$new" -m pip install --no-index --find-links "$wheels" \
    dist/gradient-0.1.0a3-py3-none-any.whl pytest==9.2.0
(cd /tmp && "$new" -I -m pytest -q --tb=line "$repo/tests/core/test_vjp_precision.py")
(cd /tmp && "$new" -I -m pytest -q "$repo/tests/core/test_autograd.py")
(cd /tmp && "$new" -I -m doctest -v "$repo/docs/architecture.md")

"$ref" -m pip install --no-index --no-deps dist/gradient-0.1.0a3-py3-none-any.whl
"$ref" -m pip check
(cd /tmp && "$ref" -I "$repo/tests/reference/check_environment.py")
(cd /tmp && "$ref" -I -m pytest -q --import-mode=importlib "$repo/tests/reference")

for env_name in baseline candidate candidate baseline; do
    (cd /tmp && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 \
        "$repo/artifacts/phase2-correction/$env_name/bin/python" -I \
        "$repo/benchmarks/vjp_precision.py")
done
```
