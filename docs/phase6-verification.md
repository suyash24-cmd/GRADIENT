# GRADIENT 0.1.0a7 · Phase 6 verification

**Local acceptance passed on CPython 3.14.10 and NumPy 2.5.5. Independent acceptance is pending.** The qualified wheel is 27,991 bytes with SHA-256 `aef36797ad7c632fa91d23695f434ea8aaff0313a04fc0e5b25a2d727b02a223`. The completion session reused the wheel and the following recorded runs.

| Installed-wheel check | Result |
|---|---|
| Core suite, isolated interpreter and fresh venv outside the checkout | 371 passed in 3.49 s, including 55 new cases |
| Native PyTorch 2.15.0+cpu differential suite | 216 passed in 9.44 s |
| Architecture doctests and executable examples | 16 doctests and all five examples passed |
| Three-epoch exact-resume gate | All eight cases passed, included in the core count. A separately logged run of these cases passed in 0.56 s. |

The wheel verifier imported GRADIENT from `/tmp/tmp.gLC9uInYEo/env/lib/python3.14/site-packages/gradient`. The recovery check compared all 14 packaged Python modules byte-for-byte with the workspace and the persistent evidence installation. The source archive contains the package, tests, examples, experiment drivers and documentation. The results archive shares its root and contains qualification logs, the epoch-one NPZ, SVGs, machine-readable digit results and the cached UCI input.

## Resumption evidence

SGD, Momentum, Adam and AdamW each passed in float32 and float64. After one of three epochs the tests saved a model with a shared layer, then loaded a freshly initialized model and optimizer. Every subsequent minibatch had identical indices, loss bytes and prediction bytes. Final weights, optimizer buffers, Adam counters, generator state and the next permutation matched uninterrupted execution. The destination retained its parameter identities and layer tie.

The real-data check used a float32 64→64→10 digits classifier and Adam at 0.001. Each epoch had 54 minibatches on 3,439 training rows. Across three epochs, all 162 loss values and every order matched exactly. Validation logits on 384 rows matched byte-for-byte after each epoch. Final validation accuracy was 89.32%. Final weights, moments, all four step counters (162), shuffle state and the next permutation also matched. Only the original UCI training file was used. The Phase 5 measurements were reused as historical evidence and were not regenerated. [Digits evidence and per-step losses](../artifacts/phase6/results/evidence.json) · [UCI dataset attribution](https://doi.org/10.24432/C50P49)

The saved checkpoint SHA-256 is `2f19547c9ecd5d551cbb04369167d4577ceb15a36d773903dfc7e842633eab96`. The recovered file matched this recorded digest.

## Visualization and failure behavior

| Standalone SVG | Unique nodes | Labeled operand edges |
|---|---:|---:|
| [Shared scalar](../artifacts/phase6/results/shared-scalar.svg) | 4 | 6 |
| [Branched tensor](../artifacts/phase6/results/branched-tensor.svg) | 7 | 8 |
| [MLP and cross-entropy](../artifacts/phase6/results/mlp-loss.svg) | 13 | 12 |

All three files parsed as XML. Tests verified repeated operand slots, escaped operation text and rendering a 10,000-operation graph followed by successful backward. Stale or released histories raise. Untracked outputs render as single nodes.

Tests covered duplicate members and JSON keys, malformed input, invalid counters and RNG state, object dtype, archive limits, incompatible membership and aliases, and rollback with a retained graph. Injected write, fsync and replace failures preserved the prior file and cleaned temporary files. Missing optional Linux metadata also passed a dedicated regression. The reader disables pickle, bounds stored NPZ input to 256 MiB, and validates the complete state before committing it. An application handling externally supplied files still needs an authenticity policy and resource isolation. Exact replay depends on compatible software, data, model configuration and named RNG streams. The experiment does not establish cross-platform bitwise equivalence. [Format and security boundaries](architecture.md)

## Reproduction from the checkout

To rerun the qualification, use the dependency wheelhouse and existing CPU reference venv described in the README. The script builds the wheel, installs it in a new venv and runs the core suite, doctests and examples from outside the repository.

```sh
repo=$PWD
wheels=/tmp/gradient-phase1-0OlzVVCv/wheels
PIP_NO_INDEX=1 PIP_FIND_LINKS="$wheels" PYTHON="$repo/.venv/bin/python" bash scripts/verify-wheel.sh
wheel="$repo/dist/gradient-0.1.0a7-py3-none-any.whl"
ref="$repo/artifacts/phase1/torch-cpu/bin/python"
(cd /tmp && "$ref" -m pip install --no-index --no-deps "$wheel" && "$ref" -m pip check && \
    "$ref" -I "$repo/tests/reference/check_environment.py" && \
    "$ref" -I -m pytest -q --import-mode=importlib "$repo/tests/reference")

py="$repo/artifacts/phase6/env/bin/python"
# For a fresh evidence installation:
"$repo/.venv/bin/python" -m venv "$repo/artifacts/phase6/env"
"$py" -m pip install --no-index --find-links "$wheels" "$wheel" pytest==9.2.0
out=$(mktemp -d /tmp/gradient-phase6-evidence-XXXXXXXX)
(cd /tmp && "$py" -I -m pytest -q --import-mode=importlib "$repo/tests/core/test_resume.py")
(cd /tmp && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 "$py" -I \
    "$repo/experiments/phase6/evidence.py" --cache "$repo/artifacts/phase5/cache" --output "$out")
```

For the delivered artifacts run `sha256sum -c gradient-0.1.0a7-SHA256SUMS` in Downloads. Extract both tar archives in the same directory to resolve the evidence links above.
