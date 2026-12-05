# GRADIENT 0.1.0a4 · Phase 3 verification

**Local acceptance passed on the target environment. Independent Phase 3 acceptance is pending.** The submitted wheel passed 255 core tests and 200 native PyTorch CPU differential tests. Sixteen architecture doctest examples and three executable examples also passed. The 455 pytest cases include all 164 core and 102 reference cases from the corrected Phase 2 release. Reviewer-owned results for 0.1.0a3 belong to that earlier candidate.

| Qualification | Observed |
|---|---|
| Target | Fedora Linux x86-64, CPython 3.14.10, NumPy 2.5.5, pytest 9.2.0 |
| Build | PEP 517, setuptools 84.2.1, Python requirement `>=3.14,<3.15`, sole runtime dependency `numpy==2.5.5` |
| Installed candidate | `gradient-0.1.0a4-py3-none-any.whl`, 13,903 bytes |
| Wheel SHA-256 | `29692054c0349cea443b14e69c7331670abde88d0cc690e472bd1eb470926d50` |
| External oracle | Python 3.14.10, NumPy 2.5.5, PyTorch 2.15.0+cpu. Its native float64 smoke calculation returned loss 13.0 and gradient [4.0, −6.0] on CPU. |
| Installation | Fresh venv in /tmp. Isolated Python imported `/tmp/gradient-phase3-AavqTTpA/venv/lib64/python3.14/site-packages/gradient/__init__.py`. Both core and reference environments passed `pip check`. |

## Scope and files

| Change | Files |
|---|---|
| Public Tensor API, array kernels and namespace exports | Modified `gradient/tensor.py`, `gradient/_ops.py`, `gradient/__init__.py`. Added `gradient/nn/__init__.py` and `gradient/nn/functional.py`. |
| Verification | Added `tests/core/test_matmul_transforms.py`, `tests/core/test_nonlinear.py`, `tests/core/test_losses.py`. Extended `tests/reference/test_autograd.py`. |
| Demonstration and measurement | Added `examples/linear_loss.py` and `benchmarks/matmul.py`. |
| Packaging and documentation | Updated `pyproject.toml`, `scripts/verify-wheel.sh`, `README.md` and `docs/architecture.md`. Added this report. The existing CI workflow calls the wheel verifier and runs the reference suite against the same artifact. |
| Review artifacts in dist/ | Wheel, source bundle `gradient-0.1.0a4-source.tar.gz` and raw samples `gradient-0.1.0a4-matmul.jsonl`. The source bundle includes test code, the benchmark, samples, examples, architecture and this report. |

## Operation contracts and derivations

All results and VJPs have the declared floating dtype, native float32 or float64. Each input adjoint has the original operand shape. These operations use the existing ordered graph records, version snapshots, per-call adjoints, graph release and transactional leaf commits.

- **Matrix product** `A @ B` accepts equal-dtype Tensors of rank at least one. The leading batch dimensions broadcast, and the contracting extents must match. Empty and singleton extents follow NumPy. The forward uses native NumPy matmul. Promote a left vector to a row and a right vector to a column. For promoted matrices, differentiating the component sum over k gives `dA = G @ B.swapaxes(-1,-2)` and `dB = A.swapaxes(-1,-2) @ G`. Restore only the promoted output axes in G. Sum each requested input adjoint over the axes that broadcast, then reshape to the precise input shape. The seed and the necessary opposite operand enter each contraction in float64. Reduction precedes the cast. Both slots run sequentially. This covers strided matrices without explicitly expanding batch inputs.
- **Reshape** `x.reshape(shape)` reads and writes in logical C order. An integer or list/tuple of integers is accepted, including an unambiguously inferred `-1`. Element count must match. Multiple inferred extents and `(0,-1)` for an empty input raise. A reshape may copy a transposed view. Backward reads the seed in C order and restores the input shape.
- **Permutation** `x.permute(axes)` takes a list/tuple specifying each axis exactly once. Negative axes count from the end. On a scalar, the complete permutation is empty. Backward applies the inverse permutation. Forward views keep immutable storage and parameter version checks.
- **Elementwise functions** preserve shape, including scalars and empty dimensions. `exp` and `log` use NumPy forward semantics. Log's real derivative is defined for positive x and its VJP evaluates G/x under IEEE arithmetic. ReLU uses maximum(x,0) and the mask x>0, assigning zero slope at zero. Sigmoid uses q=exp(−|x|), choosing 1/(1+q) for nonnegative x and q/(1+q) otherwise. Tanh uses NumPy tanh.
- **Seeded nonlinear derivatives.** The slopes of sigmoid and tanh are respectively σ(1−σ) and 1−tanh²(x). A rounded forward value can erase those slopes. For sigmoid use t=exp(−|x|/2), r=t/(1+t²). For tanh use t=exp(−|x|), r=2t/(1+t²). In both cases the seeded slope is (G r) r. Exp uses four successive factors exp(x/4) times G. Distributing the scale can preserve a meaningful product when exp(x) alone overflows or underflows. Evaluation uses the original input and float64 working precision.
- **Cross-entropy** `gradient.nn.functional.cross_entropy(logits, labels, reduction="mean")` accepts finite logits shaped (..., C) with C≥1 and unmasked integer labels shaped (...) in [0,C). A vector of logits takes a scalar label. Labels are copied and validated before indexing. For row maximum m and selected class y, let s=z−m. The loss is log(Σexp(s))−s[y]. Isolate one maximum and use log1p of the sum of all other exponentials to preserve a confident correct loss. Subtraction and reduction take place in float64 before the public cast. Differentiation gives p−onehot(y). The implementation copies the read-only saved probabilities, sets the target slot to minus the sum of other probabilities, and applies the seed. This preserves small correct-class derivatives and avoids allocating a one-hot matrix.
- **MSE** `gradient.nn.functional.mse_loss(prediction, target, reduction="mean")` takes two Tensors of exactly equal shape and dtype. For r=prediction−target, the per-element loss is r². Differentiation gives opposite seeded contributions ±2rG. Compute residual, square, reduction and seeded gradient in float64. For a mean, scale G by the element count before the final products and cast. Either input or both may track gradients.
- **Loss reductions** use `"none"`, `"sum"` or `"mean"`. Without reduction the result has the label shape for cross-entropy or the input shape for MSE. Sum and mean return scalar Tensors. An empty sum is zero, an unreduced empty output keeps its shape, and an empty mean raises ValueError. Seeds must follow the existing backward shape/dtype contract. Inputs with invalid types raise TypeError. Incompatible shapes, index values and unsupported reduction strings raise ValueError.

## Numerical and graph evidence

The pre-implementation float32 probes informed the matmul precision choice. With coefficients 2 and upstream weights +2e38 and −2e38, native local products gave +inf and −inf, producing NaN upon summation. This also occurred inside one dense contraction with no broadcast. At the other end of the range, four contributions of 0.25 times the smallest positive float32 each rounded to zero before the batch sum. Widening *before* contraction gave exact zero in the cancellation cases and one float32 subnormal in the underflow case. The regression suite exercises either tracked operand. Merely widening the sum would preserve the earlier loss of information.

| Installed-wheel witness | Observed result |
|---|---|
| float32 sigmoid(40), seed 1 | Public result 1, gradient 4.2483541e−18 |
| float32 tanh(20), seed −2 | Public result 1, gradient −3.3986833e−17 |
| float32 exp(100), seed 1e−30 | Public result +inf, gradient 2.6881171e13 |
| float32 exp(−110), seed 1e36 | Public result 0, gradient 1.6889118e−12 |
| float64 exp(±1000), sigmoid(900), tanh(450) with scaled seeds | Four comparisons to log-magnitude analytical values passed at rtol 2e−13, atol 0 |
| float32 logits [[−3e38,3e38],[0,0]], labels [0,0] | Mean 3e38, gradient [[−0.5,0.5],[−0.25,0.25]]. First unreduced loss and sum +inf. |
| Equal logits of 1e20, tied maxima, opposite logits near ±1000 | Three equal classes returned log(3), two tied dominant classes returned log(2), a confidently wrong target returned 2000. A single class returned exactly zero loss and gradient. Representable common shifts preserved the loss. |
| Correct class in logits [40,0] | Loss approximately 4.24835e−18, both gradient components retained with opposite signs |
| float32 MSE([1e19,0],[0,0]), mean, seed 2e19 | Mean approximately 5e37, prediction gradient [2e38,0], target gradient [−2e38,0]. An additional wide-residual case checked finite gradients for an overflowing public loss. |

All nine required matmul shapes passed float64 finite differences and native PyTorch comparisons in **both** precisions. The fixtures include (5,)@(5,), (3,5)@(5,), (5,)@(5,4), (3,5)@(5,4), (5,)@(2,5,4), (2,3,4,5)@(5,), (2,1,3,5)@(4,5,2), (2,3,0)@(0,7) and (1,3,5)@(0,5,2). Both operand gradients were checked with randomized seeds, nonuniform wherever the output has multiple elements. For empty results, the reference also checked exact shapes, dtypes and zero contributions to nonempty operands. Componentwise einsum equations provided a second algebraic check on the asymmetric case.

All new primitives passed central-difference checks sampled away from nondifferentiable boundaries. The float64 step was cbrt(machine epsilon) × max(1,|xᵢ|), with atol 1e−8 and rtol 1e−5. A separate seeded NumPy objective evaluated every feature, weight and bias coordinate of a permuted linear prediction followed by tanh and cross-entropy. **22 coordinates, maximum absolute error 5.25377e−11.** The PyTorch suite compared forward values, every tracked input gradient, exact shapes and dtypes. Retained tolerances (atol, rtol) were (2e−5, 2e−4) for float32 and (1e−10, 1e−8) for float64. Extreme cases used the analytic or wide references above.

Shared matrix operands accumulated both contributions. A retained backward followed by a consuming backward accumulated twice the expected gradient. Reusing the released graph and replacing a parameter behind a permuted view raised with previous gradients intact. A caller mutation of the original labels left retained cross-entropy results intact across opposite seeds. Earlier graph lifetime, deep graph, no_grad, transaction and precision regressions remain in the core count.

## CPU time and memory

AMD Ryzen 5 3500U. Linux 7.3.3-200.fc44.x86_64 reported 5,981,212 KiB of system RAM. The benchmark used logical CPU 2, one OpenBLAS thread, float32 operands and seeded NumPy inputs. The laptop was on battery with the schedutil governor. Timings describe this run and power state.

Each case used five fresh timing processes, five warmups and twenty measured repetitions per process. Backend order alternated. Both inputs tracked gradients. The forward stopwatch included graph creation and the backward stopwatch included accumulation into fresh leaf buffers. Raw NumPy used native contractions plus the same wide batch-reduction helper. At ordinary inputs this gives a baseline for both derivative contractions. It does not have the same extreme-value precision or graph costs as the framework.

Values are the median of the five per-process medians in milliseconds. Brackets give the first and third quartiles for GRADIENT backward. The JSON lines contain every timing sample and input stride. [Raw measurements](../dist/gradient-0.1.0a4-matmul.jsonl)

| Input shapes/layout | NumPy forward | Raw native VJPs | GRADIENT forward | GRADIENT backward [Q1,Q3] |
|---|---:|---:|---:|---:|
| 64×64, dense | 0.0241 | 0.0504 | 0.0492 | 0.1603 [0.1601,0.1612] |
| 256×256, dense | 1.203 | 2.607 | 1.327 | 7.280 [7.114,7.317] |
| 256×256, both transposed | 1.201 | 2.525 | 1.343 | 7.102 [7.031,7.185] |
| (16,1,32,128) @ (16,128,64) | 5.667 | 18.208 | 5.757 | 35.713 [35.691,35.761] |

One additional fresh process per case measured memory. Linux process peak RSS is a high-water mark sampled before and after backward. The traced peak covers allocations visible to tracemalloc during backward. RSS and traced peaks measure different quantities.

| Case | Pre-backward peak RSS, MiB | Post-backward peak RSS, MiB | Backward traced peak, MiB |
|---|---:|---:|---:|
| Dense 64 | 35.71 | 36.21 | 0.13 |
| Dense 256 | 37.57 | 40.31 | 2.00 |
| Transposed 256 | 37.40 | 40.13 | 2.00 |
| Broadcast | 41.01 | 65.30 | 23.75 |

The broadcasted right gradient has 16×16×128×64 entries before reduction, or 16 MiB in float64. Its final 16×128×64 float32 buffer is 0.5 MiB. The raw left adjoint is 8 MiB. Sequential evaluation releases the first full adjoint before computing the second. Promoted inputs stay at their original batch sizes, although NumPy may pack strided operands internally. A chunked contraction would need further validation of summation order, strides and empty shapes. This release uses NumPy kernels.

## Reproduction

Start in the checkout. The following uses the local offline dependency cache and qualified reference environment used for this run. The README includes commands to provision them on another Linux x86-64 host. The verifier builds a wheel, checks the import path in a fresh venv, runs core tests and doctests, executes all examples, and copies the wheel into dist/. To verify the identity of a submitted artifact, hash it before running another build. Wheel ZIP timestamps can affect the checksum of an independent rebuild.

```sh
repo=$PWD
wheels=/tmp/gradient-phase1-0OlzVVCv/wheels
wheel="$repo/dist/gradient-0.1.0a4-py3-none-any.whl"
sha256sum "$wheel"
PIP_NO_INDEX=1 PIP_FIND_LINKS="$wheels" PYTHON="$repo/.venv/bin/python" bash scripts/verify-wheel.sh

work=$(mktemp -d /tmp/gradient-phase3-XXXXXXXX)
"$repo/.venv/bin/python" -m venv "$work/venv"
candidate="$work/venv/bin/python"
(cd "$work" && "$candidate" -m pip install --no-index --find-links "$wheels" "$wheel" pytest==9.2.0 && "$candidate" -m pip check)
(cd /tmp && "$candidate" -I -c 'import gradient; print(gradient.__file__)')
(cd /tmp && "$candidate" -I -m pytest -q --import-mode=importlib "$repo/tests/core")
(cd /tmp && "$candidate" -I -m doctest -v "$repo/docs/architecture.md")
(cd /tmp && "$candidate" -I -m pytest -q -s "$repo/tests/core/test_losses.py::test_linear_classifier_against_numpy_finite_differences")
(cd /tmp && "$candidate" -I "$repo/examples/linear_loss.py")

ref="$repo/artifacts/phase1/torch-cpu/bin/python"
"$ref" -m pip install --no-index --no-deps "$wheel"
(cd /tmp && "$ref" -m pip check && "$ref" -I "$repo/tests/reference/check_environment.py" && "$ref" -I -m pytest -q --import-mode=importlib "$repo/tests/reference")

(cd /tmp && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 "$candidate" -I "$repo/benchmarks/matmul.py" > "$work/matmul.jsonl")
```

## How to read the example

Each entry of `features @ weights` is a sum of feature values times the weights for one class. Adding bias gives the score, or logit. Activations transform scores element by element. ReLU passes positive values through, sigmoid gives a value between zero and one, and tanh allows both signs. Their slopes determine how much upstream gradient reaches the input.

Cross-entropy is the negative log of the probability assigned to the labeled class. Two equal scores give loss log(2). Favoring the correct class reduces its loss. The executable example produces scores [[1,1],[−0.25,1.25]] and mean cross-entropy 0.4472802281. Backward assigns a signed contribution to each weight and adds the contributions of both observations. [Executable example](../examples/linear_loss.py)

## Limits and review boundary

Float32 forward matmul inherits NumPy's native rounding, overflow and underflow. Float64 intermediates have finite range and precision. Extreme float64 shifts, residuals, contractions or sums can overflow, and probabilities below float64 range can round to zero before applying a seed. A genuinely out-of-range public result or gradient follows its declared dtype. Accumulation across graph branches and backward calls still uses that dtype. The submitted CPU timings cover these shapes and power settings only. Hosted CI and independent reviewer suites are separate from the local results. Phase 3 ends at functional operations and losses.
