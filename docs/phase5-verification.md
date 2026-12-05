# GRADIENT Phase 5 · optimization and training

**0.1.0a6 passed local acceptance.** All nine predeclared runs completed with finite losses. Both fixed digits models reduced train loss and exceeded the measured majority-class validation baseline. Phase 5 independent acceptance is pending. The independent reviewer reported 617 passing checks and 98/100 for the preceding 0.1.0a5 release.

## Installed-wheel verification

| Check | Result |
|---|---|
| Fresh isolated environment outside checkout, Python 3.14.10, NumPy 2.5.5, pytest 9.2.0 | 316 core cases passed, 1.21 s |
| Independent implementation oracle, same wheel, native PyTorch 2.15.0+cpu | 216 reference cases passed, 5.82 s |
| Architecture and examples | 16 doctests passed, all four examples ran. The training example predicted [0,0,1,1] at loss 0.02001454. |
| Packaging | setuptools 84.2.1, sole runtime dependency numpy==2.5.5, both environments passed pip check. Wheel SHA-256 `f497f846a9567f787cb892b827b820974aa2c82350dbf3fd6eb9d789f237d45c`. |

Both suites completed before training began. The new tests comprise 26 optimizer core cases, nine batching/microbatch cases and eight native optimizer comparisons. The latter each run nine steps on three parameters with different histories. They compare weights, momentum or Adam buffers and Adam counters after each step, across both dtypes and all four optimizers. PyTorch uses CPU with foreach and fused paths disabled. The float64 (atol, rtol) pair remains (1e−10, 1e−8), and the float32 pair remains (2e−5, 2e−4). The build script verified the import location in a fresh venv, then exercised the installed package from outside the checkout.

## Optimizer and batching contracts

`gradient.optim.SGD(params, *, lr, momentum=0)`, `Adam(params, *, lr=.001, betas=(.9,.999), eps=1e-8)` and `AdamW(..., weight_decay=.01)` accept a nonempty iterable of Parameters. Membership is fixed at construction with duplicate identities removed. All three provide `step()`, `zero_grad()` and a copied `state` snapshot keyed by Parameter. Skipping a missing gradient preserves weights, version, state, counter and decay. A zero array takes a step. Success installs new immutable arrays on the existing leaves, advancing each participating version once. Existing gradients remain available. Old recorded graphs detect the new versions.

- SGD subtracts ηg. Momentum first computes u′=μu+g from an initially zero buffer, then subtracts ηu′.
- Adam forms m′=β₁m+(1−β₁)g and v′=β₂v+(1−β₂)g². At that parameter's update count t, the direction is [m′/(1−β₁ᵗ)] / [sqrt(v′)/sqrt(1−β₂ᵗ)+ε]. AdamW multiplies the original weight by (1−ηλ) before subtracting the Adam update. Its moments are based on the loss gradient.
- The optimizer uses raw NumPy arrays. It stages weights and state for every active parameter before swapping any storage. An invalid gradient or unrepresentable update on a later parameter leaves all versions, weights, counters, existing buffers and gradients intact. A retained graph remains usable after a rejected step. This is the architecture's single-writer contract.
- Float64 working arithmetic and multiplying (1−β₂) into g before the second multiply preserve representable weighted squares. The first Adam step with g≈1e20 in float32, or g=1e155 in float64, gives a finite stored second moment and weight ≈−0.5 from zero at lr=0.5. The unweighted native squares overflow. For float32 g≈1e−22 and ε=1e−25 the wide current direction is ≈0.999, although the stored second moment rounds to zero. Persistent weights and moments round to the parameter dtype once per step. Very small state can lose history and a small weight update can round away. A float32 gradient near 1e30 requires a second moment beyond float32 range under the default β₂ and raises transactionally. Float64 working range still limits exceptional inputs and hyperparameters.
- Tests hand-check three scalar updates with varying signs. They separately check tied parameters, state ownership, None and zero gradients, epsilon placement, decay, late failure and stale graphs. The accepted numerical limits of cross-entropy continue to apply.
- `gradient.data.batches(X,y,*,batch_size,shuffle,rng)` visits all aligned samples once. A shuffled epoch allocates one permutation and gathers only the active batch. Sequential batches use first-axis slices. Accumulating each microbatch mean with seed n_batch/n_total matches a full-batch mean gradient for batches of 3, 3 and 1 in both precisions.

## Data and protocol

Alpaydin and Kaynak (1998) supplied the Optical Recognition of Handwritten Digits dataset. The processed files separate 30 training writers from 13 official test writers. The cached archive is distributed unchanged under CC BY 4.0. The experiments divide the 64 input counts by 16. The fitting set contains 3,439 rows and the validation set contains 384, using the nearest integer to 10% within each training class. The official 1,797 test rows were evaluated only after the final epoch of each primary digits model. [UCI dataset and license](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

| File | SHA-256 |
|---|---|
| Original UCI ZIP | `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0` |
| optdigits.tra | `e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd` |
| optdigits.tes | `6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8` |

SeedSequence(3500) spawns separate generation, split, initialization and ordering streams. Split indices, initial weight hashes, per-epoch order hashes and the configuration accompany each run. Both digits models use float32, batch size 64, Adam at lr 0.001, 30 epochs, zero bias and Xavier output initialization. The MLP hidden layer uses He normal initialization. The most frequent fitting label is 1. Predicting it gives 10.18% training, 10.16% validation and 10.13% official test accuracy.

The synthetic moons contain 600 samples per class on two semicircles with Gaussian noise σ=0.15. The stratified fitting, validation and test sets have 840, 180 and 180 rows. The primary float32 MLP uses widths 2→32→32→2, two ReLUs and 40 epochs of Adam at lr 0.003. All hyperparameters, including the comparison learning rates, were fixed before any runs. [Protocol](../experiments/phase5/protocol.json)

## Primary results

All losses are mean cross-entropy in natural log units. Each history records the online sample-weighted loss and a separate evaluation of the entire fitting and validation sets at the end of the epoch. The table reports the latter for the final weights. Training seconds include the mini-batch loop. Epoch wall time also includes both evaluations. Peak RSS is Linux process lifetime high-water memory including imports and dataset loading.

| Model | Parameters | Train loss initial → final | Train acc. | Validation acc. | Test acc. | Test loss | Training s | Epoch wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two moons MLP | 1,218 | 0.71100 → 0.02323 | 99.29% | 100.00% | 99.44% | 0.04860 | 0.872 | 0.937 | 50.10 |
| Digits linear | 650 | 2.49981 → 0.32459 | 94.36% | 95.57% | 91.93% | 0.37420 | 1.165 | 1.278 | 49.02 |
| Digits MLP | 4,810 | 2.43988 → 0.06081 | 98.69% | 97.92% | 95.27% | 0.14038 | 2.155 | 2.333 | 49.35 |

The MLP's lowest official class accuracy was digit 8 at 90.23% (157/174), and its highest was digit 0 at 98.88% (176/178). Its results file contains all ten per-class accuracies and the 10×10 confusion matrix, with true classes as rows. The decision-region plot uses actual predictions on a 120×120 grid and overlays held-out moon samples. [Digits MLP results](../artifacts/phase5/results/digits-mlp/results.json) · [Moons boundary](../artifacts/phase5/results/decision-boundary.svg) · [Digits learning curves](../artifacts/phase5/results/digits-mlp.svg)

## Controlled comparisons

All four float32 study runs used the identical moons MLP, split, initial weight bytes, batch orders and 280 updates. Only fitting and validation examples participated. Adam and AdamW used β=(0.9,0.999), ε=1e−8. The relative convergence applies to these predeclared settings.

| Optimizer | Setting | Final train loss | Final validation loss | Validation acc. | Training s | Epoch wall s |
|---|---|---:|---:|---:|---:|---:|
| SGD | lr .05 | 0.19668 | 0.17707 | 91.67% | 0.333 | 0.365 |
| Momentum | lr .03, μ .9 | 0.03768 | 0.02679 | 100.00% | 0.368 | 0.400 |
| Adam | lr .003 | 0.06550 | 0.04730 | 97.78% | 0.423 | 0.454 |
| AdamW | lr .003, λ .01 | 0.06598 | 0.04777 | 97.78% | 0.437 | 0.470 |

The paired experiment trained the same float64 network with Adam at lr .003 for 140 steps. Across all validation logits the initial maximum absolute difference was 4.03e−16. The first batch losses matched exactly. Across the first five steps the largest absolute gradient difference was 1.12e−16 and the largest post-update weight difference was 1.12e−16 (rounded upward). Final weights differed by at most 8.89e−16. Native matrix operations, reductions and moment arithmetic can differ in rounding order. The traces showed no material accuracy difference. [Measured comparison table](../artifacts/phase5/results/comparison.csv) · [Trace differences](../artifacts/phase5/results/paired-errors.json) · [Optimizer curves](../artifacts/phase5/results/optimizer-study.svg)

| Backend | Initial train loss | Final train loss | Validation acc. | Training s | Epoch wall s | Whole run s¹ | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRADIENT 0.1.0a6 | 0.71100 | 0.12819 | 96.67% | 0.196 | 0.214 | 0.266 | 45.16 |
| PyTorch 2.15.0+cpu | 0.71100 | 0.12819 | 96.67% | 0.231 | 0.245 | 4.184 | 333.70 |

¹ Whole-run time starts on entry to the training driver and includes backend setup. Torch initialization/import during setup accounts for part of that interval. Common top-level imports precede this timer. Epoch timings exclude backend setup. Runs used separate fresh processes on logical CPU 2 of the Ryzen 5 3500U, AC power, schedutil governor, one NumPy/OpenBLAS thread and one PyTorch intra-op and inter-op thread. Each configuration was timed once. These measurements describe this workload. Full performance qualification remains open.

## Reproduction and review bundle

Extract the source and results archives in the same parent directory. Their common root is gradient-0.1.0a6. The results archive supplies the verified UCI ZIP, raw CSV histories, split indices, model and optimizer settings, confusion matrices, environment metadata, raw paired arrays, SVG figures and test logs. The source archive contains the runnable scripts. The shipped wheel can be tested directly using the separate installed-wheel and reference instructions in the README. The following repeats the local build and experiment commands. Use the README to provision the dependency wheelhouse and CPU reference venv on another host.

```sh
repo=$PWD
cache="$repo/artifacts/phase5/cache"
wheels=/tmp/gradient-phase1-0OlzVVCv/wheels
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$wheels"
PYTHON="$repo/.venv/bin/python" bash scripts/verify-wheel.sh
wheel="$repo/dist/gradient-0.1.0a6-py3-none-any.whl"
ref="$repo/artifacts/phase1/torch-cpu/bin/python"
(cd /tmp && "$ref" -m pip install --no-deps --no-index "$wheel" && "$ref" -m pip check && \
    "$ref" -I "$repo/tests/reference/check_environment.py" && \
    "$ref" -I -m pytest -q --import-mode=importlib "$repo/tests/reference")

"$repo/.venv/bin/python" -m venv "$repo/artifacts/phase5/env"
py="$repo/artifacts/phase5/env/bin/python"
"$py" -m pip install --no-index --find-links "$wheels" "$wheel"
"$py" -m pip check
out=$(mktemp -d /tmp/gradient-experiments-XXXXXXXX)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /tmp
for job in moons digits-linear digits-mlp study-sgd study-momentum study-adam study-adamw pair-gradient pair-torch; do
    runner="$py"
    if [ "$job" = pair-torch ]; then runner="$ref"; fi
    taskset -c 2 "$runner" "$repo/experiments/phase5/run.py" "$job" --cache "$cache" --output "$out" || exit 1
done
"$py" "$repo/experiments/phase5/summarize.py" "$out"
```

Each job writes its configuration before training, flushes its history each epoch and writes a final JSON record. A new output directory protects earlier observations. A failure after job creation writes a failure record. All nine jobs completed on their first run. The initial sandbox download encountered DNS restrictions; the authorized download from UCI succeeded before training. The comparative checks validated initial weight hashes, split indices and every epoch's order hashes. No protocol changes or test-set tuning were used.
