# GRADIENT

GRADIENT is a CPU-first deep learning framework under development in Python and NumPy. Phase 5 adds transactional SGD, Momentum, Adam and AdamW updates, deterministic mini-batches, and end-to-end CPU training. The [architecture review](docs/architecture.md) defines the roadmap and acceptance criteria.

```python
from gradient import Tensor

x = Tensor(3., requires_grad=True)
a = x * x
loss = a * a + a
loss.backward(retain_graph=True)
assert loss.item() == 90 and x.grad.item() == 114
loss.backward()
assert x.grad.item() == 228
```

A tensor owns its array. Editing the input or the array returned by `numpy()` cannot alter the stored value. NumPy float32 and float64 inputs keep their precision and acquire native byte order. Python numeric sequences default to float32. For an integer ndarray, pass an explicit floating dtype. Use `item()` for a rank-zero tensor.

A Parameter is a tracked leaf. Internal storage replacement keeps its Python identity and increments its version. Reading `grad` gives an independent copy or `None`. Resetting gradients leaves the parameter value and version intact.

A tracked operation records one input slot per operand. Backward adds contributions from all paths into each leaf. For an array output pass a seed of exactly its shape and native dtype. A seed selects the weighted sum of output coordinates to differentiate. Each call uses fresh temporary gradients. Leaf gradients accumulate until `zero_grad()`. By default a successful backward consumes the reachable operation records. Retain the graph if another loss or another seed will need the same intermediate. Changing a parameter invalidates graphs recorded against its old version.

Tensor arithmetic includes `+`, `-`, `*`, `/`, unary negation, and `sum` and `mean` with optional axes and `keepdims`. The `@` operator accepts vectors, matrices and broadcast batches of matrices. Float32 forward matmul follows NumPy. Its backward pass contracts and reduces in float64. Use `reshape(shape)` for C-order reshaping and `permute(axes)` to reorder all dimensions. Real Python scalar literals work on either side of arithmetic. Tensor operands must have matching dtypes. Use `x.detach()` to keep an immutable, untracked snapshot and `with no_grad():` for inference. Use `gradcheck(fn, inputs, seed=...)` for coordinatewise central differences of a smooth, deterministic function on independent float64 arrays.

## Differentiable predictions and losses

For a batch of observations, `logits = features @ weights + bias` produces one score per class and observation. `gradient.nn.functional.cross_entropy(logits, labels)` uses the last axis for classes and expects integer labels shaped like the leading dimensions. `mse_loss(prediction, target)` requires matching shapes and dtypes. Both accept `reduction="none"`, `"sum"` or `"mean"`. A mean needs at least one loss element.

Call `exp()`, `log()`, `relu()`, `sigmoid()` and `tanh()` on Tensors. These functions preserve shape and dtype. Log is differentiable on positive inputs. ReLU uses zero slope at zero. [Differentiable linear classifier example](examples/linear_loss.py)

## Neural network modules

```python
import numpy as np
from gradient import Tensor, nn

rng = np.random.default_rng(3500)
model = nn.Sequential(nn.Linear(3, 5, rng=rng, init="he"), nn.ReLU(),
                      nn.Linear(5, 2, rng=rng))
scores = model(Tensor([[1., 2., 3.]]))
nn.functional.cross_entropy(scores, [1]).backward()
state = model.state_dict()
model.load_state_dict(state)
```

In a custom `nn.Module`, call `super().__init__()`, use `register_parameter(name, p)` or `add_module(name, child)`, and implement `forward`. Registration makes each member available by its name. Reusing a Parameter or child at multiple names shares its weights. Enumeration visits registered members depth-first in insertion order, yielding the first qualified name for each parameter identity. The state dictionary maps those canonical names to independent NumPy arrays. Loading validates all keys, shapes and dtypes, then replaces storage, increments each version once and clears its gradient. An unsuccessful load preserves existing graphs and gradients.

## Train on CPU

For each mini-batch, call `optimizer.zero_grad()`, compute a loss, call `loss.backward()`, then `optimizer.step()`. A missing gradient skips the parameter, including AdamW decay. A zero gradient participates in the update. Inspect `optimizer.state` for independent NumPy snapshots. Use `gradient.data.batches(X, y, batch_size=64, shuffle=True, rng=order)` with an explicit NumPy Generator.

Run `python -I examples/train.py` after installing the wheel. Fixed-protocol experiments cover two moons, writer-separated UCI digits, four optimizers and a CPU PyTorch comparison. [Training example](examples/train.py) · [Phase 5 verification and reproduction](docs/phase5-verification.md)

## Save weights, resume training and inspect a graph

Use `checkpoint.save(path, model)` and `checkpoint.load(path, model)` for inference weights. For training, clear all model gradients at the epoch boundary. Pass the optimizer and a run-state dictionary containing `next_epoch`, `data_fingerprint`, `split_id`, `config_id` and `rng_states`. Map each generator name to its `bit_generator.state`. Loading into a compatible model and optimizer returns the run state. Check its identifiers and assign the returned states to the corresponding generators before taking the next batch. A successful load preserves parameter identities, increments versions and clears gradients. [Executable resume example](examples/resume.py)

`gradient.graph.to_svg(output)` returns standalone SVG text. Render before consuming the graph, or after `backward(retain_graph=True)` to include accumulated leaf gradients. Every operand slot gets a separate labeled edge, including both uses of a tied input. [Phase 6 verification, figures and reproduction](docs/phase6-verification.md)

## CPU performance

On the Ryzen 5 3500U with one thread and battery power, backward for float32 `(16,1,32,128) @ (16,128,64)` took 30.21 ms median in a8 and 34.32 ms in the paired a7 baseline. Packing independent batch axes into two float64 matrix products reduced traced peak allocations from 23.75 to 9.25 MiB. The 64→64→10 MLP at batch 32 took 1.181 ms per complete Adam step in GRADIENT and 1.046 ms in CPU PyTorch. These results describe the measured shapes, precision rules and machine state. [Benchmark report and reproduction](docs/phase7-performance.md)

## Build and test the wheel

Run from the repository root with CPython 3.14.10. The verification script creates a temporary clean venv, builds the wheel with the pinned setuptools backend, checks the import path, and runs the core tests in isolated Python mode outside the checkout. It also executes the numerical examples in the architecture review and all five executable examples. The verified wheel is copied to `dist/` and its SHA-256 is printed.

```sh
PYTHON="$PWD/.venv/bin/python" bash scripts/verify-wheel.sh
```

To run the same verification offline, fetch the dependency wheels once on a connected machine with a matching interpreter and platform. The core tests and example use local arrays only.

```sh
wheelhouse=$(mktemp -d)
.venv/bin/python -m pip download --only-binary=:all: --dest "$wheelhouse" \
    setuptools==84.2.1 numpy==2.5.5 pytest==9.2.0
PIP_NO_INDEX=1 PIP_FIND_LINKS="$wheelhouse" PYTHON="$PWD/.venv/bin/python" \
    bash scripts/verify-wheel.sh
```

To run the example separately, install the built wheel into an active Python 3.14 venv and execute the file.

```sh
python -m pip install dist/gradient-0.1.0a8-py3-none-any.whl
python -I examples/linear_loss.py
```

## Verify the external CPU reference

These commands create a separate environment on Linux x86-64. The constraints capture the versions resolved for the Python 3.14.10 reference run. The smoke check uses NumPy interoperability and asserts the loss, gradient, dtype and CPU device. The differential suite checks forward values and every tracked input gradient on the same wheel as the core suite, using native CPU torch operations in both precisions.

```sh
python3.14 -m venv artifacts/phase1/torch-cpu
ref=artifacts/phase1/torch-cpu/bin/python
"$ref" -m pip install --only-binary=:all: -c tests/reference/constraints-cpu.txt numpy==2.5.5
"$ref" -m pip install --only-binary=:all: -c tests/reference/constraints-cpu.txt \
    --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
"$ref" -m pip install dist/gradient-0.1.0a8-py3-none-any.whl pytest==9.2.0
"$ref" -m pip check
"$ref" -I tests/reference/check_environment.py
repo_root=$PWD
(cd /tmp && "$repo_root/$ref" -I -m pytest -q --import-mode=importlib "$repo_root/tests/reference")
```

Core tests and oracle checks are project-owned. Independent reviewers run their separately maintained acceptance suites against the identified wheel.
