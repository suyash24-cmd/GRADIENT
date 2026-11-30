# GRADIENT

GRADIENT is a CPU-first deep learning framework under development in Python and NumPy. Phase 1 provides the tensor and parameter foundation. The [architecture review](docs/architecture.md) defines the roadmap and acceptance criteria.

```python
from gradient import Parameter, Tensor

x = Tensor([[1, 2], [3, 4]])
w = Parameter(0.5)
assert x.shape == (2, 2) and w.version == 0
```

A tensor owns its array. Editing the input or the array returned by `numpy()` cannot alter the stored value. NumPy float32 and float64 inputs keep their dtype. Python numeric sequences default to float32. For an integer ndarray, pass an explicit floating dtype. Use `item()` for a rank-zero tensor.

A Parameter is a tracked leaf. Internal storage replacement keeps its Python identity and increments its version. Reading `grad` gives an independent copy or `None`. Resetting gradients leaves the parameter value and version intact.

## Build and test the wheel

Run from the repository root with CPython 3.14.10. The verification script creates a temporary clean venv, builds the wheel with the pinned setuptools backend, checks the import path, and runs the core tests in isolated Python mode outside the checkout. It also executes the numerical examples in the architecture review and the minimal example. The verified wheel is copied to `dist/` and its SHA-256 is printed.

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
python -m pip install dist/gradient-0.1.0a1-py3-none-any.whl
python -I examples/tensor_foundation.py
```

## Verify the external CPU reference

These commands create a separate environment on Linux x86-64. The constraints capture the versions resolved for the Python 3.14.10 reference run. The smoke check uses NumPy interoperability and asserts the loss, gradient, dtype and CPU device. Phase 1 has no GRADIENT backward operation to compare with the oracle.

```sh
python3.14 -m venv artifacts/phase1/torch-cpu
ref=artifacts/phase1/torch-cpu/bin/python
"$ref" -m pip install --only-binary=:all: -c tests/reference/constraints-cpu.txt numpy==2.5.5
"$ref" -m pip install --only-binary=:all: -c tests/reference/constraints-cpu.txt \
    --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
"$ref" -m pip check
"$ref" -I tests/reference/check_environment.py
```

Core tests and oracle checks are project-owned. Independent reviewers run their separately maintained acceptance suites against the identified wheel.
