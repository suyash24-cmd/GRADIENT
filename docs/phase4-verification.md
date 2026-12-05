# GRADIENT 0.1.0a5 · Phase 4 verification

**Local acceptance passed. Independent Phase 4 review is pending.** The new package adds explicit Module registration, Linear, Sequential and ReLU, seeded Xavier uniform and He normal initialization, and in-memory parameter state. Linear uses the accepted Tensor operations for all leading dimensions. Phase 3's independent reviewer reported 562 passing checks and a score of 96/100 for 0.1.0a4.

| Installed-wheel check | Observed result |
|---|---|
| Core, including all previous core cases | 281 passed in 1.25 s, including 26 new cases |
| Native PyTorch CPU comparisons | 208 passed in 4.83 s, including eight new full MLP cases |
| Architecture doctests and executable examples | All 16 doctest examples and three scripts passed |
| Environment | CPython 3.14.10, NumPy 2.5.5, pytest 9.2.0. CPU reference 2.15.0+cpu. Both environments passed pip check. |
| Build | setuptools 84.2.1, offline wheelhouse. The fresh venv imported GRADIENT from /tmp/tmp.QXv4GhEYsl/env/lib/python3.14/site-packages/gradient. |
| Wheel | gradient-0.1.0a5-py3-none-any.whl, 16,617 bytes. SHA-256 `4db1f36d821e423160d1ae0343265317d5e97003279e9147b97a4635e70b19c3`. |

### What the new cases establish

- A parameter tied across distinct modules and a child called multiple times appear once under their first depth-first name. Every use contributes to its gradient. Duplicate names and direct or indirect cycles raise before registration.
- With identical generator states, Linear matches explicit NumPy draws for each initializer in both dtypes. The stream advances across layers and enabling bias introduces no additional draw.
- A state round trip copies the input arrays, preserves parameter identity and ties, clears gradients, and increments each version once even for identical values. A prior graph then raises a stale-version error. A bad final array, missing or extra key, or invalid mapping leaves earlier weights, gradients and versions intact. A retained graph still backpropagates after that rejection.
- The torch oracle evaluated a nested MLP with one block used twice. The two models started from identical weights. The tests compared logits, unreduced class-last cross-entropy, the seeded input gradient and every parameter gradient across vector, batch, higher-rank and empty inputs in both precisions. The existing comparison tolerances were used.

### Reproduction

Run from the checkout with the local wheel cache and existing CPU reference venv. The README gives their setup commands. The verifier runs its build, installation, core tests, doctests and examples outside the source tree.

```sh
repo=$PWD
PIP_NO_INDEX=1 PIP_FIND_LINKS=/tmp/gradient-phase1-0OlzVVCv/wheels \
    PYTHON="$repo/.venv/bin/python" bash scripts/verify-wheel.sh
ref="$repo/artifacts/phase1/torch-cpu/bin/python"
wheel="$repo/dist/gradient-0.1.0a5-py3-none-any.whl"
(cd /tmp && "$ref" -m pip install --no-deps --no-index "$wheel" && "$ref" -m pip check && \
    "$ref" -I "$repo/tests/reference/check_environment.py" && \
    "$ref" -I -m pytest -q --import-mode=importlib "$repo/tests/reference")
sha256sum "$wheel"
```

The in-memory state mapping holds canonical names and arrays. The receiving model supplies its module topology and weight ties. The known Phase 3 limitation persists for extreme float64 cross-entropy: a probability can underflow before multiplication by a very large upstream seed.
