# Engineering guide

## Start with one derivative

Run the shared-product example in the [README](../README.md). For `x=3`, the two branches yield a total gradient of 114. Try `loss.backward(retain_graph=True)` before a second backward call. The persistent leaf buffer becomes 228. If you omit retention on the first call, the second call raises. A retained graph also checks parameter versions when training steps replace their storage.

## API map

| Task | Entry points | Contract |
|---|---|---|
| Own and export data | `Tensor(data, dtype=..., requires_grad=...)`, `.numpy()`, `.item()` | Copies external storage, exports an independent ndarray, extracts rank-zero scalars |
| Differentiate | `.backward(seed, retain_graph=False)`, `.grad`, `.zero_grad()`, `.detach()`, `no_grad()` | Non-scalar outputs need exact seed shape and dtype. Persistent gradients belong to leaves. |
| Compose | `nn.Module.register_parameter`, `.add_module`, `nn.Sequential`, `nn.Linear`, `nn.ReLU` | Parameter enumeration deduplicates shared objects. Linear takes an explicit generator and preserves leading dimensions. |
| Train | `data.batches`, `nn.functional.cross_entropy`, `nn.functional.mse_loss`, `optim.SGD/Adam/AdamW` | Labels use the last logits axis. Epoch loss is weighted by sample count. Missing gradients skip updates. |
| Save | `checkpoint.save(path, model, optimizer=..., run_state=...)`, `checkpoint.load(path, model, optimizer=...)` | Validate shapes, aliases, state and counters before replacing any storage. Persist RNGs at epoch boundaries. |
| Inspect | `graph.to_svg(output)`, `testing.gradcheck(fn, inputs, seed=...)` | Render a live graph, or check derivatives against float64 finite differences. |

## Decisions worth explaining in an interview

1. **Why record operand slots?** For `x*x`, deduplicating parents before differentiation loses one term. Traversal deduplicates nodes by identity but processes both slots. A fresh adjoint map sums consumers’ contributions before each VJP. Leaf updates commit only after all reachable operations succeed. [Reverse traversal](architecture.md#7-reverse-mode-differentiation-algorithm)
2. **Why reduce before casting?** Broadcasted derivatives can contain opposite-signed terms that overflow individually in float32 and sum to a representable gradient. The affected kernels widen before multiplication or division and retain precision through contraction. Scalar and empty dimensions have explicit shape contracts. [Precision rules](architecture.md#11-numerical-stability)
3. **Why pack batch axes?** On large disjoint broadcast axes, the raw adjoint can exceed the useful gradient by orders of magnitude. Packing the seed lets wide GEMMs contract those axes directly. Small tracked operations still pay a dispatch cost. The rejected blocking trial and the retained implementation have separate measurements. [Benchmark methodology and results](phase7-performance.md)
4. **Why keep parameter identity stable?** Optimizers and tied modules refer to one object. Replacing its storage once per update preserves membership and advances a version counter. Retained graphs detect stale forward data. Each Adam parameter has its own update count. [Optimizer equations, bias correction and epsilon placement](architecture.md#5-public-api-specification)
5. **What makes resumption exact?** Model weights alone omit momentum, moments, counters and the next shuffle. A checkpoint records these plus run identifiers and alias topology. NPZ uses bounded numeric members and a UTF-8 JSON manifest. Atomic replacement protects the preceding checkpoint. Authenticity still requires a trusted digest or signature. [Format and parser limits](architecture.md#phase-6-file-and-rendering-contracts)

## Reproduce a result

Run the full-batch and mini-batch examples from the [quick start](../README.md#train-and-evaluate). For a new deterministic training experiment follow the [original data and split protocol](phase5-verification.md). The [Studio guide](../studio/README.md) covers drawing, training and graph inspection. For a fresh CPU comparison use the [benchmark worker and sampling commands](phase7-performance.md#qualification-and-reproduction). Historical phase reports reference separately archived evidence beneath `artifacts/`; original archives remain available to the project owner. Studio includes compact offline projections and source checksums.

For RC qualification use `bash scripts/build-release.sh` and `bash scripts/check-distributions.sh` in a checkout with CPython 3.14.10. To operate offline, set `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` to your populated wheelhouse. CPU PyTorch lives in a separate reference environment. Run the differential suite from outside the checkout with `python -I -m pytest --import-mode=importlib /path/to/checkout/tests/reference` after installing the candidate and the pinned CPU oracle. The browser gate uses `bash scripts/qualify-browser.sh`.
