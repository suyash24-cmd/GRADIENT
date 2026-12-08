![GRADIENT — Intelligence from First Principles](docs/release/banner.svg)

# GRADIENT

GRADIENT is a CPU-first deep learning framework built in Python and NumPy. Follow one prediction from an owned array through a dynamic graph, a reverse pass and a transactional parameter update. The same implementation powers an offline training laboratory and a classifier trained on writer-separated handwritten digits.

![Studio with two-moons decision boundary, train and validation loss, network architecture and live controls](studio/screenshots/training-lab.png)

## Run it

From the complete source checkout or review archive, use CPython 3.14.10 on Linux. The package requires Python 3.14.x and NumPy 2.5.5.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install .
./studio/run
```

Open **http://127.0.0.1:8765**. Studio serves its own assets and initializes with a recorded run. **Start training** fits a fresh network. For core-only installation, pass the downloaded wheel filename to pip inside a fresh venv. The PyPI name `gradient` belongs to another project. [Studio guide](studio/README.md) · [Live training demo](docs/release/studio-demo.gif)

## A shared node, one reverse pass

```python
from gradient import Tensor

x = Tensor(3., requires_grad=True)
a = x * x
loss = a * a + a
loss.backward()
assert loss.item() == 90 and x.grad.item() == 114
```

At the output, backward seeds a scalar adjoint of one. Both consumers contribute to the adjoint of `a` before its product rule runs. Each occurrence of `x` then contributes separately. An iterative traversal visits each operation once. Leaf gradients accumulate across calls. Request `retain_graph=True` on the first pass to reuse its graph.

```mermaid
flowchart LR
    M[Modules and losses] --> T[Tensor operations]
    T --> N[NumPy arrays and BLAS]
    T --> G[Ordered operation records]
    G --> V[Reverse traversal and VJPs]
    V --> L[Leaf gradients]
    L --> O[SGD / Adam / AdamW]
    O --> P[Versioned parameters]
    P --> M
```

## Train and evaluate

```python
import numpy as np

from gradient import Tensor, data, nn, no_grad, optim

x = np.array([[-2, -1], [-1, -2], [1, 2], [2, 1]], np.float32)
y = np.array([0, 0, 1, 1])
init, order = [np.random.default_rng(s) for s in np.random.SeedSequence(3500).spawn(2)]
model = nn.Linear(2, 2, rng=init)
optimizer = optim.SGD(model.parameters(), lr=.1, momentum=.5)
for epoch in range(10):
    for features, labels in data.batches(x, y, batch_size=3, shuffle=True, rng=order):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(Tensor(features)), labels)
        loss.backward()
        optimizer.step()

with no_grad():
    scores = model(Tensor(x))
    print("Final loss", nn.functional.cross_entropy(scores, y).item())
    print("Predictions", scores.numpy().argmax(axis=-1))
```

## Framework surface

| Component | Operations and contracts |
|---|---|
| Tensor | float32/float64, scalar and broadcast arithmetic, general batched matmul, sum, mean, C-order reshape, axis permutation, exp, log, sigmoid, tanh and ReLU |
| Modules | Linear, ReLU and Sequential, explicit child and parameter registration, tied-weight deduplication, seeded Xavier/He initialization |
| Losses and updates | Class-last cross-entropy and equal-shape MSE. SGD with optional momentum, Adam and AdamW. Each step validates and stages state before changing parameters. |
| Inspection | Finite-difference gradcheck and standalone SVG graph export with numbered operand edges |
| Checkpoints | Versioned NPZ with JSON metadata, numeric arrays and pickle disabled. Exact epoch-boundary resume includes optimizer and named RNG state. |

The checkpoint gate reproduced 162 digits minibatch losses exactly. Seeds, split rules, source hashes and per-epoch batch order are recorded for the training experiments. [API and internals](docs/engineering-guide.md) · [Checkpoint format and security](docs/architecture.md#phase-6-file-and-rendering-contracts)

## Measured results

| Experiment | Held-out accuracy | Protocol |
|---|---:|---|
| Two moons | 99.44% | 2→32→32→2 ReLU MLP, 180 test examples |
| UCI digits, linear | 91.93% | Official writer-separated test set, 1,797 examples |
| UCI digits, MLP | 95.27% | 64→64→10, 30 epochs, Adam, float32 |

On the Ryzen 5 3500U with one thread and battery power, float32 backward for **(16,1,32,128) @ (16,128,64)** took **34.32 → 30.21 ms** after packing disjoint batch axes. Peak traced allocation fell **61.05% (23.75 → 9.25 MiB)**. Small asymmetric tracked forward cost 3.10 µs more. At batch 32 the MLP Adam step took 1.181 ms in GRADIENT and 1.046 ms in CPU PyTorch. Float32 matmul adjoints use wider contractions in GRADIENT. [Raw-evidence methodology and quartiles](docs/phase7-performance.md) · [Experiment protocol and results](docs/phase5-verification.md)

## Verification and scope

The independent Phase 8 review reported **836 passing checks**. The repository supplies **380 core tests, 217 native PyTorch comparisons, 52 Studio tests and 16 architecture doctests**. A further **171 checks** belong to the independent reviewer. Studio's published validation accuracy describes its seeded fixture. Digit drawings can differ substantially from UCI samples.

The release targets eager first-order differentiation on dense CPU arrays. Higher-order gradients, GPU execution and convolution are outside its scope. Extreme float64 softmax probabilities can underflow before multiplication by a large upstream seed. Studio runs one local job shared by browser tabs. [Precision policy](docs/architecture.md#11-numerical-stability) · [Release qualification](docs/release/verification.md)

Development used AI coding-agent assistance with human-directed requirements, testing and independent review. Original code and documentation are [MIT licensed](LICENSE). UCI examples carry CC BY 4.0 attribution. [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Credits and license scope](NOTICE.md) · [Release notes](CHANGELOG.md)
