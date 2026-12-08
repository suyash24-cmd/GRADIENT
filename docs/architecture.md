# GRADIENT Phase 0 architecture review

**Proposed release boundary.** Build one dense, eager, first-order CPU training path from NumPy arrays to a trained multilayer perceptron (MLP). The review turns on three questions. Can every operand receive a gradient of exactly its own shape? Can a second backward pass use precisely the intended forward values? Can another person reproduce the evidence from an installed wheel? A feature enters the release only when its answers are testable.

## 1. Executive technical overview

NumPy owns storage, strides, vectorized arithmetic, and matrix kernels. GRADIENT owns operation recording, derivatives, graph lifetime, parameters, optimizers, serialization, and training. Python executes once per tensor operation. A scalar node per element would turn a single matrix product into a large Python graph before BLAS could do any work. A static graph compiler would introduce a second execution model before there is a qualified first one.

The seven-day deliverable is a wheel, a reference-tested differentiation engine, and two reproducible digit-classification runs with CPU measurements. Correctness comparisons, model training, and measurements are release work. All performance and experiment thresholds below are prospective.

The initialized Fedora x86-64 venv imports CPython 3.14.10, NumPy 2.5.5 and pytest 9.2.0. PyTorch and setuptools are absent there. Use NumPy as the sole third-party runtime dependency. The isolated reference environment resolved and imported CPU PyTorch 2.15.0+cpu with CPython 3.14.10 and NumPy 2.5.5 on Fedora x86-64. Its float64 squared-sum backward returned loss 13 and gradient [4, −6] for [2, −3]. Pip reported consistent requirements. The reference environment is separate from the runtime and wheel-build environments. Reproduction commands are in the README. [NumPy release](https://pypi.org/project/numpy/2.5.5/) · [pytest release](https://pypi.org/project/pytest/9.2.0/) · [setuptools metadata](https://pypi.org/project/setuptools/) · [PyTorch CPU wheels](https://download.pytorch.org/whl/cpu/torch/)

## 2. Mathematical foundations

For an output array `y = f(x)`, use the real inner product ⟨a,b⟩ = Σᵢ aᵢbᵢ. For an upstream array g of shape y, the vector–Jacobian product (VJP) is the array p of shape x satisfying **⟨p,h⟩ = ⟨g,Df(x)[h]⟩** for every perturbation h. This identity gives both the implementation rule and a test that never constructs a Jacobian. A scalar objective has seed 1. A tensor objective with a specified seed differentiates ⟨g,y⟩ while holding g fixed.

For multiple inputs there is one VJP contribution per operand position. The chain rule composes these along a path. Linearity adds them across paths. In the table, expressions for pointwise binary operations are in output coordinates. Apply the reduction in §8 to each operand separately.

| Forward | Contributions for incoming g | Value or metadata needed in backward |
|---|---|---|
| a+b, a−b | (g,g), (g,−g) | Input shapes |
| a×b | (g×b,g×a) | Opposite operand for each requested gradient |
| a/b, b nonzero | (g/b, −g×(a/b)/b) | Denominator for numerator VJP. Both original operands for float32 denominator VJP, native quotient and denominator for float64 |
| −a, exp(a), log(a) | −g, g×exp(a), g/a | Respectively nothing, original input for scaled exp, positive input |
| tanh(a), sigmoid(a) | g×(1−y²), g×y×(1−y) algebraically | Original input for stable tail derivatives |
| ReLU(a) | g×[a>0] | Boolean mask, derivative defined as zero at zero |
| reshape, permute | Restore input shape in forward logical order, apply inverse permutation | Input shape or inverse permutation |
| sum, mean | Restore reduced axes, broadcast g, scale by reciprocal count for mean | Shape, normalized axes, keepdims, count |
| a@b | Contract g with each opposite operand along its matrix axis | Operands as needed and original shapes, see §8 |

Backward kernels operate on ndarrays. A VJP never records a second graph. Higher derivatives would require differentiable VJPs or a separate transform and deserve their own design.

## 3. System architecture

1. A public Tensor method validates/coerces operands and calls one NumPy forward kernel. A small internal result constructor adopts the result and conditionally attaches its backward record.
2. The engine walks the graph reachable from the requested output. It calls local VJPs, checks their arity, shape and dtype, and commits gradients to participating leaves.
3. Layers compose the same public operations that a user can call directly. A classifier is `Linear → ReLU → Linear → cross_entropy`. The loss consumes logits.
4. An optimizer reads trainable leaves and accumulated gradients after backward. Batch ordering, metrics and checkpoints live outside the graph. Inference enters a nestable, exception-safe `no_grad()` context.

An operation author supplies a forward calculation, the minimum required saved state, an ordered VJP, validation, and numeric tests. Batched matmul needs a specialized kernel for its axis semantics. Cross-entropy needs one to control cancellation. A generic backend registry, graph compiler, custom allocator, and operator plug-in protocol each add contracts that the CPU release has no second implementation to exercise.

## 4. Tensor data model

| Field or boundary | Contract |
|---|---|
| Value | Private NumPy ndarray, including a 0-D ndarray for scalars. Shape, ndim and dtype are derived. Any NumPy-supported rank within memory limits, including dimensions of length zero. |
| Dtype | Real float32 or float64. Preserve float precision and normalize byte order to native during public construction, including an explicit non-native dtype. Tensor values, exports, parameter replacements, typed seeds and gradients use native float32 or float64. A typed seed or private replacement with a mismatched byte order raises a dtype error. Python numbers and numeric sequences default to float32. An explicit supported dtype permits conversion from real integer/floating inputs. Reject complex, bool and object data. A NumPy scalar follows the same dtype rules as a 0-D ndarray. Native Python real numeric sequences may contain nested rectangular sequences. Reject booleans even inside mixed numeric sequences, ragged shapes, and masked arrays. Index labels are separately validated integer arrays. |
| Binary inputs | Tensors must have the same dtype. Coerce a real Python scalar literal to its tensor operand's dtype. Wrap external arrays explicitly with Tensor. This makes a float64 reference run and a float32 training run easy to audit. |
| Ownership | Public construction copies external data. Public `numpy()` and gradient exports return independent copies. Internal results may adopt private arrays and views. `detach()` returns a constant leaf sharing the current immutable storage. |
| Differentiation | Fixed `requires_grad`, identity-based equality/hash for bookkeeping, and origin state (leaf, live operation, released operation). Only tracked leaves have a persistent gradient buffer. `None` means no contribution yet. |
| Trainable parameter | A tracked leaf whose Python identity is stable across steps and loads. A private update accepts a same-shape, same-dtype ndarray, copies it into immutable private storage, and increments a read-only version counter starting at zero. A failed update preserves the value, version and gradient. Storage replacement preserves accumulated gradients until reset. Existing views and saved forward arrays keep their original values. |

Keep NumPy's logical C-order for reshape and allow it to copy a non-contiguous input when needed. Permutations can share storage. Kernels must accept positive, negative, Fortran and zero strides wherever NumPy supports them. Public construction of a reversed view can normalize its strides when it copies. Test truly strided inputs at the kernel boundary as well as transposed tensors through the public API. Accumulators always own writable storage. Exposing a read-only view of caller-owned memory would let another alias invalidate a saved derivative.

## 5. Public API specification

The following is the proposed v0.1 surface. Shape or value errors raise `ValueError`, unsupported types raise `TypeError`, and graph-lifetime violations raise `RuntimeError`. Errors identify the operation and the offending shapes, axes or versions.

| API | Behavior |
|---|---|
| `Tensor(data, *, dtype=None, requires_grad=False)` | Leaf constructor. Read `shape`, `ndim`, `dtype`, `is_leaf`, `requires_grad`, `grad`. Use `numpy()` to export and `item()` for rank-zero values. |
| `+ - * / @`, unary minus | Reflected scalar arithmetic for the four pointwise operators. Matmul accepts two tensors of rank ≥1. |
| `x.reshape(shape)`, `x.permute(axes)` | C-logical reshape with NumPy's unambiguous single inferred dimension. Permute takes a complete permutation, supports normalized negative axes, rejects duplicates. |
| `x.sum(axis=None, keepdims=False)`, `x.mean(...)` | Axis is None, an integer or a tuple of integers. Scalar and empty-array contracts in §8. |
| `x.exp()`, `x.log()`, `x.relu()`, `x.tanh()`, `x.sigmoid()` | Elementwise, shape-preserving. |
| `x.backward(seed=None, *, retain_graph=False)` | Accumulates into tracked leaves. A scalar may omit the seed. Otherwise supply a numeric cotangent of the exact output shape and dtype. A Python real scalar seed takes the output dtype. Typed seeds may be NumPy arrays, NumPy floating scalars, or Tensors whose values act as constant cotangents. No seed broadcasting. |
| `x.zero_grad()`, `x.detach()`, `gradient.no_grad()` | Reset a tracked leaf gradient to None, detach a value, or suspend recording. Resetting an empty or untracked leaf is idempotent. Backward on an untracked tensor raises. |
| `nn.Module`, `nn.Parameter(data, *, dtype=None)` | Override `forward`, call `model(x)`. Explicit `register_parameter(name,p)` and `add_module(name,m)`. `named_parameters()`, `parameters()`, `state_dict()`, `load_state_dict(state)`. |
| `nn.Linear(in_features, out_features, *, rng, dtype=float32, bias=True, init="xavier")`, `nn.ReLU()`, `nn.Sequential(*modules)` | Linear accepts `(...,I)`. Weight shape `(O,I)`, bias `(O,)`, result `x @ weight.permute((1,0)) + bias`. Leading dimensions pass through. |
| `nn.functional.cross_entropy(logits, labels, reduction="mean")`, `mse_loss(prediction, target, reduction="mean")` | Both support the strings `none`, `sum` and `mean`. Class-last logits and integer labels. MSE uses equal-shaped, equal-dtype tensors and supports gradients to either tracked input. |
| `optim.SGD(params, *, lr, momentum=0)`, `Adam(params, *, lr=0.001, betas=(0.9,0.999), eps=1e-8)`, `AdamW(..., weight_decay=0.01)` | Momentum SGD uses the same class with positive momentum. AdamW shares Adam's moment update. Each exposes `step()` and `zero_grad()`. |
| `data.batches(X, y, *, batch_size, shuffle, rng)` | Yields pairs of arrays on the first axis. Keep the short final batch. Validate equal lengths and positive batch size. Shuffle one index vector per epoch. |
| `checkpoint.save(path, model, *, optimizer=None, run_state=None)`, `load(path, model, *, optimizer=None)` | Load into a constructed compatible model and optionally optimizer. Return the saved run state. See §10. |
| `graph.to_svg(output)`, `testing.gradcheck(fn, inputs, *, seed=None)` | Return standalone SVG text of a live graph, or check a callable from positional Tensor inputs to one Tensor. Gradcheck accepts independent float64 input arrays and uses scalar seed 1 or an explicit same-shaped array seed. It returns True on success and raises with operand, index, estimates and error on failure. |

Scalar exponentiation (`x ** p`, including integer exponents) is deferred beyond v0.1. Existing multiplication handles polynomial compositions. A future power primitive needs a separate domain and derivative contract at zero and for negative bases. The elementwise natural exponential `exp(x)` remains in the v0.1 plan.

Phase 1 exports `Tensor` and `Parameter` from `gradient`. Both constructors create leaves. Phase 4 re-exports the same Parameter class as `nn.Parameter`. Only boolean values, including NumPy boolean scalars, are valid `requires_grad` flags.

**Parameter and update conventions.** Registration is ordered. Reject duplicate names, dots in local names and module cycles. For tied parameters enumerate each identity once for updates, choose the first qualified name as canonical, and record all aliases in checkpoint metadata. Sequential registers children by index. Initialization uses an explicit NumPy Generator, zero biases, Xavier uniform bounds ±√(6/(I+O)) or He normal standard deviation √(2/I) for a ReLU hidden layer. Require positive fan sizes.

Phase 4 visits registered children and parameters depth-first in local insertion order. A shared child still executes at each use. Both parameter iterators emit each identity once. Explicit registration exposes the member as an attribute and rejects a collision with any existing attribute. A bare attribute assignment does not register a member. Sequential numbers its children from zero. Linear accepts `init="xavier"` or `init="he"` and requires a caller-supplied NumPy Generator. An empty Sequential returns its input.

The in-memory state dictionary is an ordinary mapping from canonical parameter names to writable, independent ndarrays. Loading into a compatible model requires that exact key set, native dtypes and shapes. The loader stages a private immutable copy for every parameter before installing any storage. Installation preserves registered identities and ties, advances each version once and clears gradients even for identical values. The receiving model defines the ties. Full topology and alias metadata belong to the file checkpoint schema in §10.

Let θ be the old parameter, g its gradient and η the learning rate. Plain SGD uses θ′ = θ − ηg. For Momentum, start v at zero and use v′ = μv + g and θ′ = θ − ηv′. Adam initializes m, v and per-parameter t at zero. Increment t on an actual gradient, update m′ = β₁m + (1−β₁)g and v′ = β₂v + (1−β₂)g², then use u = (m′/(1−β₁ᵗ))/(√(v′/(1−β₂ᵗ)) + ε). Adam uses θ′ = θ − ηu. AdamW uses θ′ = (1−ηλ)θ − ηu. Validate finite hyperparameters, η>0, ε>0, λ≥0, and μ and β in [0,1). Moments have parameter dtype. Skip every update, decay and counter for a None gradient. An explicit zero gradient participates. Each step handles each identity once and leaves its gradient available until reset. Validate the entire parameter list and gradient buffers before applying updates. Prepare replacement weights and optimizer state together before committing them, so an error on a later parameter permits a clean retry. A caller beginning a fresh optimization step clears gradients before accumulating at the new weights. [Adam](https://arxiv.org/abs/1412.6980) · [Decoupled weight decay](https://arxiv.org/abs/1711.05101)

Phase 5 optimizer arithmetic uses float64 working values. Adam multiplies the gradient by (1−β₂) before multiplying again, and computes the corrected denominator as sqrt(v)/sqrt(1−β₂ᵗ)+ε. The current update uses the newly computed wide moments. Persistent moments and weights round to parameter dtype once per step. A subnormal persistent moment can round to zero and lose history on the next step. Nonfinite gradients, working overflow and overflow on storage conversion raise before the batch of replacements commits. Float64 working arithmetic has finite range. Step leaves each existing gradient intact. Public optimizer state snapshots are independent copies. Adam counters belong to each parameter. SGD uses a momentum buffer only with positive momentum.

A training iteration has one owner for gradient reset. This example uses separate RNGs for weights and shuffling.

```python
optimizer.zero_grad()
logits = model(Tensor(batch_x))
loss = nn.functional.cross_entropy(logits, batch_y)
loss.backward()
optimizer.step()
epoch_loss_sum += loss.item() * len(batch_y)
```

## 6. Computational graph representation

Each tracked result has one record containing an operation name, ordered input slots, a plain VJP callable, saved arrays/metadata and the observed version of each direct Parameter input. Constant operands may appear in the record for values or visualization. Traversal propagates through tracked slots only. Each call creates a new result even when a layer or parameter is reused. A leaf has no producer. A released result keeps a distinct sentinel. There are no global tapes or child lists.

For `a = x*x` there is one tensor x, one result a and **two edges from x to a**, labeled 0 and 1. The VJP returns one contribution per slot, using None for untracked slots. A saved output can be its private ndarray. Capturing the output Tensor in its own closure would introduce a reference cycle.

For visualization, traverse the live record with deterministic local IDs. Draw one box per tensor (operation or leaf, shape, dtype), one labeled arrow per slot, and distinguish parameters. A topological-level layout rendered with standard-library XML suffices for small training graphs. Escape labels and render parallel edges with distinct slots. A released graph raises the same lifetime error as backward. Export before consuming it. This gives a viewable artifact on the target machine without a Graphviz installation.

## 7. Reverse-mode differentiation algorithm

1. Validate tracking and seed. An implicit seed is a rank-zero one of output dtype. A length-one vector still needs an explicit seed.
2. Build a parent-first postorder using iterative DFS with enter/exit frames and identity-based visited state. Mark a node finished after its parents. Check for released ancestors and stale direct parameter versions across the reachable graph before changing any gradients.
3. Create a fresh adjoint map with an owned copy of the root seed. Visit nodes in **reverse** postorder. Pop the complete adjoint g for each node. Stage g for a tracked leaf. For an operation, call its VJP once and add the returned arrays to the corresponding parent entries. Check exact expected shapes/dtypes before addition. The first insertion must be owned or copied before any in-place additions.
4. Prepare new leaf buffers from the staged deltas and any previous leaf gradients. Only after all computations succeed, swap these buffers into the leaves. Unless retention was requested, clear all traversed operation records and mark their tensors released. Drop traversal scratch.
5. A tracked leaf can itself be the root, repeatedly. Each such call adds just its seed. A retained output can be differentiated with a different seed on every call while its ancestors remain live and their parameter versions match. A consumed operation root or an otherwise live root with a consumed ancestor fails before committing anything.

Every consumer precedes its parents in the reverse walk, so by the time a VJP runs, its g includes every reachable downstream contribution. One visit per node is sufficient even with duplicate input slots. Scheduling is O(V+E) time and O(V+E) or less in metadata. Numerical work and array storage depend on kernel shapes. No Python recursion depth enters the contract.

## 8. Broadcasting and gradient reduction

**Undoing a broadcast.** Given raw gradient G of output shape S and original operand shape s, left-pad s with ones to len(S). Require each aligned extent to equal S or be 1. Sum with keepdims over every aligned extent where the padded extent is 1 and the output extent differs from 1. Finally reshape to exactly s, dropping only padded axes. Each input value influenced every output coordinate that broadcast from it, so its derivative is the sum over those coordinates. Use this routine for elementwise VJPs and matmul batch axes. [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)

For `(2,1,3) + (1,4,1) → (2,4,3)`, the first gradient sums axis 1 and the second sums axes 0 and 2. A scalar operand receives the total sum as shape `()`. For `(1,3) + (0,3) → (0,3)`, the first gradient is three zeros of shape `(1,3)`. Testing for “output extent >1” misses this case. Broadcasting forward uses views or ufunc broadcasting. Tiling a bias would allocate unnecessary copies.

**Reductions.** Normalize negative axes once against original rank, sort them and reject duplicates and out-of-range axes. None means every axis. An empty tuple means identity, including for scalars. Rank-zero values accept None and the empty tuple. An explicit integer axis on rank zero raises. For VJP, insert singleton dimensions at all removed positions if keepdims was false, then broadcast to the input shape. For mean, divide by the product of the original reduced extents. Empty sum has identity zero. Reject a mean with zero reduction count. An empty result is valid when the reduced extent itself is positive, e.g. `(0,3).mean(axis=1)`. For a permutation use the inverse axis order. For reshape restore by logical C-order even when the forward materialized a copy.

**Matrix multiplication.** Reject scalars and mismatched contracted dimensions. Promote a left vector `(K,)` to `(1,K)` and a right vector `(K,)` to `(K,1)`. Call these matrices A and B. Let P be their broadcast batch shape, M their row count on the left, N their column count on the right. NumPy removes the axes introduced for vectors from the public result. In backward, reshape g to `P+(M,N)` using the saved extents, including both singleton axes for vector–vector. Then compute

```text
dA = sum_to_shape(G @ swapaxes(B, -2, -1), A.shape)
dB = sum_to_shape(swapaxes(A, -2, -1) @ G, B.shape)
```

Restore each promoted operand to its original shape. Transpose only the final two axes. Avoid an unrestricted squeeze, which could discard a real singleton batch. The formulas follow from d(AB) = dA·B + A·dB and the inner product in §2. NumPy defines the forward rank and batch rules. [NumPy matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)

| Operands | Output | Backward trap |
|---|---|---|
| (5,), (5,) | () | Restore a 1×1 upstream matrix |
| (5,), (2,5,4) | (2,4) | Restore the row axis inside the batch, then sum batch contributions to the vector |
| (2,3,4,5), (5,) | (2,3,4) | Right vector receives contributions from every batch |
| (2,1,3,5), (4,5,2) | (2,4,3,2) | Left and right undo different broadcasts |
| (2,3,0), (0,7) | (2,3,7) | Forward zeros, two empty input adjoints of different shapes |
| (1,3,5), (0,5,2) | (0,3,2) | Left gradient is nonempty and zero |

In the asymmetric batch case let A have indices [b,0,m,k], B have [t,k,n], and G have [b,t,m,n]. Fixing one A entry leaves t and n free, giving dA[b,0,m,k] = Σₜₙ G[b,t,m,n] B[t,k,n]. Fixing one B entry leaves b and m free, giving dB[t,k,n] = Σᵦₘ A[b,0,m,k] G[b,t,m,n]. These component equations provide an oracle independent of the matrix-transpose and shape-reduction implementation.

## 9. Shared nodes and gradient accumulation

Take scalar x=3, a=x×x, L=a×a+a. The contribution into a is 9+9+1=19. The two slots feeding x contribute 57 each, hence dL/dx=114. A set of parents gives the wrong multiplicity. Running a's VJP when its first consumer arrives gives an incomplete cotangent. This example exercises both errors in four lines of user code.

After `L.backward(retain_graph=True)` the leaf gradient is 114. A second `L.backward()` brings it to 228 and consumes the graph. A third call raises and leaves 228 intact. For two roots sharing a nonleaf a, consuming the first also consumes a. Retain the first graph, add the objectives before backward, or recompute the shared forward. Two graphs sharing only a leaf can both be consumed independently before that parameter changes. For a concrete failure, build `a=p*p`, `u=a+1` and `v=a*2`. Consuming u releases a. A subsequent backward from v must fail even though v still has its own record. In a separate run, retain u, step p, then differentiate v. The version on a's edge to p now differs and the engine must reject that pass with the existing gradient intact.

Across unequal microbatches, accumulate `sum_loss_i / total_count` from each fresh graph before one optimizer step. Equivalently weight each microbatch mean by its count divided by the global count. Count the actual loss elements or labeled examples according to the loss. Equal weighting of means for a batch of 32 and a batch of 3 changes the objective.

## 10. Graph memory management and checkpoints

An output owns its parents transitively while live. Saved state holds references to immutable arrays or small metadata. Save a mask for ReLU, shapes for addition, and the opposite operand for a requested matmul gradient. Record no operation inside `no_grad()` or when all operands are constant. Results are untracked in both cases, including views. The user can discard a stale retained graph by dropping its root references. The recording flag is context-local and restores its prior value on exit. Parameter updates and loads replace arrays internally and invalidate affected live graphs through version checks. A detached view keeps its snapshot. Limit v0.1 to one training writer per model.

This design pays for reachable tensor values until the reverse pass commits, including some values whose VJP only needs a shape. Popping temporary adjoints saves space on long chains. Batched matmul can still materialize a large broadcast-shaped gradient before reduction. Prefer measuring that case to complicating the first kernel with chunking. User references to output values legitimately keep those values alive. Store scalar metrics via `item()` and keep only one batch graph at a time.

**Checkpoint boundary.** Support inference weights and exact training resume at an epoch boundary after `zero_grad()`. A checkpoint is one versioned NPZ with numeric arrays and a UTF-8 JSON manifest stored as bytes. Use `allow_pickle=False`. Include canonical parameter names, shapes, dtypes and alias map. For resume include optimizer type, membership by canonical name, hyperparameters, moments/velocity and per-parameter steps, next epoch, data fingerprint, split/configuration identifiers, and the state of each named NumPy generator used after resume. Checkpoints omit live graphs and transient gradients. Require a training run state with the next epoch and RNG states when saving optimizer state. Reject a training save with pending gradients. The caller establishes the epoch boundary since a checkpoint writer cannot infer the iterator position.

Load into a newly constructed or compatible existing model. Validate the full schema, all names, alias relationships, dtypes, shapes, state keys, counters and optimizer membership before swapping any arrays. A failed load leaves the destination intact. A successful load resets gradients and increments parameter versions even if the restored bytes match. Write a temporary file in the destination directory, flush and fsync it, then atomically replace the path. Logical parameter names survive a restart where Python object IDs change. Test a truncated file, incompatible architecture, tied weights and resumed shuffle order.

### Phase 6 file and rendering contracts

The v1 checkpoint has a stored (uncompressed) ZIP container of numeric NPY arrays and a rank-one uint8 member `manifest.npy` containing strict UTF-8 JSON. Parameters and buffers use generated array identifiers, so model names are never filesystem paths. The manifest records the canonical parameter names, shapes, native dtypes, module class labels and ordered named edges to canonical module or parameter identities. Shared module connections describe every descendant alias without expanding exponentially many paths. A class label is compared as text. Custom module code, constructor arguments and other unregistered application state must already be compatible.

An inference checkpoint returns None when loaded. A training file contains the optimizer class, matching hyperparameters, the canonical membership set, explicit state presence for each member, momentum or Adam buffers, and positive 63-bit Adam counters. Each present array must have its declared shape and dtype and contain finite numbers. Adam second moments must be nonnegative. Optimizer membership can cover a subset of the model. A training save requires cleared gradients across the entire model. A load without an optimizer can read a training file for inference and still validates its training data. Passing an optimizer to a weights-only file raises.

Training run state uses `next_epoch` (a nonnegative integer), nonempty string identifiers `data_fingerprint`, `split_id`, `config_id`, and `rng_states` (mapping of stream names to NumPy bit-generator state dictionaries). PCG64, PCG64DXSM, Philox, SFC64 and MT19937 are supported. Generator tags, array lengths, unsigned word ranges, buffered-draw flags and positions are checked. A loaded state is a fresh dictionary, with native NumPy arrays where the generator uses arrays. The caller checks dataset/configuration identity, restores each named generator and resumes at the recorded epoch. Weights, optimizer state and return data are staged before commit. Identity and version validation keep old graphs stale after success and usable after rejection.

The reader bounds the file to 256 MiB, 4,096 members, a 1 MiB ZIP directory, 1 MiB of manifest bytes and 4 KiB per NPY header. It rejects compressed or encrypted members, unexpected or duplicate names, unsupported schemas, duplicate JSON keys, object dtypes, and inconsistent declared array lengths before loading numeric arrays. Pickle is disabled when saving and loading. No ZIP member is extracted to disk. The atomic writer fsyncs a temporary file in the target directory and replaces the destination. Concurrent writers require external coordination. Power-loss persistence of the directory entry depends on the filesystem. CRC detects accidental corruption. Establish authenticity through a trusted independent digest or signature. The limits bound accepted file data; the Python, ZIP, JSON and NumPy parsers still consume memory and CPU. Isolate untrusted uploads and enforce process limits at an application boundary.

Graph SVG uses first-visit postorder IDs, a longest-path layered layout and ordered, individually labeled operand edges. Nodes show kind, shape, dtype and scalar values; leaves with gradients show a preview of at most three elements. The output has an explicit label and a heavier border. Detached and untracked results render as single nodes. Stale and released reachable histories raise. Traversal is iterative with O(V+E) work and storage in addition to the output text. Wide or deep drawings may exceed the practical viewport or memory of an SVG viewer. Render a smaller live intermediate when inspecting such a model.

## 11. Numerical stability

**Multiclass cross-entropy.** Accept finite logits of shape `(..., C)` with C≥1 and integer labels of exact shape `(...,)` in [0,C). A single class vector takes a scalar label. For each row, compute s = z − max(z), D = Σ exp(s), and **loss = log(D) − s[target]**. The shift cancels algebraically and at least one exponential is one. In backward take an owned working copy of p = exp(s)/D, apply the target correction in each row, and multiply by the upstream weight per row. For mean divide by the number of labels. Save one probability array and a private copy of the label indices for a recorded call. Retained backward must leave the saved p untouched. Index subtraction avoids materializing a one-hot tensor.

Phase 3 computes log(D) as log1p of the sum of exponentials excluding one maximum. For the target logit gradient it uses the negative sum of the other probabilities. These forms retain small correct-class losses and gradients when the target probability rounds to one.

A concrete counterexample on the target venv used three identical logits of 10²⁰. Computing `(max + log(D)) - z[target]` gave 0.0 in float32 and float64. Staying in shifted coordinates gave 1.0986123085 and 1.0986122887 respectively, as expected for log(3). Require this case, ±1000 logits, equal maxima, C=1, and translation invariance for representable shifts. For zero labels return an empty unreduced loss or zero sum. Mean raises. Probabilities can legitimately underflow to zero in the tails.

For float32 cross-entropy, convert logits to float64 **before** subtracting the row maximum. Compute exponentials, denominator, shifted target difference and per-row losses in float64. Apply the requested reduction in float64 and cast once at the public result. Keep the saved probabilities and seed scaling wide through backward, casting the final logit gradient once. A representable mean can result from an individual loss too large for float32.

The following regression uses the reviewer's exact inputs. The mean must be finite and equal to float32(3e38) after rounding. The unreduced first row and the sum must overflow to positive infinity on conversion to float32. Use these expectations in framework tests even if a reference library's float32 path also overflows early. The executable NumPy examples in this section establish expected values for the future loss suite.

```pycon
>>> import numpy as np
>>> logits = np.array([[-3e38, 3e38], [0.0, 0.0]], dtype=np.float32)
>>> labels = np.array([0, 0])
>>> wide = logits.astype(np.float64)
>>> shifted = wide - wide.max(axis=-1, keepdims=True)
>>> losses = np.log(np.exp(shifted).sum(axis=-1)) - shifted[np.arange(2), labels]
>>> assert np.float32(losses.mean()) == np.float32(3e38)
>>> with np.errstate(over="ignore"):
...     assert np.isposinf(losses.astype(np.float32)[0])
...     assert np.isposinf(np.float32(losses.sum()))
>>>

```

**Multiplication and division VJPs.** For a float32 input that supplied multiple output coordinates by broadcasting, evaluate each local product (g×b or g×a) or numerator quotient (g/b) in float64. Sum back to the input shape in float64, then cast once to the leaf or intermediate's dtype. Opposite contributions of magnitude 4×10³⁸ can sum to exactly zero. Converting either contribution to float32 first loses that cancellation. An unreduced product or numerator quotient has only one elementary operation, so it can run directly in the operand dtype.

For the float32 denominator derivative, start from the immutable forward operands a and b. Compute −((g×a)/b)/b in float64, reusing one private work array through the divisions and sign change. Apply any broadcast reduction before the final cast. With a≈10⁻³⁸, b≈10¹⁰ and g≈10³⁸, the stored float32 quotient is zero and the denominator gradient is approximately −10⁻²⁰. This rule retains the information needed for that gradient even when the public quotient rounds to zero or infinity.

Widening here covers local arithmetic on finite float32 operands and a nonzero divisor. The final gradient still has the operand dtype and can overflow on cast. Float64 operations retain ordinary float64 range and rounding, and sums remain subject to cancellation and rounding error. Contributions from separate graph paths and separate backward calls accumulate in the declared dtype.

**Known Phase 3 cross-entropy limit.** With extreme float64 logits a saved class probability may underflow to zero before a very large upstream seed is applied. Its seeded gradient can consequently be zero even when the mathematical product is representable.

**Matrix products.** Forward uses NumPy matmul in the declared dtype. Each requested backward contraction casts the original opposite operand and the reshaped seed to float64 before multiplication. Reduce the batch axes in float64 before the final cast. A single contraction can overflow internally even without broadcasting. Two batch contributions can individually exceed float32 range and cancel, or can individually round to zero and sum to one float32 subnormal. NumPy broadcasts the input views implicitly. The general path reduces a raw batch-shaped adjoint before processing the next slot. Phase 7 packs large float32 products whose two operands vary on disjoint batch axes. Group the upstream tensor into rows (left batch coordinates and matrix row) and columns (right coordinates and matrix column). Each requested adjoint becomes one float64 GEMM, followed by restoring the original layout and casting the result. This changes the order of floating-point summation. The optimization activates when an otherwise required raw float64 adjoint reaches 8 MiB; shared batch axes, vectors, empty shapes and float64 inputs use the general path.

**Nonlinearities.** Sigmoid forward uses q = exp(−|x|) and selects 1/(1+q) for x≥0 and q/(1+q) otherwise. Both expressions are safe to evaluate. NumPy supplies exp, log, maximum and tanh forward semantics. For sigmoid backward use t = exp(−|x|/2) and r = t/(1+t²). For tanh use t = exp(−|x|) and r = 2t/(1+t²). In each case (g×r)×r applies the seed before the last product, in float64. Exp backward uses four factors of exp(x/4) multiplied into the seed in float64. Finite x with a zero seed gives zero. These VJPs use the original input even when the public forward value has saturated or overflowed. Log evaluates g/x under NumPy rules, with the derivative defined for x>0. ReLU forwards NaNs via maximum and uses the mask x>0 for its VJP. Nonfinite inputs or seeds can propagate infinities or NaNs. The last dtype cast can overflow or underflow.

**Squared error and reductions.** For MSE, compute residuals, squares and reduction in float64 for float32 inputs, then cast the public result to input dtype. This prevents an individual float32 square from overflowing before a representable batch mean is taken. The prediction VJP is 2×residual times the upstream seed, divided by the element count for mean. The target contribution has opposite sign. Apply the same empty reduction rules as sum and mean. Widen float32 sum/mean accumulators to float64 before casting the reduced result back, including sums for unbroadcasting and loss reductions. Keep ordinary matmul, parameter and gradient buffers in their declared dtype. For float32 MSE backward, widen both operands **before subtraction**. Keep the residual, upstream cotangent, factor of two, and reduction scaling in float64. Cast each final operand gradient to its declared dtype after applying the mean divisor. A final result outside float32 range follows IEEE overflow.

For the MSE regression below the mean and both mean-scaled gradients fit in float32. Evaluating the unscaled seeded gradient in float32 first would overflow.

```pycon
>>> prediction = np.array([1e19, 0], dtype=np.float32)
>>> target = np.zeros_like(prediction)
>>> seed = np.float32(2e19)
>>> residual = prediction.astype(np.float64) - target.astype(np.float64)
>>> assert np.float32(np.mean(residual**2)) == np.float32(5e37)
>>> scaled = 2 * residual * np.float64(seed) / residual.size
>>> np.testing.assert_array_equal(scaled.astype(np.float32), np.array([2e38, 0], np.float32))
>>> np.testing.assert_array_equal((-scaled).astype(np.float32), np.array([-2e38, 0], np.float32))
>>>

```

A finite dtype cannot represent every valid mathematical result. For ordinary arithmetic use NumPy IEEE behavior for exceptional values and document the positive-domain contract for differentiable log. Do not silently clip or replace values in a VJP. The training and verification harnesses check for nonfinite loss, gradients, moments and parameters, report the first failing operation/step when diagnosing, and stop that run. Extreme-value tests distinguish representable outputs, out-of-domain inputs and unavoidable overflow. A debug rerun can use local `np.errstate` to turn unexpected overflow, divide and invalid events into exceptions.

## 12. Repository structure

Use the initialized root-level package directory and package discovery restricted to `gradient`. Installing and testing a wheel from outside the checkout catches accidental imports from the working tree. The following paths belong to the implementation plan. Run core and reference jobs on pushes and pull requests. Keep laptop timing out of hosted CI since runner hardware can change.

```text
pyproject.toml                  wheel metadata, build backend, pytest configuration
README.md, LICENSE              install, example, measured scope, attribution and license
gradient/
  __init__.py                   public entry points
  tensor.py                     Tensor, Parameter, operator methods and result construction
  autograd.py                   node records, context flag, traversal, accumulation
  _ops.py                       array-level forward and backward rules, shape helpers
  nn/
    __init__.py                 public layers and Parameter re-export
    modules.py                  registration, Linear, ReLU, Sequential and initialization
    functional.py               losses and public NN compositions
  optim.py                      SGD with momentum, Adam and AdamW
  data.py                       seeded batch iterator
  checkpoint.py                 manifest, numeric arrays and validation
  graph.py                      live graph to standalone SVG
  testing.py                    finite differences using the public Tensor API
tests/
  core/                         kernel, engine, training and state tests
  reference/                    independent PyTorch expressions and differential tests
benchmarks/                     fresh-process CPU and RSS measurements
experiments/                    data preparation, fixed splits, two training configs
examples/                       minimal training loop and graph export
docs/                           architecture and measured release report
.github/workflows/              installed-wheel core and CPU reference jobs
```

Use PEP 517/621 metadata, import name `gradient`, and a locally installable wheel. A registry name and upload can be settled separately. Pin exact versions for the qualified environment and record the resolved build backend and reference dependencies. Initially advertise the Python/NumPy configuration actually qualified. Keep datasets and generated run files outside the wheel. Commit small machine-readable release results or attach them with the report so claims can be traced to a run.

## 13. Module dependency graph

Arrows mean “imports or calls.” Public re-exports are omitted.

```text
experiments / examples → data, nn, optim, checkpoint, graph
checkpoint             → nn.modules, optim
nn.modules             → tensor
nn.functional          → tensor, autograd, NumPy
optim                  → tensor.Parameter
testing                → tensor
graph                  → tensor, autograd
tensor                 → _ops, autograd
_ops, data             → NumPy, standard library
autograd               → NumPy, standard library
tests/reference        → installed gradient, torch
```

Autograd accesses the few internal tensor fields its traversal needs. It uses postponed annotations or type-checking-only imports for Tensor. Array kernels take arrays and metadata and return local derivatives. They never import the Tensor wrapper. The functional loss wrapper can attach a record through the same internal constructor as arithmetic. Core CI checks the runtime import boundary and runs with no external autodiff package installed.

A future normalization layer can compose mean, products and bias, adding a checked inverse-square-root primitive if needed. A future Conv2D can supply one array kernel and one ordered VJP. Overlapping window gradients must scatter-add. Pooling will need an explicit tie convention and saved indices. Stateful running statistics would add named buffers and train/eval modes to Module and the checkpoint schema. These are local extensions. Multiple-output primitives, higher derivatives or device backends would change engine contracts and require a new review.

## 14. Testing methodology

| Suite | Required cases and observable result |
|---|---|
| Forward and input contracts | Match NumPy shapes, values and dtypes for supported inputs. Exercise both dtypes, rank 0 through 6, empty dimensions, mixed tensor dtypes, invalid permutations/axes/shapes/seeds, constant-only graphs and nested no_grad with exceptions. |
| Shape adjoints | Exercise every shape in §8, left/right constants, singleton batch axes, transposes before matmul, Fortran/reversed arrays at kernel boundaries, zero-stride broadcast adjoints, multi-axis negative/unsorted reductions with both keepdims settings, and non-contiguous reshape followed by reduction. Assert exact gradient shapes before comparing numbers. |
| Graph semantics | x×x, diamond fan-out, shared parameter at two depths, independent losses sharing a leaf, overlapping roots, retained calls with distinct seeds, consumed and stale errors with unchanged grads, detach, constant labels altered by the caller, and a chain of 10,000 small ops. |
| Optimizers and state | Hand-work two scalar steps, compare several steps to a reference with nonconstant gradients, check sign, bias correction and ε placement, zero vs None, tied parameters, invalid hyperparameters, strict load and resumed training. Verify scratch arrays never alias persistent grads. |
| Integration | Fit a tiny separable batch, compare full-batch vs uneven microbatch gradients, parse a graph SVG and count both repeated slots, compare predictions before/after weight load, compare continuous and resumed training including optimizer state and next shuffled indices. |
| Ownership and lifetime | Mutate original arrays and exports, including labels and returned state_dict arrays. Old forward values must hold. Weak-reference an intermediate, consume the graph, drop user refs and collect. It must become collectible even with a live root. Check retained and no_grad cases separately. |

Use pytest parameterization and seeded NumPy generators for randomized shape cases. Include fixed witnesses alongside random cases. A failure records the seed, shapes, strides, dtype and axes. Treat NaNs as failures on the finite suite. Test errors and empty results explicitly so vacuous elementwise comparisons cannot pass a broken shape contract.

## 15. Independent numerical correctness verification

Project-owned implementation tests (including differential tests) live in this repository. Reviewer-owned acceptance tests are maintained independently and run against the submitted wheel. Record both results separately with the wheel hash. An implementation failure calls for diagnosis and an implementation fix. Changing an expectation requires a demonstrated specification or oracle error and independent review. Preserve the original failing case and rationale. Never relax a tolerance, skip a case or change an expected result to pass a failing implementation.

Use three distinct routes. A second implementation of the same backward formula would still share its algebraic mistakes.

1. **Closed forms and identities.** Hand-compute the 114 example, empty bias adjoint, tiny nonsymmetric matrix gradients and optimizer updates. Check that each class row's logit gradient sums to zero, a permutation followed by its inverse preserves a cotangent, and broadcasting obeys the inner-product identity. These detect mistaken reference adapters and axis permutations.
2. **Finite differences of the forward only.** For each coordinate of small float64 inputs perturb by h = ε_machine^(1/3) × max(1,|xᵢ|). Rebuild fresh tensors for each evaluation. Compute [φ(x+h eᵢ)−φ(x−h eᵢ)]/(2h), with φ=⟨seed,f(x)⟩. The unperturbed analytic pass uses the same seed. For larger smooth compositions use several independent unit directions and compare directional slopes to ⟨grad,d⟩. Use nonuniform seeds for array outputs. Avoid ReLU kinks and domain boundaries, and test the chosen derivative at zero by contract. Empty inputs need shape and analytic checks. [PyTorch gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)
3. **Independent PyTorch CPU oracle.** Construct separate leaves from identical serialized or copied NumPy arrays. Recreate expressions with native torch operators and autograd, supply identical upstream tensors, then compare forward and **every tracked input and parameter gradient**. For class-last cross-entropy reshape to rows × classes and flatten labels. Handle no-reduction output shape explicitly. For Linear copy (O,I) weights directly. For reversed NumPy arrays copy values into compatible storage, and separately exercise transposed tensor views on each engine. Use CPU float64 for qualification and float32 for training-shaped fixtures. Optimizer comparisons use identical initial state, gradients, momentum, epsilon, weight decay, and non-fused single-tensor torch updates. Include a whole MLP loss, all its gradients and several consecutive parameter updates. [PyTorch backward](https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html) · [PyTorch cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

For small well-conditioned fixtures predeclare elementwise acceptance as |actual−ref| ≤ atol + rtol×|ref|, with exact shape and dtype first. Use (atol,rtol) = (1e−8,1e−5) for smooth float64 finite differences, (1e−10,1e−8) for float64 oracle comparisons, and (2e−5,2e−4) for float32 oracle comparisons. Near zero the absolute term dominates. Diagnose an ill-conditioned fixture by sweeping h and checking independent calculations. Any operation-specific exception needs a written error analysis and a regression case.

**Phase 0 evidence.** On NumPy 2.5.5, a scratch float64 probe with RNG seed 3500 compared each side of the matmul adjoint identity separately for 11 vector, matrix, batched and empty shape pairs, using reversed operand strides. All 22 operand checks passed at atol=rtol=1e−12. Six broadcast inner-product checks also passed, including scalar and 1→0 extent cases. A separate check reset the same seed, drew standard-normal A, B and G in that order for the asymmetric batch case, and evaluated the two component equations in §8 against coordinatewise central differences of Σ((A@B)×G). All 70 coordinates passed the declared finite-difference tolerance. The maximum absolute error was 3.22×10⁻¹⁰. The cancellation example in §11 was measured in the same venv. These results exercise the proposed mathematics. Implementation parity with PyTorch still requires the independent job.

## 16. CPU benchmark and training experiment methodology

**Timing.** Record commit, dirty state, full command, OS/kernel, CPU model, RAM, power mode, Python/NumPy/torch versions, NumPy BLAS configuration, torch build and thread counts, dtype, seed, strides and shapes. On the Ryzen 5 3500U use AC power and the same governor for paired runs. Start each backend in its own fresh process. Set BLAS/OpenMP thread limits **before importing numerical libraries**, verify effective runtime configuration and set torch intra-op/inter-op threads to one. Use single-thread as the published baseline. Label other thread settings separately.

| Workload | Configurations and comparison |
|---|---|
| Broadcast and reduction | `(32,64)+(64,)`, `(2,1,32,64)*(1,8,1,64)` then reduce. Include a small repeated-op chain to expose per-node Python cost. |
| Matmul | `(64,64)@(64,64)`, `(256,256)@(256,256)`, and the broadcast-batch case in §8. Include contiguous and transposed operands. |
| MLP step | 64→64→10, batch sizes 1, 32, 128. Report inference, tracked forward, backward on a fresh forward, and the whole zero-grad/forward/loss/backward/Adam step separately. |
| Memory and lifetime | Same MLP, fixed batch and seed. Compare fresh-process high-water RSS for inference, one training step and 1,000 steps. Separately track persistent parameter, gradient and optimizer array bytes and live graph records after cleanup. |

Compare GRADIENT inference to raw NumPy for equivalent forward work and to torch in no-grad mode. Compare tracked workloads to CPU torch autograd. Generate inputs, convert arrays and construct models outside kernel timers. For backward-only timing construct a fresh graph outside each timed interval. Preallocate neither optimizer's update results artificially. For full-step timing perform the same updates on both sides, start from identical states, and validate outputs outside the timed run. Clearly label training throughput in examples/s and wall time per step. Each sample uses `perf_counter_ns`. Start with 5 warmups, then 20 timed samples in each of 5 fresh processes. Batch tiny calls to exceed timer noise and record the loop count. Report median and IQR of per-process medians, all individual timings and process order. Alternate backend order across replicates.

Measure Linux peak RSS via `resource.getrusage(RUSAGE_SELF).ru_maxrss` in KiB. Report absolute peak and an import/input-only process baseline for each backend. The difference between two process peaks is an estimate. A process retains its high-water mark after it frees a graph. Check weak references/live-record counts and sample current RSS from Linux procfs during the steady-state loop. Count each shared array allocation once when reporting known persistent bytes. Include native allocation overhead in process RSS. Timing and memory runs are separate. Performance reports describe the observed workload and hardware. There is no release speedup requirement. [Python resource accounting](https://docs.python.org/3/library/resource.html)

**Real training.** Use the UCI Optical Recognition of Handwritten Digits processed files. Each example has 64 feature counts in [0,16]. The official test split has different writers from the training set. Download once with the standard library, cache by SHA-256, and record the source, file hashes and attribution. Use `optdigits.tra` for fitting and validation, and `optdigits.tes` only for final evaluation. Fixed feature scaling x/16 needs no estimated dataset statistics. A seeded stratified 10% validation split of the training rows supports diagnosis. Record the actual indices. [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

Train (A) a 64→10 linear classifier and (B) a 64→64→10 ReLU MLP with cross-entropy. Use float32 with seed 3500 and independent generator streams for split, initialization and batch order. Use batches of 64 and Adam at 0.001 for 30 epochs without augmentation. Use He initialization for the hidden layer and Xavier for output layers. Log sample-weighted train/validation loss, accuracy, wall time and peak RSS. Use the predeclared final epoch for reporting, evaluate the official test set once per fixed configuration, and report the majority-class baseline from training labels. Record every run, configuration, failures and changed protocol. A test result may describe generalization but must never select a training configuration.

## 17. Seven-day implementation roadmap

| Day | Work in dependency order | Exit evidence |
|---|---|---|
| 1 | Review §18 design witnesses, qualify build and CPU reference environments, package a minimal real Tensor, set up installed-wheel CI, acquire and hash digit files. | Clean wheel import outside checkout, local dtype/ownership tests and torch CPU backward smoke run. Resolve reference availability while there is time to change environments. |
| 2 | Implement records, iterative backward, sum-to-shape, elementary arithmetic and reductions. Add gradcheck alongside the primitives. | Shared-node 114/228 example, empty broadcast, uneven axes, nested no_grad and stale/released failures pass. First torch differential tests execute. |
| 3 | Add general matmul, reshape, permute, activations and losses. Run the complete shape matrix and lifetime tests. | Both VJPs pass all rank cases, strided and empty fixtures. Extreme logits and retained loss backward pass. |
| 4 | Implement registered modules, initialization, batches and all optimizer variants. Start the real-data linear baseline. | Tiny-batch fit, uneven accumulation, multi-step optimizer and whole-MLP reference comparisons pass. |
| 5 | Implement versioned checkpoints and graph SVG. Run both fixed training configurations and exercise interrupted/resumed training. | Strict round-trip, SVG with shared edges, comparable continuous and resumed runs, complete training logs. |
| 6 | Run fresh-process CPU and memory benchmarks on the target laptop. Investigate numerical, speed and memory anomalies. | Raw paired samples, environment metadata, leak checks and explanations for any mismatches. |
| 7 | Reserve for defects, independent review of evidence, clean-install reproduction, release report and licensing. | Each mandatory release gate has an artifact tied to the same candidate commit. Publish only measurements actually obtained. |

A single engineer can begin the reference tests when the first operators land. Leaving them to day 7 risks validating a week of work against its own assumptions. If PyTorch fails to resolve in the primary environment, use a separate compatible CPU interpreter to generate versioned numeric fixtures from a committed reference script. CI must regenerate and compare them as a required job. If a mandatory gate misses day 7, report the candidate as incomplete and identify the failing gate.

## 18. Explicit acceptance criteria

**Before implementation**, an independent reviewer should be able to derive the gradients for the asymmetric batch matmul in §8, walk both backward calls in §9, explain why a stale or partially released graph cannot modify a leaf, and reproduce the equal-logit counterexample. Record disagreements against the relevant contract and settle them before relying on that contract. The independent reviewer reported 91/100 and conditional approval for Phase 1, reproducing the matmul identities, the 70-coordinate asymmetric case and the equal-logit experiment. The numerical revisions in §11 and an actual Python 3.14 CPU reference smoke run are conditions of implementation. Phase 1 subsequently passed independent review at 95/100, including 38 reviewer-owned acceptance tests. The reviewer used Python 3.13.5 and NumPy 2.3.5 with version restrictions bypassed. The qualified target remains Python 3.14.10 and NumPy 2.5.5. Corrected Phase 2 wheel 0.1.0a3 subsequently passed independent acceptance, including 27 numerical stress probes. Phase 3 is submitted separately.

**For v0.1**, use the following pass/fail evidence. Thresholds describe proposed acceptance conditions.

| Gate | Evidence required to pass |
|---|---|
| Install and CI | Build a wheel from a clean checkout on Python 3.14, install it in a fresh environment, run an example and the core pytest suite from outside the checkout. Runtime imports need only NumPy and the standard library. Required core and reference CI jobs pass on the candidate commit. The reference job fails on a missing oracle or zero collected comparisons. |
| Tensor and reverse mode | All core cases in §14 pass for the specified dtypes, with exact shapes and dtype preservation. Every differentiable primitive has a forward oracle, a VJP check and its applicable edge-case fixtures. No unexpected NaNs or tolerated xfails on mandatory behavior. |
| Independent correctness | All smooth small-shape gradchecks and declared torch fixtures pass §15 tolerances. Compare all differentiable operands, a full MLP, and multi-step trajectories for SGD, heavy-ball Momentum, Adam and AdamW. Archive versions and the test log. |
| Training semantics | Tied parameters update once. Full batch and uneven microbatches agree within the dtype tolerance. A deterministic float64 toy fit decreases loss and classifies its separable training examples correctly. |
| Checkpoints and visualization | Weight-only round trip preserves logits. On a fixed single-threaded software stack, split a three-epoch run after epoch one. Resumed final weights, optimizer arrays/counters, next batch order and recorded losses match uninterrupted execution exactly. Invalid loads preserve pre-load state. A generated SVG opens standalone and shows both slots for x×x. |
| Real experiments | Both registered digit runs finish with finite losses, reduced train loss from initial evaluation, and held-out validation accuracy above the measured majority predictor. Report official test accuracy and loss for both, including disappointing outcomes. Archive hashes, config, split, seeds and epoch metrics. |
| Performance and memory | Complete §16 CPU and RSS tables on the stated laptop with raw samples, settings and code revision. Proposed resource ceiling for each default GRADIENT MLP workload is 1 GiB peak RSS. Every consumed graph in the lifetime workload releases its records once user refs are dropped. Persistent bytes at fixed shape stop growing after optimizer state initialization. Investigate any continuing RSS growth across the 1,000 steps. |
| Reproduction and attribution | A reviewer can install the candidate, repeat the tests, train both models and regenerate the tables from documented commands. Include an open-source license chosen by the maintainer, dataset terms, dependency versions, and credit the works described in §20. |

## 19. Critical review and failure modes

| Choice or plausible alternative | Reason for the decision | How it can fail and how to detect it |
|---|---|---|
| Tensor-level eager DAG vs a scalar engine or a global tape | One NumPy operation can handle a full tensor. Output-owned records naturally isolate disjoint forwards and allow Python control flow. | Holding loss tensors in a list retains output storage and, before backward, entire histories. Log scalars and test collection with a live root. |
| Ordered edges and per-call cotangents vs writing every intermediate's .grad | Reverse topological scheduling sums all consumers once. Per-call scratch makes retained passes independent. | Deduplicating edges or mutating an aliased seed doubles or loses a contribution. Check x×x, diamonds, two seeds and the caller's unchanged upstream array. |
| Commit leaf updates at the end vs stream immediately into persistent buffers | A bad seed, consumed sibling, stale parameter or failing VJP leaves accumulated training gradients usable. | Staging both old and new leaf buffers costs memory proportional to trainable parameters. Benchmark the full step with existing gradients as well as fresh gradients. |
| Retain on request vs permanently reusable graphs | One minibatch can release its parent links as soon as backward succeeds. | Two losses can share an intermediate. Preflight the complete reachable DAG and document retention/recomputation. A version check catches a step between retained passes. |
| Immutable forward arrays and parameter replacement vs general in-place Tensor updates | An old view continues to describe its original forward. Local version checks avoid a graph-wide alias tracker. | Returning a writable alias, capturing mutable labels, or replacing a Parameter object on load can silently corrupt gradients or optimizer references. Test all three boundaries. |
| NumPy matmul promotion vs hand-coded rank branches | One matrix VJP covers both vectors and arbitrary batch ranks. There are fewer formulas to verify. | Using .T, a blanket squeeze, or summing the wrong leading axis can pass square-matrix tests. Use non-square, strided, singleton and empty batch fixtures with distinct seeds. |
| Fused cross-entropy vs composing softmax then log | The shifted target subtraction handles large common offsets. One VJP avoids backpropagating through exp/log of a probability rounded to zero. | Mutating cached probabilities breaks retained backward. Test repeat calls, wrong confident predictions, equal large logits and target-index bounds. |
| Separate torch oracle and small finite differences vs either alone | Finite differences exercise the actual forward without sharing the VJP. Torch can check larger models and stateful updates efficiently. | Both can miss a wrong scalarization or transposed adapter. Use closed forms, exact shape checks and nonuniform seeds. CI must execute the oracle. |
| Whole-process RSS vs Python allocation tracing alone | BLAS buffers, NumPy arrays and runtime overhead consume real laptop RAM. | Import costs, allocator caching and thermal drift distort a single measurement. Use baseline processes, repeated timings, weak references and fixed power/thread settings. |

The largest remaining architectural cost is peak memory for broadcasted matmul gradients and full-graph value retention during backward. For a batch of B uses of a shared K×N weight, the raw weight VJP can occupy B×K×N elements even though its final shape is K×N. An optimization could contract batch contributions in chunks. Admit it only with a measured limiting shape, equivalent gradients on strided/empty inputs, and a before/after peak-RSS report. The default digit MLP uses a single two-dimensional batch GEMM and avoids this particular temporary.

## 20. Release priorities and attribution

| Priority | Scope |
|---|---|
| Mandatory engine | Dense tensors, dynamic graphs, reverse-mode VJPs, broadcasting, gradient accumulation and lifetime rules, general matmul, reductions, reshape and permutations. |
| Mandatory training | Modules, Linear and Sequential, activations, stable logit loss and regression loss, deterministic initialization, minibatches, SGD with and without momentum, Adam, AdamW, and model/training checkpoints. |
| Mandatory evidence | Graph visualization, gradcheck, independent torch comparisons, installed wheel, automated tests and CI, real linear and nonlinear training runs, CPU timing and memory measurements. |
| After the mandatory gates | Normalization, then Conv2D and MaxPooling if justified by a second workload. Each needs a forward oracle, VJP tests and memory measurements. A playground can consume saved metrics and exported graphs through public APIs. |
| Later architecture work | Higher-order derivatives, multi-output operators, accelerators, mixed precision, sparse tensors and compilation. Each requires contracts beyond this release. |

NumPy supplies the array semantics and kernels. PyTorch informs user-facing conventions and serves as the external numerical reference. Andrej Karpathy's micrograd demonstrates how an eager scalar graph makes the chain rule inspectable. MiniTorch develops those ideas across tensor operations, modules and backpropagation. GRADIENT's review evidence should show how its own tensor VJPs, ownership rules and state transitions work. Credit the original Adam and AdamW authors alongside the optimizer equations, and the dataset creators alongside the experiment. [NumPy](https://numpy.org/doc/stable/) · [PyTorch autograd](https://docs.pytorch.org/docs/stable/autograd.html) · [micrograd](https://github.com/karpathy/micrograd) · [MiniTorch](https://minitorch.github.io/)
