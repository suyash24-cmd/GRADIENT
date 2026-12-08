"""Differential tests using native CPU PyTorch operators and autograd."""

import operator

import numpy as np
import pytest
import torch

from gradient import Tensor
from gradient.nn import functional as F


def compare(actual, reference):
    actual = np.asarray(actual)
    expected = reference.detach().numpy()
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    atol, rtol = (1e-10, 1e-8) if actual.dtype == np.float64 else (2e-5, 2e-4)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def check(fn, arrays, *, oracle=None, tracked=None):
    tracked = (True,) * len(arrays) if tracked is None else tracked
    xs = [Tensor(a, requires_grad=flag) for a, flag in zip(arrays, tracked, strict=True)]
    refs = [torch.tensor(a.copy(), device="cpu", requires_grad=flag)
            for a, flag in zip(arrays, tracked, strict=True)]
    y = fn(*xs)
    reference = (oracle or fn)(*refs)
    compare(y.numpy(), reference)
    seed = np.random.default_rng(37).normal(size=y.shape).astype(y.dtype)
    y.backward(seed)
    reference.backward(torch.from_numpy(seed.copy()))
    for leaf, other, flag in zip(xs, refs, tracked, strict=True):
        if flag:
            compare(leaf.grad, other.grad)
        else:
            assert leaf.grad is None and other.grad is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shapes", [((2, 1, 3), (1, 4, 1)), ((), (2, 3)), ((), ()),
                                    ((1, 3), (0, 3)), ((1, 2, 1, 3, 1), (4, 1, 2))])
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_binary_vjps(dtype, shapes, op):
    rng = np.random.default_rng(603)
    a = rng.normal(size=shapes[0]).astype(dtype)
    b = rng.uniform(0.5, 2.0, size=shapes[1]).astype(dtype)
    check(op, [a, b])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("left_tracked", [True, False])
@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_one_tracked_operand(dtype, left_tracked, op):
    check(op, [np.array([[4], [-3]], dtype), np.array([1.5, -2., 0.75], dtype)],
          tracked=(left_tracked, not left_tracked))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fn", [operator.neg, lambda x: 2.5 + x, lambda x: 2.5 - x,
                                lambda x: 2.5 * x, lambda x: 2.5 / x])
def test_unary_and_reflected(dtype, fn):
    check(fn, [np.array([-2, 0.5, 3], dtype)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["sum", "mean"])
@pytest.mark.parametrize("axis", [None, (2, -3), -2, ()])
@pytest.mark.parametrize("keepdims", [True, False])
def test_reductions(dtype, method, axis, keepdims):
    rng = np.random.default_rng(103)
    values = rng.normal(size=(4, 3, 2)).astype(dtype).transpose(2, 0, 1)

    def oracle(x):
        # torch treats an empty dim tuple as a full reduction. GRADIENT uses identity.
        if axis == ():
            return x.clone()
        return getattr(torch, method)(x, dim=axis, keepdim=keepdims)

    check(lambda x: getattr(x, method)(axis=axis, keepdims=keepdims), [values], oracle=oracle)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_reductions(dtype):
    check(lambda x: x.sum(axis=0), [np.empty((0, 3), dtype)], oracle=lambda x: x.sum(dim=0))
    check(lambda x: x.mean(axis=1), [np.empty((0, 3), dtype)], oracle=lambda x: x.mean(dim=1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shared_composition_and_retained_seeds(dtype):
    x = Tensor(np.array([3, -0.5, 1], dtype), requires_grad=True)
    ref = torch.tensor(x.numpy(), requires_grad=True)
    a, b = x * x, ref * ref
    loss, oracle = a * a + a, b * b + b
    compare(loss.numpy(), oracle)
    for weights, retain in [([1, 0.5, -1], True), ([1, -2, 0.25], False)]:
        seed = np.array(weights, dtype)
        loss.backward(seed, retain_graph=retain)
        oracle.backward(torch.from_numpy(seed.copy()), retain_graph=retain)
        compare(x.grad, ref.grad)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shapes", [
    ((5,), (5,)), ((3, 5), (5,)), ((5,), (5, 4)), ((3, 5), (5, 4)),
    ((5,), (2, 5, 4)), ((2, 3, 4, 5), (5,)), ((2, 1, 3, 5), (4, 5, 2)),
    ((2, 3, 0), (0, 7)), ((1, 3, 5), (0, 5, 2)), ((1, 1, 2, 1), (1, 1, 3)),
    ((0,), (0,)),
])
def test_matmul(dtype, shapes):
    rng = np.random.default_rng(507)
    arrays = [rng.normal(size=s).astype(dtype) for s in shapes]
    check(operator.matmul, arrays)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tracked", [(True, False), (False, True), (True, True)])
def test_strided_matmul_and_transform_composition(dtype, tracked):
    rng = np.random.default_rng(32)
    def fn(a, b):
        return (a.permute((1, 0)) @ b.permute((-1, 0))).permute((1, 0)).reshape((6, 2))
    arrays = [rng.normal(size=s).astype(dtype) for s in [(5, 3), (4, 5)]]
    check(fn, arrays, tracked=tracked)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", ["exp", "log", "relu", "sigmoid", "tanh"])
@pytest.mark.parametrize("shape", [(), (2, 0, 4), (2, 3, 4)])
def test_activation_vjps(dtype, method, shape):
    values = np.random.default_rng(42).normal(size=shape).astype(dtype)
    if method == "log":
        values = np.asarray(np.abs(values) + 0.5, dtype=dtype)
    check(lambda x: getattr(x, method)(), [values])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("shape", [(4,), (2, 3, 5)])
def test_ce_vjps(dtype, reduction, shape):
    rng = np.random.default_rng(923)
    values = rng.normal(size=shape).astype(dtype)
    indices = rng.integers(shape[-1], size=shape[:-1])
    def oracle(x):
        out = torch.nn.functional.cross_entropy(x.reshape(-1, shape[-1]),
                                                torch.from_numpy(indices.reshape(-1)), reduction=reduction)
        return out.reshape(shape[:-1]) if reduction == "none" else out
    check(lambda x: F.cross_entropy(x, indices, reduction), [values], oracle=oracle)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
@pytest.mark.parametrize("tracked", [(True, False), (False, True), (True, True)])
def test_mse_vjps(dtype, reduction, tracked):
    rng = np.random.default_rng(593)
    arrays = [rng.normal(size=(2, 3, 4)).astype(dtype) for _ in tracked]
    check(lambda a, b: F.mse_loss(a, b, reduction), arrays, tracked=tracked,
          oracle=lambda a, b: torch.nn.functional.mse_loss(a, b, reduction=reduction))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("reduction", ["none", "sum"])
def test_empty_loss_vjps(dtype, reduction):
    arrays = [np.empty((0, 3), dtype)] * 2
    check(lambda a, b: F.mse_loss(a, b, reduction), arrays,
          oracle=lambda a, b: torch.nn.functional.mse_loss(a, b, reduction=reduction))
    labels = np.empty((0,), np.int64)
    check(lambda x: F.cross_entropy(x, labels, reduction), arrays[:1],
          oracle=lambda x: torch.nn.functional.cross_entropy(x, torch.from_numpy(labels), reduction=reduction))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shared_nonlinear_linear_prediction_loss(dtype):
    rng = np.random.default_rng(714)
    arrays = [rng.normal(size=s).astype(dtype) for s in [(3, 4), (4, 2), (2,)]]
    labels = np.array([1, 0, 1], np.int64)
    def scores(x, w, b):
        shared = x @ w + b
        return shared + shared.tanh()
    check(lambda x, w, b: F.cross_entropy(scores(x, w, b), labels), arrays,
          oracle=lambda x, w, b: torch.nn.functional.cross_entropy(scores(x, w, b), torch.from_numpy(labels)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("transform", [lambda x: x.permute((-1, 0, 1)), lambda x: x.reshape((4, -1))])
def test_individual_transform_vjps(dtype, transform):
    check(transform, [np.random.default_rng(83).normal(size=(2, 3, 4)).astype(dtype)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("leading", [(), (7,), (2, 3), (2, 0)])
def test_nested_mlp_and_shared_layer_against_torch(dtype, leading):
    from gradient import nn

    rng = np.random.default_rng(849)
    block = nn.Sequential(nn.Linear(5, 5, rng=rng, dtype=dtype, init="he"), nn.ReLU())
    model = nn.Sequential(nn.Linear(3, 5, rng=rng, dtype=dtype), nn.ReLU(), block, block,
                          nn.Linear(5, 4, rng=rng, dtype=dtype, bias=False))
    td = torch.float32 if dtype == np.float32 else torch.float64
    th_block = torch.nn.Sequential(torch.nn.Linear(5, 5, dtype=td), torch.nn.ReLU())
    oracle = torch.nn.Sequential(torch.nn.Linear(3, 5, dtype=td), torch.nn.ReLU(), th_block,
                                 th_block, torch.nn.Linear(5, 4, dtype=td, bias=False))
    named = dict(model.named_parameters())
    native = dict(oracle.named_parameters())
    assert named.keys() == native.keys()
    with torch.no_grad():
        for name, p in native.items():
            p.copy_(torch.from_numpy(named[name].numpy()))

    data = rng.normal(size=leading + (3,)).astype(dtype)
    labels = rng.integers(4, size=leading)
    g = rng.normal(size=leading).astype(dtype)
    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)
    logits, scores = model(x), oracle(tx)
    compare(logits.numpy(), scores)
    loss = F.cross_entropy(logits, labels, reduction="none")
    th_loss = torch.nn.functional.cross_entropy(scores.reshape(-1, 4),
                                                torch.from_numpy(labels.reshape(-1)), reduction="none").reshape(leading)
    compare(loss.numpy(), th_loss)
    loss.backward(g)
    th_loss.backward(torch.from_numpy(g))
    compare(x.grad, tx.grad)
    for name, p in named.items():
        compare(p.grad, native[name].grad)


def test_large_disjoint_batches_against_native_torch():
    # The raw right adjoint spans 8 MiB in float64, activating the public
    # float32 packing path without modifying the dispatch threshold.
    rng = np.random.default_rng(734)
    arrays = [rng.normal(scale=.2, size=s).astype(np.float32)
              for s in ((8, 1, 4, 64), (32, 64, 64))]
    check(operator.matmul, arrays)
