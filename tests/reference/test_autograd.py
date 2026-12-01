"""Differential tests using native CPU PyTorch operators and autograd."""

import operator

import numpy as np
import pytest
import torch

from gradient import Tensor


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
