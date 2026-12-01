import operator

import numpy as np
import pytest

from gradient import Tensor, gradcheck


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
def test_coordinatewise_binary(op):
    rng = np.random.default_rng(2701)
    inputs = [rng.normal(size=(2, 1, 3)), rng.uniform(0.5, 2, (1, 4, 1))]
    before = [a.copy() for a in inputs]
    assert gradcheck(op, inputs, seed=rng.normal(size=(2, 4, 3)))
    for a, b in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)


@pytest.mark.parametrize("fn", [operator.neg, lambda x: 2 + x, lambda x: 2 - x,
                                lambda x: 2 * x, lambda x: 2 / x])
def test_coordinatewise_unary_and_reflected(fn):
    assert gradcheck(fn, [np.array([0.75, -1.5])], seed=np.array([0.5, -2.]))


@pytest.mark.parametrize("method", ["sum", "mean"])
def test_coordinatewise_reductions(method):
    rng = np.random.default_rng(883)
    a = rng.normal(size=(3, 2, 4)).transpose(2, 1, 0)
    assert gradcheck(lambda x: getattr(x, method)(axis=(-1, 0)), [a], seed=rng.normal(size=2))


def test_scalarized_shared_graph_and_unused_input():
    def objective(x, unused):
        a = x * x
        return (a * a + a).mean()
    assert gradcheck(objective, [np.array([1.25, -0.5, 2.0]), np.array(7.)])


def test_gradcheck_reports_bad_derivative():
    with pytest.raises(AssertionError, match=r"operand 0, index \(0,\).*analytic=.*numerical=.*error="):
        gradcheck(lambda x: (x + x.detach()).sum(), [np.array([2.])])


def test_gradcheck_validates_seed_precision_and_finiteness():
    with pytest.raises(TypeError, match="float64"):
        gradcheck(lambda x: x.sum(), [np.array([1], np.float32)])
    with pytest.raises(ValueError, match="seed"):
        gradcheck(operator.neg, [np.ones(2)])
    with pytest.raises(ValueError, match="finite"):
        gradcheck(operator.neg, [np.array(np.nan)])
    assert gradcheck(operator.neg, [np.empty(0)], seed=np.empty(0))


def test_large_composition_directional_differences():
    rng = np.random.default_rng(780)
    data = rng.uniform(1, 2, (32, 64))
    bias = rng.uniform(0.5, 1, (64,))
    seed = rng.normal(size=32)

    def fn(x, b):
        shared = x * b
        return (shared / (shared + 1) - b).mean(axis=-1)

    x, b = [Tensor(a, requires_grad=True) for a in (data, bias)]
    fn(x, b).backward(seed)
    h = np.cbrt(np.finfo(np.float64).eps)
    for _ in range(4):
        dx, db = rng.normal(size=data.shape), rng.normal(size=bias.shape)
        norm = np.sqrt(np.sum(dx**2) + np.sum(db**2))
        dx, db = dx / norm, db / norm
        high = fn(Tensor(data + h * dx), Tensor(bias + h * db)).numpy()
        low = fn(Tensor(data - h * dx), Tensor(bias - h * db)).numpy()
        numerical = np.sum((high - low) * seed) / (2 * h)
        analytic = np.sum(x.grad * dx) + np.sum(b.grad * db)
        np.testing.assert_allclose(analytic, numerical, atol=1e-8, rtol=1e-5)
