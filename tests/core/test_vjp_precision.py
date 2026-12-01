"""Float32 VJP regression witnesses. Exact zero matters in cancellation cases."""

import numpy as np
import pytest

from gradient import Tensor


@pytest.mark.parametrize("swapped", [False, True], ids=["left", "right"])
def test_multiply_cancels_before_cast(swapped):
    x = Tensor(1.0, requires_grad=True)
    b = Tensor([2.0, 2.0])
    y = b * x if swapped else x * b
    y.backward(np.array([2e38, -2e38], dtype=np.float32))
    np.testing.assert_array_equal(x.grad, np.array(0, np.float32), strict=True)


def test_divide_numerator_cancels_before_cast():
    x = Tensor(1.0, requires_grad=True)
    y = x / Tensor([0.1, 0.1])
    y.backward(np.array([1e38, -1e38], dtype=np.float32))
    np.testing.assert_array_equal(x.grad, np.array(0, np.float32), strict=True)


@pytest.mark.parametrize("reflected", [False, True])
def test_divide_denominator_after_forward_underflow(reflected):
    a = np.array(1e-38, dtype=np.float32)
    b = Tensor(np.array(1e10, dtype=np.float32), requires_grad=True)
    y = float(a) / b if reflected else Tensor(a) / b
    seed = np.array(1e38, dtype=np.float32)
    assert y.item() == 0.0
    y.backward(seed)
    expected = np.array(-float(seed) * float(a) / b.item()**2, dtype=np.float32)
    assert expected < 0
    np.testing.assert_array_equal(b.grad, expected, strict=True)


def test_divide_denominator_cancels_before_cast():
    b = Tensor(1.0, requires_grad=True)
    y = Tensor([2.0, 2.0]) / b
    y.backward(np.array([2e38, -2e38], dtype=np.float32))
    np.testing.assert_array_equal(b.grad, np.array(0, np.float32), strict=True)


def test_small_products_survive_until_reduction():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    x = Tensor([[1.0, 1.0]], requires_grad=True)
    y = x * Tensor(np.full((4, 1), 0.25, np.float32))
    y.backward(np.full(y.shape, tiny, np.float32))
    np.testing.assert_array_equal(x.grad, np.full(x.shape, tiny, np.float32), strict=True)


def test_reflected_multiply_preserves_native_unreduced_gradient():
    x = Tensor([1.0, 1.0], requires_grad=True)
    y = 2.0 * x
    g = np.array([1e38, -1e38], dtype=np.float32)
    y.backward(g)
    np.testing.assert_array_equal(x.grad, g * 2, strict=True)


@pytest.mark.parametrize("fn", [lambda x: x * Tensor([2., 2.]), lambda x: x / Tensor([0.5, 0.5]),
                                lambda x: Tensor([-2., -2.]) / x])
def test_unrepresentable_reduced_gradients_follow_numpy_overflow(fn):
    x = Tensor(1., requires_grad=True)
    y = fn(x)
    g = np.full((2,), 2e38, dtype=np.float32)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        y.backward(g)
    assert x.grad is None
    with np.errstate(over="ignore"):
        y.backward(g)
    np.testing.assert_array_equal(x.grad, np.array(np.inf, dtype=np.float32), strict=True)


def test_finite_denominator_vjp_after_forward_overflow():
    a = np.float32(3e38)
    b = Tensor(0.5, requires_grad=True)
    with np.errstate(over="ignore"):
        y = Tensor(a) / b
    assert np.isposinf(y.item())
    seed = np.float32(1e-38)
    for _ in range(2):
        b.zero_grad()
        y.backward(seed, retain_graph=True)
        expected = np.array(-float(seed) * float(a) / b.item()**2, dtype=np.float32)
        np.testing.assert_array_equal(b.grad, expected, strict=True)
