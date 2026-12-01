import operator

import numpy as np
import pytest

from gradient import Parameter, Tensor


@pytest.mark.parametrize("precision", ["f4", "f8"])
@pytest.mark.parametrize("constructor", [Parameter, Tensor])
def test_endian_normalization(precision, constructor):
    native = np.dtype(precision)
    foreign = native.newbyteorder("S")
    values = np.array([-0.25, 8.5, 2.], dtype=foreign)[::-1]
    for dtype in (None, foreign):
        x = constructor(values, dtype=dtype)
        assert x.dtype == native and x.dtype.isnative
        np.testing.assert_array_equal(x.numpy(), values.astype(native), strict=True)
        assert not np.shares_memory(values, x._data)
    leaf = Tensor(values, requires_grad=True)
    (leaf * 2).sum().backward()
    assert leaf.grad.dtype == native


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_asymmetric_broadcast(dtype):
    a = Tensor(np.ones((2, 1, 3), dtype=dtype), requires_grad=True)
    b = Tensor(np.ones((1, 4, 1), dtype=dtype), requires_grad=True)
    g = np.arange(24, dtype=dtype).reshape(2, 4, 3)
    (a - b).backward(g)
    np.testing.assert_array_equal(a.grad, g.sum(axis=1, keepdims=True), strict=True)
    np.testing.assert_array_equal(b.grad, -g.sum(axis=(0, 2), keepdims=True), strict=True)


@pytest.mark.parametrize("shape", [(), (1,), (1, 3)])
def test_broadcast_into_empty_shape(shape):
    a = Tensor(np.ones(shape), requires_grad=True)
    b = Tensor(np.empty((0, 3)), requires_grad=True)
    (a + b).sum().backward()
    np.testing.assert_array_equal(a.grad, np.zeros(shape), strict=True)
    np.testing.assert_array_equal(b.grad, np.empty((0, 3)), strict=True)


def test_scalar_broadcast_uses_wide_sum():
    x = Tensor(2., requires_grad=True)
    y = x + Tensor([0., 0., 0.])
    y.backward(np.array([2**24, 1., -(2**24)], dtype=np.float32))
    np.testing.assert_array_equal(x.grad, np.array(1., np.float32), strict=True)


@pytest.mark.parametrize(("fn", "expected"), [(operator.add, [1, 1]), (operator.sub, [-1, -1]),
                                               (operator.mul, [3, 3]), (operator.truediv, [-3, -0.75])])
def test_reflected_literals(fn, expected):
    x = Tensor([1, 2], requires_grad=True)
    out = fn(3, x)
    assert out.dtype == x.dtype
    out.sum().backward()
    np.testing.assert_array_equal(x.grad, np.array(expected, np.float32), strict=True)


@pytest.mark.parametrize("method", ["sum", "mean"])
@pytest.mark.parametrize("axis", [None, (), (-1, 0), (1,), np.int64(-2)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_reduction_seed_placement(method, axis, keepdims):
    data = np.arange(24., dtype=np.float64).reshape(2, 3, 4)
    x = Tensor(data, requires_grad=True)
    y = getattr(x, method)(axis=axis, keepdims=keepdims)
    np.testing.assert_array_equal(y.numpy(), getattr(data, method)(axis=axis, keepdims=keepdims), strict=True)
    g = np.arange(y.numpy().size, dtype=np.float64).reshape(y.shape) + 0.5
    y.backward(np.asarray(g))
    normalized = tuple(range(3)) if axis is None else np.atleast_1d(axis) % 3
    expected = np.empty_like(data)
    for index in np.ndindex(data.shape):
        if keepdims:
            reduced_index = tuple(0 if i in normalized else v for i, v in enumerate(index))
        else:
            reduced_index = tuple(v for i, v in enumerate(index) if i not in normalized)
        expected[index] = g[reduced_index]
    if method == "mean":
        expected /= np.prod([data.shape[i] for i in normalized], dtype=int)
    np.testing.assert_array_equal(x.grad, expected, strict=True)


def test_empty_reductions():
    x = Tensor(np.empty((0, 3)), requires_grad=True)
    assert x.sum().item() == 0
    with pytest.raises(ValueError, match="zero"):
        x.mean(axis=0)
    y = x.mean(axis=-1)
    assert y.shape == (0,)
    y.backward(np.empty(0))
    np.testing.assert_array_equal(x.grad, np.empty((0, 3)), strict=True)
    assert x.mean(axis=()).shape == x.shape


def test_widened_sum_and_mean():
    x = Tensor([2**24, 1, -(2**24)])
    assert x.sum().item() == 1
    assert x.mean().item() == np.float32(1/3)
    assert Tensor([3e38, 3e38]).mean().item() == np.float32(3e38)


@pytest.mark.parametrize("method", ["sum", "mean"])
def test_scalar_reduction_axes(method):
    x = Tensor(4., requires_grad=True)
    for axis in (None, ()):
        z = getattr(x, method)(axis, keepdims=True)
        assert z.shape == ()
        z.backward()
    assert x.grad.item() == 2
    with pytest.raises(ValueError, match="rank"):
        getattr(x, method)(0)


@pytest.mark.parametrize(("axis", "error"), [((1, -1), ValueError), (-3, ValueError), (2, ValueError),
                                              (1.5, TypeError), ([0], TypeError), (True, TypeError)])
def test_invalid_reductions(axis, error):
    with pytest.raises(error):
        Tensor([[1.]]).sum(axis)
    with pytest.raises(TypeError):
        Tensor(1.).mean(keepdims="yes")


def test_binary_contracts():
    x = Tensor([1., 3.])
    with pytest.raises(TypeError, match="dtypes"):
        x * Tensor(np.ones(2))
    with pytest.raises(ValueError):
        x + Tensor([1, 2, 3])
    for invalid in (np.arange(2), True, "1", [1.], 1j):
        with pytest.raises(TypeError):
            x + invalid
        with pytest.raises(TypeError):
            invalid + x


def test_division_denominator_vjp_extreme_seed():
    a = Tensor(np.float32(1e38))
    b = Parameter(np.float32(1e10))
    seed = np.float32(1e-38)
    y = a / b
    y.backward(seed)
    expected = np.float32(-float(seed) * y.item() / b.item())
    np.testing.assert_array_equal(b.grad, expected, strict=True)


def test_typed_seed_and_parameter_replacement_require_native_dtype():
    p = Parameter([1, 2])
    foreign = np.ones(2, dtype=p.dtype.newbyteorder("S"))
    out = -p
    with pytest.raises(TypeError, match="dtype"):
        out.backward(foreign)
    with pytest.raises(TypeError, match="dtype"):
        p._replace_data(foreign)
    assert p.version == 0 and p.grad is None
    out.backward(foreign.astype(p.dtype))
    np.testing.assert_array_equal(p.grad, np.array([-1, -1], np.float32), strict=True)
