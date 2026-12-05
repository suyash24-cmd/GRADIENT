import math

import numpy as np
import pytest

from gradient import Tensor, gradcheck


@pytest.mark.parametrize("method", ["exp", "log", "sigmoid", "relu", "tanh"])
def test_activation_coordinatewise(method):
    a = np.array([0.5, 1.25, 2.0]) if method == "log" else np.array([-2.1, -0.5, 0.25, 2.0])
    assert gradcheck(lambda x: getattr(x, method)(), [a], seed=np.linspace(-2, 1, a.size))


@pytest.mark.parametrize("method,x,seed,expected", [
    ("sigmoid", 40., 1., math.exp(-40)), ("sigmoid", -110., 1e36, math.exp(-110)*1e36),
    ("tanh", 20., -2., -8*math.exp(-40)), ("tanh", -60., 1e30, 4*math.exp(-120)*1e30),
    ("exp", 100., 1e-30, math.exp(100)*1e-30), ("exp", -110., 1e36, math.exp(-110)*1e36),
])
def test_float32_seeded_tails(method, x, seed, expected):
    a = Tensor(x, requires_grad=True)
    with np.errstate(over="ignore", under="ignore"):
        y = getattr(a, method)()
    y.backward(seed)
    np.testing.assert_allclose(a.grad, np.float32(expected), rtol=2e-6, atol=0)
    assert a.grad.shape == () and a.grad.dtype == np.float32


@pytest.mark.parametrize("method,x,seed,log_magnitude", [
    ("exp", 1000., 1e-300, 1000 + math.log(1e-300)),
    ("exp", -1000., 1e300, -1000 + math.log(1e300)),
    ("sigmoid", 900., 1e200, math.log(1e200) - 900),
    ("tanh", 450., 1e200, math.log(4e200) - 900),
])
def test_float64_seeded_tails(method, x, seed, log_magnitude):
    a = Tensor(np.float64(x), requires_grad=True)
    with np.errstate(over="ignore", under="ignore"):
        y = getattr(a, method)()
        y.backward(seed)
    np.testing.assert_allclose(a.grad, math.exp(log_magnitude), rtol=2e-13, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_activation_domains_and_boundaries(dtype):
    x = Tensor(np.array([-1, 0, 1], dtype), requires_grad=True)
    y = x.relu()
    y.backward(np.array([2, 3, 4], dtype))
    np.testing.assert_array_equal(x.grad, np.array([0, 0, 4], dtype), strict=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        log = x.log()
        x.zero_grad()
        log.backward(np.ones(3, dtype))
    assert np.isnan(log.numpy()[0]) and np.isneginf(log.numpy()[1])
    assert np.isposinf(x.grad[1]) and x.grad[2] == 1
    with np.errstate(over="raise"):
        q = Tensor(np.array([-np.inf, -1000, 0, 1000, np.inf, np.nan], dtype)).sigmoid().numpy()
    np.testing.assert_array_equal(q, np.array([0, 0, 0.5, 1, 1, np.nan], dtype), strict=True)
