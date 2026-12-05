import math

import numpy as np
import pytest

from gradient import Parameter, Tensor, gradcheck, no_grad
from gradient.nn.functional import cross_entropy, mse_loss


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_loss_coordinatewise(reduction):
    rng = np.random.default_rng(708)
    a, b = rng.normal(size=(2, 2, 3)), rng.normal(size=(2, 2, 3))
    labels = np.array([[2, 2], [0, 1]])
    ce_seed = rng.normal(size=labels.shape) if reduction == "none" else -1.25
    mse_seed = rng.normal(size=a.shape) if reduction == "none" else 0.625
    assert gradcheck(lambda x: cross_entropy(x, labels, reduction), [a], seed=ce_seed)
    assert gradcheck(lambda x, y: mse_loss(x, y, reduction), [a, b], seed=mse_seed)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ce_shift_extremes_and_ties(dtype):
    x = Tensor(np.array([[1e20]*3, [1000, -1000, 1000], [-1000, 0, 1000]], dtype), requires_grad=True)
    y = cross_entropy(x, [2, 0, 0], "none")
    np.testing.assert_allclose(y.numpy(), [math.log(3), math.log(2), 2000], atol=0, rtol=1e-7)
    y.backward(np.array([3, -2, 1], dtype))
    np.testing.assert_array_equal(x.grad, np.array([[1, 1, -2], [1, 0, -1], [-1, 0, 1]], dtype), strict=True)
    a = Tensor(np.array([[1, 2, 6], [-2, 1, 2]], dtype))
    np.testing.assert_array_equal(cross_entropy(a, [0, 2], "none").numpy(),
                                  cross_entropy(a + 1024, [0, 2], "none").numpy(), strict=True)


def test_ce_representable_mean_and_unrepresentable_sum():
    z = Tensor(np.array([[-3e38, 3e38], [0, 0]], np.float32), requires_grad=True)
    with np.errstate(over="raise"):
        y = cross_entropy(z, [0, 0])
        assert y.item() == np.float32(3e38)
        y.backward()
        np.testing.assert_array_equal(z.grad, np.array([[-0.5, 0.5], [-0.25, 0.25]], np.float32), strict=True)
    with np.errstate(over="ignore"):
        assert np.isposinf(cross_entropy(z, [0, 0], "none").numpy()[0])
        assert np.isposinf(cross_entropy(z, [0, 0], "sum").item())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ce_confident_correct_class_and_single_class(dtype):
    x = Tensor(np.array([40, 0], dtype), requires_grad=True)
    y = cross_entropy(x, np.int32(0))
    tail = math.exp(-40)
    np.testing.assert_allclose(y.item(), math.log1p(tail), atol=0, rtol=1e-7)
    y.backward()
    np.testing.assert_allclose(x.grad, [-tail, tail], atol=0, rtol=1e-7)
    single = Parameter(np.array([[2.], [1e20]], dtype))
    losses = cross_entropy(single, [0, 0], "none")
    losses.backward(np.array([7, -2], dtype))
    np.testing.assert_array_equal(losses.numpy(), np.zeros(2, dtype), strict=True)
    np.testing.assert_array_equal(single.grad, np.zeros((2, 1), dtype), strict=True)


def test_ce_labels_owned_and_retained_probabilities_reusable():
    logits = Parameter(np.zeros((3, 2), np.float64))
    raw = np.array([1, 0, 0, 1, 1, 0], np.int32)
    labels = raw[::2]
    loss = cross_entropy(logits, labels, "none")
    raw[:] = -99
    dx = np.array([[0.5, -0.5], [-0.5, 0.5], [0.5, -0.5]])
    seed = np.array([2., 3., 5.])
    loss.backward(seed, retain_graph=True)
    np.testing.assert_array_equal(logits.grad, dx * seed[:, None])
    loss.backward(-seed)
    np.testing.assert_array_equal(logits.grad, np.zeros_like(dx))
    with pytest.raises(RuntimeError, match="released"):
        loss.backward(seed)


@pytest.mark.parametrize("reduction", ["sum", "none", "mean"])
def test_empty_losses(reduction):
    x = Tensor(np.empty((2, 0, 3)), requires_grad=True)
    labels = np.empty((2, 0), dtype=np.int64)
    for fn, shape in [(lambda: cross_entropy(x, labels, reduction), labels.shape),
                      (lambda: mse_loss(x, x, reduction), x.shape)]:
        if reduction == "mean":
            with pytest.raises(ValueError, match="nonempty"):
                fn()
            continue
        y = fn()
        if reduction == "sum":
            assert y.item() == 0
            y.backward()
        else:
            assert y.shape == shape
            y.backward(np.empty(shape))
        np.testing.assert_array_equal(x.grad, np.empty(x.shape), strict=True)


def test_mse_mean_avoids_float32_intermediate_overflow():
    a = Tensor([1e19, 0], requires_grad=True)
    b = Tensor([0, 0], requires_grad=True)
    with np.errstate(over="raise"):
        loss = mse_loss(a, b)
        assert loss.item() == np.float32(5e37)
        loss.backward(np.float32(2e19))
    expected = np.array([2e38, 0], np.float32)
    np.testing.assert_array_equal(a.grad, expected, strict=True)
    np.testing.assert_array_equal(b.grad, -expected, strict=True)
    # A squared residual overflows by itself but fits after the mean.
    x = Tensor([2e19, 0])
    assert np.isfinite(mse_loss(x, Tensor([0, 0])).item())
    with np.errstate(over="ignore"):
        assert np.isposinf(mse_loss(x, Tensor([0, 0]), "sum").item())


def test_mse_seed_can_rescue_wide_residual_and_shared_slots():
    x, y = Parameter([3e38]), Parameter([-3e38])
    with np.errstate(over="ignore"):
        loss = mse_loss(x, y)
    loss.backward(np.float32(1e-38))
    expected = np.float32(2 * (float(x.numpy()[0]) - float(y.numpy()[0])) * float(np.float32(1e-38)))
    np.testing.assert_array_equal(x.grad, np.array([expected]), strict=True)
    np.testing.assert_array_equal(y.grad, np.array([-expected]), strict=True)
    x.zero_grad()
    mse_loss(x, x).backward()
    np.testing.assert_array_equal(x.grad, np.zeros(1, np.float32), strict=True)


@pytest.mark.parametrize("fn", [lambda x: mse_loss(x, Tensor([0.5, 1])), lambda x: cross_entropy(x, 1)])
def test_loss_stale_versions_and_no_grad(fn):
    x = Parameter([2, 3])
    y = fn(x)
    x._replace_data(x.numpy())
    with pytest.raises(RuntimeError, match="stale"):
        y.backward()
    assert x.grad is None
    with no_grad():
        assert not fn(x).requires_grad


@pytest.mark.parametrize("labels,error", [
    ([0, 2], ValueError), ([0, -1], ValueError), (np.array([2**64-1, 1], np.uint64), ValueError),
    ([0., 1.], TypeError), (np.array([True, False]), TypeError), ([True, 1], TypeError),
    (np.array([1, 0], dtype=object), TypeError), (np.ma.array([1, 0], mask=[0, 1]), TypeError),
    ([[0], [1]], ValueError), ([0], ValueError), (1, ValueError), (Tensor([0, 1]), TypeError),
])
def test_ce_invalid_labels(labels, error):
    with pytest.raises(error):
        cross_entropy(Tensor([[0, 1], [2, 3]]), labels)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_ce_requires_finite_logits(bad):
    with pytest.raises(ValueError, match="finite"):
        cross_entropy(Tensor([0, bad]), 0)


def test_invalid_loss_inputs_and_reductions():
    for x in (Tensor(1), Tensor(np.empty((2, 0)))):
        with pytest.raises(ValueError, match="class"):
            cross_entropy(x, 0)
    with pytest.raises(TypeError):
        cross_entropy([0, 1], 0)
    with pytest.raises(TypeError):
        mse_loss(Tensor(2), 1)
    with pytest.raises(ValueError):
        mse_loss(Tensor([1]), Tensor(1))
    with pytest.raises(TypeError):
        mse_loss(Tensor([1]), Tensor(np.ones(1)))
    for bad, error in [("average", ValueError), (None, TypeError), (np.array(["sum"]), TypeError)]:
        with pytest.raises(error):
            mse_loss(Tensor(1), Tensor(1), bad)
        with pytest.raises(error):
            cross_entropy(Tensor([1, 1]), 0, bad)


def test_linear_classifier_against_numpy_finite_differences():
    rng = np.random.default_rng(717)
    arrays = [rng.normal(size=s) for s in [(2, 3), (4, 3), (4,)]]
    labels = np.array([3, 1])
    seed = np.array([1.25, -0.75])
    x, w, b = [Tensor(a, requires_grad=True) for a in arrays]
    scores = (x @ w.permute((1, 0)) + b).tanh()
    cross_entropy(scores, labels, "none").backward(seed)

    def objective():
        features, weights, bias = arrays
        z = np.tanh(features @ weights.T + bias)
        return np.sum(seed * (np.log(np.exp(z).sum(axis=1)) - z[np.arange(2), labels]))

    errors = []
    for a, leaf in zip(arrays, (x, w, b), strict=True):
        analytic = leaf.grad
        for i in np.ndindex(a.shape):
            original = a[i]
            h = np.cbrt(np.finfo(np.float64).eps) * max(1., abs(original))
            a[i] = original + h
            plus = objective()
            a[i] = original - h
            minus = objective()
            a[i] = original
            numerical = (plus - minus) / (2 * h)
            errors.append(abs(analytic[i] - numerical))
            np.testing.assert_allclose(analytic[i], numerical, atol=1e-8, rtol=1e-5)
    print(f"{len(errors)} coordinates, max absolute error {max(errors):.6g}")
