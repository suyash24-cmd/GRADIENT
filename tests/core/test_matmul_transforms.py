import numpy as np
import pytest

from gradient import Parameter, Tensor, gradcheck, no_grad

SHAPES = [
    ((5,), (5,)), ((3, 5), (5,)), ((5,), (5, 4)), ((3, 5), (5, 4)),
    ((5,), (2, 5, 4)), ((2, 3, 4, 5), (5,)), ((2, 1, 3, 5), (4, 5, 2)),
    ((2, 3, 0), (0, 7)), ((1, 3, 5), (0, 5, 2)), ((1, 1, 1), (1, 1, 1)),
]


@pytest.mark.parametrize("shapes", SHAPES)
def test_matmul_coordinatewise(shapes):
    rng = np.random.default_rng(893)
    a, b = [rng.normal(size=s) for s in shapes]
    seed = rng.normal(size=(a @ b).shape)
    assert gradcheck(lambda x, y: x @ y, [a, b], seed=seed)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_asymmetric_contractions(dtype):
    rng = np.random.default_rng(748)
    a = Tensor(rng.normal(size=(2, 1, 3, 5)).astype(dtype), requires_grad=True)
    b = Tensor(rng.normal(size=(4, 5, 2)).astype(dtype), requires_grad=True)
    y = a @ b
    g = rng.normal(size=y.shape).astype(dtype)
    y.backward(g)
    # Independent component equations with explicit free and contracted indices.
    da = np.einsum("btmn,tkn->bmk", g, b.numpy(), dtype="d")[:, None]
    db = np.einsum("bmk,btmn->tkn", a.numpy()[:, 0], g, dtype="d")
    for leaf, exact in [(a, da), (b, db)]:
        assert leaf.grad.shape == leaf.shape and leaf.grad.dtype == dtype
        np.testing.assert_allclose(leaf.grad, exact.astype(dtype), atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("left_tracked", [True, False])
@pytest.mark.parametrize("kind", ["overflow", "underflow"])
def test_widen_before_matmul_and_batch_sum(left_tracked, kind):
    tiny = np.nextafter(np.float32(0), np.float32(1))
    values, weights, expected = (([2., 2.], [2e38, -2e38], 0.) if kind == "overflow"
                                 else ([0.25]*4, [tiny]*4, tiny))
    x = Tensor([[1.]], requires_grad=True)
    constants = Tensor(np.array(values, np.float32).reshape(-1, 1, 1))
    y = x @ constants if left_tracked else constants @ x
    g = np.array(weights, np.float32).reshape(y.shape)
    with np.errstate(over="raise", invalid="raise"):
        y.backward(g)
    np.testing.assert_array_equal(x.grad, np.array([[expected]], np.float32), strict=True)


def test_widen_inside_dense_contraction():
    x = Tensor([[1.]], requires_grad=True)
    y = x @ Tensor([[2., 2.]])
    with np.errstate(over="raise", invalid="raise"):
        y.backward(np.array([[2e38, -2e38]], np.float32))
    np.testing.assert_array_equal(x.grad, np.zeros((1, 1), np.float32), strict=True)


def test_shared_matmul_and_graph_lifetime():
    x = Parameter(np.array([[1., 2.], [-1., 3.]]))
    out = x @ x
    g = np.array([[2., 3.], [5., 7.]])
    expected = g @ x.numpy().T + x.numpy().T @ g
    out.backward(g, retain_graph=True)
    out.backward(g)
    np.testing.assert_array_equal(x.grad, 2*expected)
    with pytest.raises(RuntimeError, match="released"):
        out.backward(g)
    view = x.permute((-1, 0))
    assert np.shares_memory(view._data, x._data) and not view._data.flags.writeable
    stale = (view @ view).reshape(-1)
    x._replace_data(x.numpy() + 1)
    with pytest.raises(RuntimeError, match="stale"):
        stale.backward(np.ones(4))
    np.testing.assert_array_equal(x.grad, 2*expected)


def test_noncontiguous_reshape_c_order_and_inverse():
    data = np.arange(24., dtype=np.float64).reshape(2, 3, 4)
    x = Tensor(data, requires_grad=True)
    axes = (-1, 0, 1)
    view = x.permute(axes)
    reshaped = view.reshape([2, -1])
    assert not view._data.flags.c_contiguous
    np.testing.assert_array_equal(reshaped.numpy(), data.transpose(axes).reshape(2, 12), strict=True)
    seed = np.arange(24.).reshape(2, 12)[:, ::-1]
    reshaped.backward(seed)
    np.testing.assert_array_equal(x.grad, seed.reshape(4, 2, 3).transpose(1, 2, 0), strict=True)
    with no_grad():
        assert not x.permute(axes).reshape(-1).requires_grad


def test_fd_matmul_of_permuted_views_and_reshape():
    rng = np.random.default_rng(31)
    a, b = rng.normal(size=(3, 2)), rng.normal(size=(4, 3))
    def fn(x, y):
        return (x.permute((1, 0)) @ y.permute((1, 0))).permute((1, 0)).reshape(8)
    assert gradcheck(fn, [a, b], seed=rng.normal(size=8))


@pytest.mark.parametrize("shape, destination", [((0, 2), (-1, 2)), ((), (1,)), ((1,), ())])
def test_empty_and_scalar_transforms(shape, destination):
    x = Tensor(np.empty(shape), requires_grad=True)
    y = x.reshape(destination)
    axes = tuple(reversed(range(y.ndim)))
    out = y.permute(axes)
    out.backward(np.ones(out.shape))
    np.testing.assert_array_equal(x.grad, np.ones(shape), strict=True)


@pytest.mark.parametrize("axes", [(0,), (0, 0), (0, -2), (2, 0), (False, 1), (1.0, 0), None])
def test_invalid_permutations(axes):
    with pytest.raises((ValueError, TypeError)):
        Tensor([[0]]).permute(axes)


@pytest.mark.parametrize("shape", [(0, -1), (-1, -1), (1,), (-2,), (True, 0), (0.0,), None])
def test_invalid_reshape(shape):
    with pytest.raises((ValueError, TypeError)):
        Tensor([]).reshape(shape)


def test_invalid_matmul():
    for a, b in [(Tensor(3), Tensor([1])), (Tensor([1]), Tensor(3)),
                 (Tensor([[1]]), Tensor([1, 2])),
                 (Tensor(np.ones((2, 1, 1))), Tensor(np.ones((3, 1, 1))))]:
        with pytest.raises(ValueError):
            a @ b
    with pytest.raises(TypeError):
        Tensor([1]) @ Tensor(np.ones(1))
    with pytest.raises(TypeError):
        Tensor([1]) @ np.ones(1)


@pytest.mark.parametrize("transform", [
    lambda x: x.permute((-1, 0, 1)),
    lambda x: x.reshape((4, -1)),
])
def test_coordinatewise_individual_transforms(transform):
    rng = np.random.default_rng(83)
    a = rng.normal(size=(2, 3, 4))
    shape = transform(Tensor(a)).shape
    assert gradcheck(transform, [a], seed=rng.normal(size=shape))


def test_strided_batched_operand_and_reversed_kernel_views():
    from gradient import _ops

    rng = np.random.default_rng(24)
    original = rng.normal(size=(3, 4, 5))
    leaf = Tensor(original, requires_grad=True)
    left = leaf.permute((1, 0, 2))
    assert not (left._data.flags.c_contiguous or left._data.flags.f_contiguous)
    b = rng.normal(size=(5, 2))[::-1, :]
    g = np.broadcast_to(rng.normal(size=(4, 1, 2)), (4, 3, 2))
    # Exact same shapes/values reach the raw kernel with negative and zero strides.
    da, db = _ops.matmul_vjp(original.transpose(1, 0, 2), b, True, True)(g)
    right = Tensor(b, requires_grad=True)
    (left @ right).backward(g)
    np.testing.assert_allclose(leaf.grad, da.transpose(1, 0, 2), atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(db, np.einsum("mbk,bmn->kn", original, g), atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(right.grad, db, atol=1e-10, rtol=1e-8)
