import gc
import weakref
from dataclasses import replace

import numpy as np
import pytest

from gradient import Parameter, Tensor, no_grad


def leaf(value):
    return Tensor(value, dtype=np.float64, requires_grad=True)


@pytest.mark.parametrize(("fn", "expected"), [(lambda x: x + x, 2), (lambda x: x * x, 6)])
def test_repeated_operand_slots(fn, expected):
    x = leaf(3)
    y = fn(x)
    assert y._record.parents == (x, x)
    y.backward()
    assert x.grad.item() == expected


def test_shared_square_lifetime():
    x = leaf(3)
    a = x * x
    loss = a * a + a
    assert loss.item() == 90
    loss.backward(retain_graph=True)
    assert x.grad.item() == 114
    loss.backward()
    assert x.grad.item() == 228
    with pytest.raises(RuntimeError, match="released"):
        loss.backward()
    assert x.grad.item() == 228
    for used in (a, loss):
        assert used.grad is None and not used.is_leaf and used.requires_grad
        with pytest.raises(RuntimeError, match="tracked leaf"):
            used._set_grad(np.array(1.))


def test_diamond_fanout_with_nonuniform_seeds():
    x = leaf([1., -2., 4.])
    a = x + x
    b, c = a * a, 5 - a
    out = b + c
    s1, s2 = np.array([2., 3., 1.]), np.array([-1., 4., 2.])
    out.backward(s1, retain_graph=True)
    deriv = 2 * (2 * a.numpy() - 1)
    np.testing.assert_array_equal(x.grad, deriv * s1, strict=True)
    out.backward(s2)
    np.testing.assert_array_equal(x.grad, deriv * (s1 + s2), strict=True)
    assert all(n.grad is None for n in (a, b, c, out))


@pytest.mark.parametrize("retain", [False, True])
def test_two_roots_sharing_intermediate(retain):
    x, z = leaf(3), leaf(7)
    z.backward(5)
    a = x * x
    u, v = 4 / a, a + z
    u.backward(retain_graph=retain)
    first = x.grad.copy()
    if retain:
        v.backward()
        np.testing.assert_allclose(x.grad, first + 6)
        assert z.grad == 6
        with pytest.raises(RuntimeError, match="released"):
            u.backward()
    else:
        with pytest.raises(RuntimeError, match="released"):
            v.backward()
        np.testing.assert_array_equal(x.grad, first)
        assert z.grad == 5


def test_disjoint_roots_sharing_leaf_and_direct_leaf_seeds():
    x = leaf(3)
    a, b = -x, x / 2
    a.backward()
    b.backward()
    x.backward(3)
    x.backward(np.float64(0.5))
    assert x.grad.item() == 3
    assert x.is_leaf


def test_stale_parameter_rejects_entire_pass_even_through_add():
    p, z = Parameter([1, 2]), Tensor([3, 4], requires_grad=True)
    a = p + z
    y = (a * z).sum()
    y.backward(retain_graph=True)
    before = p.grad, z.grad
    p._replace_data(p.numpy())
    with pytest.raises(RuntimeError, match=r"version 0, now 1"):
        y.backward()
    np.testing.assert_array_equal(p.grad, before[0])
    np.testing.assert_array_equal(z.grad, before[1])
    (p + z).sum().backward()
    np.testing.assert_array_equal(p.grad, before[0] + 1)


def test_nested_no_grad_and_exception_recovery():
    x = leaf(2)
    with no_grad():
        a = x * x
        with pytest.raises(LookupError), no_grad():
            assert not (a + x).requires_grad
            raise LookupError
        b = x + a
        assert a.is_leaf and b.is_leaf and not b.requires_grad
    with pytest.raises(RuntimeError, match="tracked"):
        b.backward()
    (x * b).backward()
    assert x.grad.item() == 6
    with pytest.raises(LookupError), no_grad():
        raise LookupError
    assert (-x).requires_grad


def test_detach_is_immutable_snapshot_and_stops_gradient():
    p = Parameter([2, 3])
    detached = p.detach()
    assert detached.is_leaf and not detached.requires_grad
    assert np.shares_memory(detached._data, p._data)
    p._replace_data(np.array([4, 5], np.float32))
    (p * detached).sum().backward()
    np.testing.assert_array_equal(p.grad, [2, 3])
    assert detached.grad is None
    intermediate = (p + 2).detach()
    assert intermediate.is_leaf and not intermediate.requires_grad
    np.testing.assert_array_equal(intermediate.numpy(), [6, 7])


def test_seed_dtype_shape_and_ownership():
    x = leaf(np.arange(6).reshape(2, 3))
    out = x * x
    weights = np.arange(6, dtype=np.float64).reshape(2, 3)[:, ::-1]
    expected = weights.copy()
    for bad, error in [(None, ValueError), (1, ValueError), (np.ones((3, 2)), ValueError),
                       (weights.astype(np.float32), TypeError), (True, TypeError)]:
        with pytest.raises(error):
            out.backward(bad)
        assert x.grad is None
    out.backward(weights, retain_graph=True)
    np.testing.assert_array_equal(weights, expected)
    np.testing.assert_array_equal(x.grad, 2 * x.numpy() * expected)
    seed_tensor = leaf(weights)
    out.backward(seed_tensor)
    assert seed_tensor.grad is None
    np.testing.assert_array_equal(x.grad, 4 * x.numpy() * expected)


def test_one_element_vector_needs_seed_and_flags_are_boolean():
    x = leaf([3])
    with pytest.raises(ValueError, match="seed"):
        x.backward()
    with pytest.raises(TypeError, match="retain_graph"):
        x.backward(np.array([2.]), retain_graph=1)


def test_ten_thousand_operations():
    x = leaf(0)
    out = x
    for _ in range(10_000):
        out = out + 1
    assert out.item() == 10_000
    out.backward()
    assert x.grad.item() == 1


def test_intermediate_released_while_root_stays_alive():
    x = leaf([1, 3])
    mid = x + 1
    ref = weakref.ref(mid)
    loss = (mid * mid).sum()
    del mid
    loss.backward(retain_graph=True)
    gc.collect()
    assert ref() is not None
    loss.backward()
    gc.collect()
    assert ref() is None
    assert loss.item() == 20


@pytest.mark.parametrize("fault", ["shape", "dtype", "arity", "exception"])
def test_vjp_failure_after_other_leaf_staged_is_transactional(fault):
    x, z = leaf(2.), leaf(3.)
    x.backward(7)
    z.backward(8)
    left = -x
    root = left + z  # Reverse postorder visits z before the faulty VJP.
    valid = left._record

    def broken(g):
        if fault == "exception":
            raise FloatingPointError("failed during VJP")
        if fault == "arity":
            return ()
        if fault == "dtype":
            return (g.astype(np.float32),)
        return (g.reshape(1),)

    left._record = replace(valid, vjp=broken)
    with pytest.raises((FloatingPointError, ValueError, RuntimeError)):
        root.backward()
    assert (x.grad.item(), z.grad.item()) == (7., 8.)
    left._record = valid
    root.backward()
    assert (x.grad.item(), z.grad.item()) == (6., 9.)


def test_failed_leaf_accumulation_can_retry_same_graph():
    # z is staged first. Adding x's existing gradient then overflows.
    x, z = Tensor(1, requires_grad=True), Tensor(1, requires_grad=True)
    x.backward(3e38)
    z.backward(5)
    root = x + z
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        root.backward(3e38)
    assert x.grad == np.float32(3e38) and z.grad == 5
    x.zero_grad()
    root.backward(2)
    assert x.grad == 2 and z.grad == 7
