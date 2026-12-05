import math

import numpy as np
import pytest

from gradient import Parameter, Tensor, optim


@pytest.mark.parametrize("kind", ["sgd", "momentum", "adam", "adamw"])
def test_hand_trajectory(kind):
    p = Parameter(np.float64(3))
    if kind in ("sgd", "momentum"):
        opt = optim.SGD([p, p], lr=.25, momentum=.5 if kind == "momentum" else 0)
        expected = [2.5, 2.5, 2.25] if kind == "momentum" else [2.5, 2.75, 2.5]
    else:
        cls = optim.Adam if kind == "adam" else optim.AdamW
        opt = cls([p, p], lr=.25, betas=(.5, .5), eps=.5, **({"weight_decay": .2} if kind == "adamw" else {}))
        decay = .95 if kind == "adamw" else 1
        a = 3 * decay - .2
        b = a * decay
        expected = [a, b, b * decay - .25 * (.5/.875) / (math.sqrt(1.25/.875) + .5)]
    for step, (g, want) in enumerate(zip([2, -1, 1], expected), 1):
        p._set_grad(np.array(g, dtype=np.float64))
        opt.step()
        assert p.item() == pytest.approx(want, abs=1e-14)
        assert p.version == step and p.is_leaf and p.grad.item() == g
    if kind.startswith("adam"):
        assert opt.state[p]["step"] == 3
        assert opt.state[p]["exp_avg"] == .5 and opt.state[p]["exp_avg_sq"] == 1.25
    opt.zero_grad()
    assert p.grad is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_representable_weighted_second_moment(dtype):
    g = dtype(1e20 if dtype == np.float32 else 1e155)
    p = Parameter(dtype(0))
    p._set_grad(np.array(g))
    opt = optim.Adam([p], lr=.5)
    opt.step()
    assert p.item() == pytest.approx(-.5)
    v = opt.state[p]["exp_avg_sq"]
    assert v.dtype == dtype and v == pytest.approx((.001 * float(g)) * float(g))


def test_tiny_moment_current_direction_and_persistent_rounding():
    p = Parameter(np.float32(0))
    p._set_grad(np.array(1e-22, np.float32))
    opt = optim.Adam([p], lr=1., eps=1e-25)
    opt.step()
    assert p.item() == pytest.approx(-1e-22 / (1e-22 + 1e-25))
    assert opt.state[p]["exp_avg_sq"].item() == 0


@pytest.mark.parametrize("fault,exception", [("inf", FloatingPointError), ("overflow", FloatingPointError),
                                             ("shape", ValueError), ("dtype", TypeError)])
def test_step_rolls_back_all_slots_and_can_retry(fault, exception):
    a, b = Parameter([1]), Parameter([2])
    opt = optim.AdamW([a, b])
    for p in (a, b):
        p._set_grad(np.array([.3], np.float32))
    opt.step()
    graph = (a * b).sum()
    b._grad = {"inf": np.array([np.inf], np.float32), "overflow": np.array([1e30], np.float32),
               "shape": np.array(0, np.float32), "dtype": np.array([0.])}[fault]
    before = [(p.numpy(), p.grad, p.version) for p in (a, b)]
    state = opt.state
    with pytest.raises(exception):
        opt.step()
    for p, (value, grad, version) in zip((a, b), before):
        np.testing.assert_array_equal(p.numpy(), value, strict=True)
        np.testing.assert_array_equal(p.grad, grad, strict=True)
        assert p.version == version
        for k, v in state[p].items():
            np.testing.assert_array_equal(opt.state[p][k], v)
    opt.zero_grad()
    graph.backward(retain_graph=True)
    opt.step()
    with pytest.raises(RuntimeError, match="stale"):
        graph.backward()


def test_snapshot_isolation_skip_and_explicit_zero():
    a, b = Parameter([3, 4]), Parameter([3, 4])
    opt = optim.AdamW([a, a, b], lr=.1, weight_decay=.2)
    a._set_grad(np.zeros(2, np.float32))
    opt.step()
    np.testing.assert_allclose(a.numpy(), np.array([2.94, 3.92]))
    assert b.version == 0 and b not in opt.state
    s = opt.state[a]
    s["exp_avg"][:] = 42
    assert not opt.state[a]["exp_avg"].any()
    assert not np.shares_memory(s["exp_avg"], a._grad)
    opt.zero_grad()
    opt.step()
    assert opt.state[a]["step"] == a.version == 1


@pytest.mark.parametrize("cls,kwargs", [
    (optim.SGD, {"lr": 0}), (optim.SGD, {"lr": np.inf}), (optim.SGD, {"lr": True}),
    (optim.SGD, {"lr": 1, "momentum": 1}), (optim.Adam, {"eps": 0}), (optim.Adam, {"betas": (.5,)}),
    (optim.Adam, {"betas": (-.1, .9)}), (optim.Adam, {"betas": (.9, np.nan)}),
    (optim.AdamW, {"weight_decay": -1}), (optim.AdamW, {"weight_decay": "1"})])
def test_invalid_hyperparameters(cls, kwargs):
    with pytest.raises((TypeError, ValueError)):
        cls([Parameter(1)], **kwargs)


@pytest.mark.parametrize("params", [[], [Tensor(1, requires_grad=True)], [Parameter(1), None], None])
def test_membership(params):
    with pytest.raises((TypeError, ValueError)):
        optim.Adam(params)
