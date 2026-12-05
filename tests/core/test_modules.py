from types import MappingProxyType

import numpy as np
import pytest

from gradient import Parameter, Tensor, nn, no_grad


class Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.register_parameter("factor", factor)

    def forward(self, x):
        return x * self.factor


def test_nested_registration_order_and_tied_weight_accumulation():
    p = nn.Parameter(2.)
    q = Parameter(3.)
    first = Scale(p)
    second = Scale(p)
    model = nn.Sequential(first, nn.Sequential(Scale(q), second), first)
    assert nn.Parameter is Parameter
    assert list(model.named_parameters()) == [("0.factor", p), ("1.0.factor", q)]
    assert list(model.parameters()) == [p, q]
    x = Tensor(5., requires_grad=True)
    y = model(x)
    y.backward()
    assert (y.item(), x.grad.item(), p.grad.item(), q.grad.item()) == (120, 24, 180, 40)
    assert list(model.state_dict()) == ["0.factor", "1.0.factor"]


def test_parameterless_modules_and_runtime_forward_dispatch():
    x = Tensor([-1, 0, 1], requires_grad=True)
    identity = nn.Sequential()
    assert identity(x) is x and list(identity.parameters()) == []
    identity.load_state_dict({})
    layer = nn.ReLU()
    assert layer.state_dict() == {}
    layer(x=x).backward(np.array([2, 3, 4], np.float32))
    np.testing.assert_array_equal(x.grad, np.array([0, 0, 4], np.float32), strict=True)
    with no_grad():
        assert not layer(x).requires_grad
    with pytest.raises(TypeError):
        nn.Sequential(x)
    with pytest.raises(TypeError):
        layer(1)


def test_explicit_registration_and_collisions():
    model = nn.Module()
    p = Parameter(1)
    model.register_parameter("first", p)
    model.add_module("child", Scale(Parameter(2)))
    model.register_parameter("last", Parameter(3))
    assert [name for name, _ in model.named_parameters()] == ["first", "child.factor", "last"]
    assert model.first is p
    for name in ("", "a.b", "first", "forward", "_members", "child"):
        with pytest.raises(ValueError):
            model.register_parameter(name, p)
        with pytest.raises(ValueError):
            model.add_module(name, nn.Module())
    with pytest.raises(TypeError):
        model.register_parameter(2, p)
    with pytest.raises(TypeError):
        model.register_parameter("wrong", Tensor(1, requires_grad=True))
    with pytest.raises(TypeError):
        model.add_module("wrong", p)
    with pytest.raises(AttributeError):
        model.first = Parameter(4)
    assert model.first is p


def test_cycle_rejection_preserves_shared_module_dag():
    a, b, c, shared = [nn.Module() for _ in range(4)]
    p = Parameter(5)
    shared.register_parameter("w", p)
    a.add_module("b", b)
    a.add_module("c", c)
    b.add_module("shared", shared)
    c.add_module("shared", shared)
    with pytest.raises(ValueError, match="cycle"):
        shared.add_module("loop", a)
    with pytest.raises(ValueError, match="cycle"):
        b.add_module("loop", b)
    assert not hasattr(shared, "loop") and not hasattr(b, "loop")
    assert list(a.named_parameters()) == [("b.shared.w", p)]


@pytest.mark.parametrize("init", ["xavier", "he"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_initialization_distribution_and_generator_consumption(init, dtype):
    rng = np.random.default_rng(243)
    oracle = np.random.default_rng(243)
    for bias in (True, False):
        layer = nn.Linear(np.int32(5), 7, rng=rng, dtype=dtype, init=init, bias=bias)
        if init == "xavier":
            limit = np.sqrt(6 / 12)
            expected = oracle.uniform(-limit, limit, size=(7, 5))
        else:
            expected = oracle.normal(0, np.sqrt(2 / 5), size=(7, 5))
        np.testing.assert_array_equal(layer.weight.numpy(), expected.astype(dtype), strict=True)
        assert layer.weight.version == 0
        if bias:
            np.testing.assert_array_equal(layer.bias.numpy(), np.zeros(7, dtype), strict=True)
        else:
            assert layer.bias is None and list(layer.parameters()) == [layer.weight]
    assert rng.random() == oracle.random()


@pytest.mark.parametrize("kwargs,error", [
    ({"in_features": 0}, ValueError), ({"out_features": -1}, ValueError),
    ({"in_features": True}, TypeError), ({"out_features": 2.5}, TypeError),
    ({"dtype": np.float16}, TypeError), ({"dtype": None}, TypeError),
    ({"rng": 3}, TypeError), ({"bias": 1}, TypeError), ({"init": "unknown"}, ValueError),
])
def test_invalid_linear_construction(kwargs, error):
    args = dict(in_features=2, out_features=3, rng=np.random.default_rng(4))
    with pytest.raises(error):
        nn.Linear(**(args | kwargs))


def test_linear_orientations_and_validation():
    layer = nn.Linear(2, 3, rng=np.random.default_rng(98), dtype=np.float64)
    w = np.array([[1., -3.], [2., 0.], [0., -4.]])
    b = np.array([2., -1., 3.])
    layer.load_state_dict({"bias": b, "weight": w})
    x = Tensor(np.arange(16.).reshape(2, 4, 2), requires_grad=True)
    y = layer(x)
    g = np.linspace(-1., 2., y.numpy().size).reshape(y.shape)
    np.testing.assert_allclose(y.numpy(), np.einsum("...i,oi->...o", x.numpy(), w) + b)
    y.backward(g)
    np.testing.assert_allclose(x.grad, np.einsum("...o,oi->...i", g, w))
    np.testing.assert_allclose(layer.weight.grad, np.einsum("abo,abi->oi", g, x.numpy()))
    np.testing.assert_allclose(layer.bias.grad, g.sum(axis=(0, 1)))
    with pytest.raises(ValueError):
        layer(Tensor(np.zeros((2, 1))))
    with pytest.raises(ValueError):
        layer(Tensor(np.float64(1)))
    with pytest.raises(TypeError):
        layer(Tensor(np.ones(2, np.float32)))
    with pytest.raises(TypeError):
        layer(np.ones(2))
    with pytest.raises(TypeError):
        nn.Linear(2, 3)


def test_state_roundtrip_with_aliases_stale_graph_and_owned_arrays():
    def model(value):
        shared = Parameter([value])
        return nn.Sequential(Scale(shared), Scale(shared), Scale(Parameter([value+1])))

    source, dest = model(2), model(5)
    state = source.state_dict()
    before = tuple(dest.parameters())
    old = dest(Tensor([1])).sum()
    old.backward(retain_graph=True)
    snapshot = before[0].detach()
    for version in (1, 2):
        dest.load_state_dict(MappingProxyType(state))
        assert tuple(dest.parameters()) == before
        assert all(p.version == version and p.grad is None for p in before)
        with pytest.raises(RuntimeError, match="stale"):
            old.backward()
    assert getattr(dest, "0").factor is getattr(dest, "1").factor
    assert snapshot.numpy()[0] == 5
    np.testing.assert_array_equal(dest(Tensor([2])).numpy(), source(Tensor([2])).numpy(), strict=True)
    state["0.factor"][:] = -88
    assert before[0].numpy()[0] == source.state_dict()["0.factor"][0] == 2


@pytest.mark.parametrize("fault,error", [
    ("missing", ValueError), ("extra", ValueError), ("shape", ValueError),
    ("dtype", TypeError), ("array", TypeError), ("masked", TypeError), ("mapping", TypeError),
])
def test_rejected_state_is_transactional_and_graph_remains_usable(fault, error):
    layer = nn.Linear(2, 1, rng=np.random.default_rng(5))
    y = layer(Tensor([1, 3])).sum()
    y.backward(retain_graph=True)
    before = [(p, p.numpy(), p.version, p.grad) for p in layer.parameters()]
    state = layer.state_dict()
    state["weight"].fill(99)
    if fault == "missing":
        del state["bias"]
    elif fault == "extra":
        state["extra"] = state["bias"]
    elif fault == "shape":
        state["bias"] = state["bias"].reshape(())
    elif fault == "dtype":
        state["bias"] = state["bias"].astype(np.float64)
    elif fault == "array":
        state["bias"] = [1]
    elif fault == "masked":
        state["bias"] = np.ma.asarray(state["bias"])
    else:
        state = list(state.items())
    with pytest.raises(error):
        layer.load_state_dict(state)
    for p, value, version, grad in before:
        assert p.version == version
        np.testing.assert_array_equal(p.numpy(), value, strict=True)
        np.testing.assert_array_equal(p.grad, grad, strict=True)
    y.backward()
    for p, _, _, grad in before:
        np.testing.assert_array_equal(p.grad, 2 * grad, strict=True)
