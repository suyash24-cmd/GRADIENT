import numpy as np
import pytest

from gradient import Parameter, Tensor


@pytest.mark.parametrize("number", [4, -0.25])
def test_python_scalars(number):
    tensor = Tensor(number)
    assert tensor.shape == ()
    assert tensor.ndim == 0
    assert tensor.dtype == np.float32
    assert tensor.item() == number
    assert isinstance(tensor.item(), float)
    assert tensor.is_leaf and not tensor.requires_grad and tensor.grad is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(), (4,), (3, 2), (2, 1, 3, 4), (0,), (2, 0, 3)])
def test_array_construction(shape, dtype):
    data = np.arange(np.prod(shape, dtype=int), dtype=dtype).reshape(shape)
    tensor = Tensor(data, requires_grad=True)
    assert (tensor.shape, tensor.ndim, tensor.dtype) == (shape, len(shape), data.dtype)
    assert tensor.is_leaf and tensor.requires_grad and tensor.grad is None
    np.testing.assert_array_equal(tensor.numpy(), data, strict=True)
    if shape:
        with pytest.raises(ValueError, match="shape"):
            tensor.item()


def test_single_element_vector_is_not_a_scalar():
    with pytest.raises(ValueError, match="shape"):
        Tensor([1]).item()


def test_numpy_scalar_preserves_precision():
    value = np.float64(1 + 2**-40)
    assert Tensor(value).dtype == np.float64
    assert Tensor(value).item() == value


def test_sequences_and_explicit_conversions():
    tensor = Tensor([(1, 2), range(3, 5)])
    np.testing.assert_array_equal(tensor.numpy(), np.array([[1, 2], [3, 4]], np.float32), strict=True)
    assert Tensor([[], []]).shape == (2, 0)
    for source in (np.array([1, 2], np.int16), np.array([1, 2], np.float16), [1, 2]):
        converted = Tensor(source, dtype="float64")
        np.testing.assert_array_equal(converted.numpy(), np.array([1, 2], np.float64), strict=True)


@pytest.mark.parametrize("dtype", [np.float16, np.int32, np.uint8, np.bool_, np.complex128, object])
def test_unsupported_requested_dtype(dtype):
    with pytest.raises(TypeError, match="dtype"):
        Tensor([2], dtype=dtype)


@pytest.mark.parametrize("dtype", [np.int64, np.float16, np.uint32])
def test_typed_inputs_need_explicit_conversion(dtype):
    for data in (np.array(1, dtype=dtype), dtype(1)):
        with pytest.raises(TypeError, match="dtype"):
            Tensor(data)


@pytest.mark.parametrize(
    "data",
    [True, np.bool_(True), [1, False], [[1], [np.bool_(False)]], 1j,
     np.array([1 + 0j]), np.array([1.0], dtype=object), np.array([True]),
     np.array(["1"]), np.timedelta64(1, "D"), None, {1, 2}, "2", b"2",
     np.ma.array([1.0, 2.0], mask=[False, True])],
)
def test_invalid_data_even_with_explicit_dtype(data):
    with pytest.raises(TypeError, match="Tensor"):
        Tensor(data, dtype=np.float32)


def test_ragged_and_recursive_sequences():
    with pytest.raises(ValueError, match="rectangular"):
        Tensor([[1], [2, 3]])
    recursive = []
    recursive.append(recursive)
    with pytest.raises(ValueError, match="rectangular"):
        Tensor(recursive)


@pytest.mark.parametrize("flag", [1, None, "yes", np.array(True)])
def test_tracking_requires_a_boolean(flag):
    with pytest.raises(TypeError, match="requires_grad"):
        Tensor(1, requires_grad=flag)
    assert Tensor(1, requires_grad=np.bool_(True)).requires_grad is True


@pytest.mark.parametrize("attr", ["shape", "ndim", "dtype", "requires_grad", "is_leaf", "grad", "version"])
def test_metadata_is_read_only(attr):
    with pytest.raises(AttributeError):
        setattr(Parameter(1.0), attr, None)


@pytest.mark.parametrize("layout", ["transpose", "reversed", "fortran", "broadcast", "readonly"])
def test_private_storage_for_external_arrays(layout):
    base = np.arange(12, dtype=np.float64).reshape(3, 4)
    views = {
        "transpose": base.T,
        "reversed": base[:, ::-2],
        "fortran": np.asfortranarray(base),
        "broadcast": np.broadcast_to(base[0], (2, 4)),
        "readonly": base.view(),
    }
    source = views[layout]
    if layout == "readonly":
        source.flags.writeable = False
    expected = source.copy()
    tensor = Tensor(source)
    assert not np.shares_memory(tensor._data, source)
    assert not tensor._data.flags.writeable
    base.fill(-10)
    if source.flags.writeable:
        source.fill(-20)
    exported = tensor.numpy()
    exported.fill(-30)
    np.testing.assert_array_equal(tensor.numpy(), expected, strict=True)


def test_independent_scalar_exports():
    original = np.array(-1.0)
    tensor = Tensor(original)
    first = tensor.numpy()
    original[...] = 2
    first[...] = 3
    assert type(first) is np.ndarray and first.shape == ()
    assert tensor.item() == -1


@pytest.mark.parametrize("factory", [lambda: Tensor([2, 3], requires_grad=True), lambda: Parameter([2, 3])])
def test_leaf_gradient_ownership_and_reset(factory):
    leaf = factory()
    leaf.zero_grad()
    assert leaf.grad is None
    contribution = np.array([1, 0], np.float32)
    leaf._set_grad(contribution)
    contribution[0] = -10
    exported = leaf.grad
    exported[0] = -20
    np.testing.assert_array_equal(leaf.grad, np.array([1, 0], np.float32), strict=True)
    leaf.zero_grad()
    leaf.zero_grad()
    assert leaf.grad is None
    np.testing.assert_array_equal(leaf.numpy(), [2, 3])


def test_constant_gradient_stays_absent():
    leaf = Tensor(1)
    with pytest.raises(RuntimeError, match="tracked"):
        leaf._set_grad(np.array(0, np.float32))
    leaf.zero_grad()
    assert leaf.grad is None


def test_parameter_identity_version_and_storage_snapshots():
    initial = np.array([2, 3], dtype=np.float64)
    param = Parameter(initial)
    lookup = {param: "weight"}
    alias = param
    initial.fill(0)
    old_storage = param._data
    param._set_grad(np.array([4, 5], np.float64))
    assert param.is_leaf and param.requires_grad and param.version == 0
    replacement = np.array([6, 7], np.float64)
    param._replace_data(replacement)
    replacement.fill(0)
    assert alias is param and alias.version == 1 and lookup[param] == "weight"
    np.testing.assert_array_equal(old_storage, [2, 3])
    np.testing.assert_array_equal(alias.numpy(), [6, 7])
    np.testing.assert_array_equal(param.grad, [4, 5])
    assert not param._data.flags.writeable
    param._replace_data(param.numpy())
    assert param.version == 2
    param.zero_grad()
    assert param.version == 2 and param.grad is None


@pytest.mark.parametrize("method", ["_replace_data", "_set_grad"])
@pytest.mark.parametrize(
    ("bad", "error"),
    [(np.array([1], np.float64), ValueError), (np.array([1, 2], np.float32), TypeError),
     ([1, 2], TypeError), (np.ma.array([1, 2], dtype=np.float64), TypeError)],
)
def test_failed_updates_preserve_state(method, bad, error):
    param = Parameter([2, 3], dtype=np.float64)
    param._set_grad(np.array([4, 5], np.float64))
    with pytest.raises(error):
        getattr(param, method)(bad)
    assert param.version == 0
    np.testing.assert_array_equal(param.numpy(), [2, 3])
    np.testing.assert_array_equal(param.grad, [4, 5])
