import numpy as np
import pytest

from gradient import Tensor, data, nn


def test_batch_order_and_alignment():
    y = np.arange(15)
    x = np.stack([y, y + 1], axis=1)[::-1]
    y = y[::-1]
    rng = np.random.default_rng(49)
    oracle = np.random.default_rng(49)
    for shuffle in (False, True, True):
        result = list(data.batches(x, y, batch_size=4, shuffle=shuffle, rng=rng))
        assert [len(a) for a, _ in result] == [4, 4, 4, 3]
        order = oracle.permutation(15) if shuffle else np.arange(15)
        np.testing.assert_array_equal(np.concatenate([b for _, b in result]), y[order])
        np.testing.assert_array_equal(np.concatenate([a for a, _ in result]), x[order])
        if not shuffle:
            assert np.shares_memory(x, result[0][0])
    assert list(data.batches(x[:0], y[:0], batch_size=3, shuffle=True, rng=rng)) == []


@pytest.mark.parametrize("x,y,n,s,r", [(1,[2],2,False,3), ([],[0],2,False,3),
                                      ([1],[0],0,False,3), ([1],[0],True,False,3),
                                      ([1],[0],2,1,3), ([1],[0],2,True,None)])
def test_invalid_batches(x, y, n, s, r):
    with pytest.raises((TypeError, ValueError)):
        list(data.batches(np.asarray(x), np.asarray(y), batch_size=n, shuffle=s,
                          rng=np.random.default_rng(r) if r is not None else r))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_uneven_microbatches_match_full_gradient(dtype):
    rng = np.random.default_rng(71)
    model = nn.Linear(3, 4, rng=rng, dtype=dtype)
    x = rng.normal(size=(7, 3)).astype(dtype)
    y = rng.integers(4, size=7)
    full = nn.functional.cross_entropy(model(Tensor(x)), y)
    full.backward()
    grads = [p.grad for p in model.parameters()]
    for p in model.parameters():
        p.zero_grad()
    total = 0.
    for a, b in data.batches(x, y, batch_size=3, shuffle=False, rng=rng):
        loss = nn.functional.cross_entropy(model(Tensor(a)), b)
        loss.backward(len(b) / len(y))
        total += loss.item() * len(b)
    atol = 2e-7 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(total/len(y), full.item(), atol=atol, rtol=0)
    for p, ref in zip(model.parameters(), grads):
        np.testing.assert_allclose(p.grad, ref, atol=atol, rtol=0)
