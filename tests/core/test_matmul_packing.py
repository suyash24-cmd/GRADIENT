import numpy as np
import pytest

from gradient import Parameter, Tensor, _ops


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tracked", [(True,True), (False,True), (True,False)])
def test_packed_asymmetric_matmul(dtype, tracked, monkeypatch):
    # Force the packing branch for float32, with a missing leading batch axis
    # and genuinely strided views. Float64 continues to use the original VJP.
    monkeypatch.setattr(_ops, "_MATMUL_PACK_THRESHOLD", 1)
    rng = np.random.default_rng(724)
    a = rng.normal(size=(5,1,4,3)).astype(dtype)
    b = rng.normal(size=(7,2,4)).astype(dtype)
    x,y = [Tensor(v,requires_grad=flag) for v,flag in zip((a,b),tracked)]
    z = x.permute((0,1,3,2)) @ y.permute((0,2,1))
    seed = rng.normal(size=z.shape).astype(dtype)
    da = np.einsum("ijmn,jnk->ikm",seed,b,dtype="d")[:,None]
    db = np.einsum("ijmn,ikm->jnk",seed,a[:,0],dtype="d")
    z.backward(seed,retain_graph=True)
    for leaf,expected,flag in zip((x,y),(da,db),tracked):
        if flag:
            assert leaf.grad.shape==leaf.shape and leaf.grad.dtype==dtype
            np.testing.assert_allclose(leaf.grad,expected.astype(dtype),rtol=1e-8,atol=1e-10)
        else:
            assert leaf.grad is None
    z.backward(-seed)
    for leaf in (x,y):
        if leaf.requires_grad:
            np.testing.assert_array_equal(leaf.grad, np.zeros(leaf.shape,dtype),strict=True)


@pytest.mark.parametrize("left", [True,False])
def test_packed_cancellation_and_subnormal(left,monkeypatch):
    monkeypatch.setattr(_ops,"_MATMUL_PACK_THRESHOLD",1)
    tiny=np.nextafter(np.float32(0),np.float32(1))
    coeff=np.array([2,2,.25,.25,.25,.25],np.float32)
    x=Parameter(np.ones((3,1,1,1),np.float32))
    c=Tensor(coeff.reshape(6,1,1))
    y=x@c if left else c@x
    seed=np.broadcast_to(np.array([2e38,-2e38,tiny,tiny,tiny,tiny],np.float32)[None,:,None,None],y.shape)
    # Separate the cancellation rows from subnormal rows, avoiding dependence
    # on summation order between operands with enormously different magnitude.
    for weights,expected in [(np.where(abs(seed)>1,seed,0),0), (np.where(abs(seed)<1,seed,0),tiny)]:
        x.zero_grad()
        with np.errstate(over="raise",invalid="raise"):
            y.backward(weights,retain_graph=True)
        np.testing.assert_array_equal(x.grad,np.full(x.shape,expected,np.float32),strict=True)


def test_interleaved_batch_axes_and_shared_axis_fallback(monkeypatch):
    monkeypatch.setattr(_ops, "_MATMUL_PACK_THRESHOLD", 1)
    rng = np.random.default_rng(7)
    for bshape in [(1,4,1,5,2), (2,4,1,5,2)]:
        a = rng.normal(size=(2,1,3,2,5)).astype(np.float32)
        b = rng.normal(size=bshape).astype(np.float32)
        x,y = Parameter(a), Parameter(b)
        out = x @ y
        g = rng.normal(size=out.shape).astype(np.float32)
        out.backward(g)
        wide = g.astype(np.float64)
        raw_a = wide @ b.astype(np.float64).swapaxes(-1,-2)
        raw_b = a.astype(np.float64).swapaxes(-1,-2) @ wide
        gb = raw_b.sum(axis=2,keepdims=True)
        if bshape[0] == 1:
            gb = gb.sum(axis=0,keepdims=True)
        for leaf,ref in [(x,raw_a.sum(axis=1,keepdims=True)), (y,gb)]:
            assert leaf.grad.shape == leaf.shape and leaf.grad.dtype == np.float32
            np.testing.assert_allclose(leaf.grad,ref.astype(np.float32),rtol=1e-7,atol=1e-10)
