"""Supplemental isolated diagnostics for ownership, widening and Adam allocation."""
import json
from time import perf_counter_ns
import tracemalloc

import numpy as np
from gradient import Tensor
from workload import Work


def diagnostics():
    records=[]
    rng=np.random.default_rng(3500)
    for n in (64,256):
        a,b,g=[rng.normal(size=(n,n)).astype(np.float32) for _ in range(3)]
        aw,bw,gw=[v.astype(np.float64) for v in (a,b,g)]
        x=Tensor(a)
        def owned():
            return Tensor(a)
        def export():
            return x.numpy()
        def native():
            return g @ b.T, a.T @ g
        def wide():
            u=g.astype(np.float64)
            return (u @ b.T.astype(np.float64)).astype(np.float32), (a.T.astype(np.float64) @ u).astype(np.float32)
        def precast():
            return (gw @ bw.T).astype(np.float32), (aw.T @ gw).astype(np.float32)
        # Native float32 sums accumulate rounding; the two wide evaluations must coincide.
        for v,w in zip(wide(),precast()):
            np.testing.assert_array_equal(v,w)
        assert not np.shares_memory(x._data,a) and not np.shares_memory(x._data,export())
        for name,fn,loops in [("owned_input_copy",owned,16),("public_export_copy",export,16),
                              ("native_manual_vjps",native,1),("wide_manual_vjps",wide,1),
                              ("precast_manual_vjps",precast,1)]:
            ns=[]
            for i in range(25):
                t=perf_counter_ns()
                for _ in range(loops):
                    value=fn()
                ns.append(perf_counter_ns()-t)
            records.append(dict(n=n,case=name,loops=loops,samples_ns=ns[5:],warmups_ns=ns[:5]))
    w=Work("gradient","mlp32","float32")
    w.optimizer()
    w.step()
    tracemalloc.start()
    w.opt.step()
    peak=tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"timing":records,"warm_adam_step_traced_peak":peak,
            "gradient_bytes":sum(p._grad.nbytes for p in w.params),
            "adam_moment_bytes":sum(v.nbytes for s in w.opt._state.values() for v in s.values() if isinstance(v,np.ndarray))}


if __name__=="__main__":
    print(json.dumps(diagnostics()))
