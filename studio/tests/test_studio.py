"""Offline Studio integration, numerical provenance and lifecycle tests."""
from contextlib import closing
from dataclasses import asdict
import gc
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
import weakref
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from gradient import Tensor, nn, no_grad
from studio.server import StudioServer
from studio.services import ASSETS, Digits, asset, diagram
from studio.training import Config, Experiment, Lab

ROOT = ASSETS.parents[1]
DEFAULT = asdict(Config())

@pytest.fixture
def http():
    with StudioServer(0) as app:
        assert app.server_address[0] == "127.0.0.1"
        thread = Thread(target=app.serve_forever, kwargs={"poll_interval":.02})
        thread.start()
        def request(path, obj=None, *, raw=None, headers=None):
            post = obj is not None or raw is not None
            opts = {"Origin":f"http://127.0.0.1:{app.server_port}", "Content-Type":"application/json"} if post else {}
            opts.update(headers or {})
            body = raw if raw is not None else json.dumps(obj) if post else None
            with closing(HTTPConnection("127.0.0.1", app.server_port, timeout=4)) as conn:
                conn.request("POST" if post else "GET", path, body=body, headers=opts)
                res = conn.getresponse()
                content = res.read()
                return res.status, (json.loads(content) if res.headers.get_content_type()=="application/json" else content)
        try:
            yield request
        finally:
            app.shutdown()
            thread.join(3)
            assert not thread.is_alive()


def eventually(http, predicate):
    end = monotonic()+8
    while monotonic()<end:
        _, s = http("/api/state")
        if predicate(s): return s
        sleep(.005)
    pytest.fail(f"Timed out waiting for state; last state {s['status']}")


@pytest.mark.parametrize("path",["/","/studio.css","/app.js","/plots.js","/views.js","/mark.svg","/api/runtime",
    "/api/state","/api/digits","/api/benchmarks","/api/optimizers"])
def test_routes(http,path):
    code,content=http(path)
    assert code==200 and content


@pytest.mark.parametrize("change",[
    {"layers":4},{"width":65},{"width":True},{"batch":0},{"epochs":201},{"seed":-1},
    {"lr":float("nan")},{"noise":float("inf")},{"optimizer":"unknown"},{"dataset":[]},{"extra":1}])
def test_invalid_configs(change):
    with pytest.raises(ValueError): Config.parse(DEFAULT|change)


@pytest.mark.parametrize("path,kwargs,code",[
    ("/no-such-file",{},404),("/api/state",{"headers":{"Host":"example.invalid"}},403),
    ("/api/start",{"obj":DEFAULT,"headers":{"Origin":"null"}},403),
    ("/api/start",{"obj":{}},400),("/api/reset",{"obj":{"unknown":1}},400),
    ("/api/preview",{"raw":b'{"width":3,"width":4}'},400),
    ("/api/infer",{"raw":b"{bad"},400),("/api/start",{"raw":b" "*4097},413),
    ("/api/reset",{"obj":{},"headers":{"Content-Type":"text/plain"}},415)])
def test_request_contracts(http,path,kwargs,code):
    assert http(path,**kwargs)[0]==code


@pytest.mark.parametrize("dataset",["moons","xor","linear"])
def test_deterministic_preview(dataset):
    c=Config(dataset=dataset)
    a=Experiment(c).initial()
    assert a==Experiment(c).initial()
    assert len(a["points"])==480 and len(a["boundary"])==64**2
    assert a["train_count"]+a["validation_count"]==480


@pytest.mark.parametrize("opt",["SGD","Momentum","Adam","AdamW"])
def test_http_training_matches_public_api(http,opt):
    cfg=DEFAULT|dict(dataset="linear",epochs=4, optimizer=opt, lr=.02,batch=64)
    code,initial=http("/api/start",cfg)
    assert code==200
    end=eventually(http,lambda s:s["status"]=="complete")
    exp=Experiment(Config.parse(cfg))
    from gradient import data
    for _ in range(4):
        for x,y in data.batches(exp.x[:384],exp.y[:384],batch_size=64,shuffle=True,rng=exp.order):
            exp.opt.zero_grad()
            loss=nn.functional.cross_entropy(exp.model(Tensor(x)),y)
            loss.backward()
            exp.opt.step()
    assert end["history"][-1]==exp.evaluate(4) and end["boundary"]==exp.boundary()
    assert end["history"][-1]["loss"]<initial["history"][0]["loss"]
    assert end["seconds"]>0 and end["batch"]==end["batches"]==6


def test_boundaries_and_reset(http):
    cfg=DEFAULT|dict(epochs=180,batch=8)
    http("/api/start",cfg)
    eventually(http,lambda s:s["batch"]>=1)
    assert http("/api/start",cfg)[0]==409
    assert http("/api/preview",cfg)[0]==409
    assert http("/api/pause",{})[0]==200
    paused=eventually(http,lambda s:s["status"]=="paused")
    sleep(.035)
    assert http("/api/state")[1]==paused
    assert http("/api/resume",{})[0]==200
    eventually(http,lambda s:s["seconds"]>paused["seconds"])
    assert http("/api/stop",{})[0]==200
    eventually(http,lambda s:s["status"]=="stopped")
    assert http("/api/resume",{})[0]==409
    ready=http("/api/reset",{})[1]
    assert ready["epoch"]==ready["seconds"]==0 and ready["config"]==cfg and ready["status"]=="ready"
    assert http("/api/reference",{})[1]==asset("reference.json")
    # Reset while paused joins the old worker before publishing the reference.
    http("/api/start",cfg)
    http("/api/pause",{})
    eventually(http,lambda s:s["status"]=="paused")
    assert http("/api/reset",{})[1]["status"]=="ready"


def test_close_releases_job_and_activations(monkeypatch):
    refs=[]
    forward=nn.Linear.forward
    def observe(self,x):
        out=forward(self,x)
        if out.requires_grad: refs.append(weakref.ref(out))
        return out
    monkeypatch.setattr(nn.Linear,"forward",observe)
    lab=Lab({})
    lab.configure(Config(epochs=2),True)
    lab.thread.join(5)
    assert lab.snapshot()["status"]=="complete"
    lab.close()
    gc.collect()
    assert refs and all(ref() is None for ref in refs)


@pytest.mark.parametrize("pixels",[[0]*63,[17]*64,[True]*64,[.5]*64,None])
def test_bad_pixels(http,pixels):
    assert http("/api/infer",{"pixels":pixels})[0]==400


def test_digit_probabilities(http):
    service=Digits()
    for sample in service.info["samples"]:
        code,got=http("/api/infer",{"pixels":sample["pixels"]})
        with no_grad():
            inp=np.array(sample["pixels"],dtype=np.float32).reshape(1,64)/16
            logits=service.model(Tensor(inp)).numpy().astype(np.float64)[0]
        p=np.exp(logits-logits.max());p/=p.sum()
        assert code==200 and got["prediction"]==int(p.argmax())
        np.testing.assert_allclose(got["probabilities"],p,atol=1e-14)
        assert abs(sum(got["probabilities"])-1)<1e-12


@pytest.mark.parametrize("name,nodes,edges",[("shared-scalar",4,6),("branched-tensor",7,8),("mlp-loss",13,12)])
def test_real_graphs(http,name,nodes,edges):
    code,raw=http("/api/graph/"+name)
    assert code==200 and raw.decode()==diagram(name)
    root=ET.fromstring(raw)
    assert len(root.findall('{*}g[@class="node"]'))==nodes
    links=root.findall('{*}g[@class="edge"]')
    assert len(links)==edges
    assert all("data-slot" in e.attrib for e in links)
    if name=="shared-scalar":
        assert b"grad 114" in raw
        assert len({(e.get("data-source"),e.get("data-target")) for e in links})<edges
    assert http("/api/graph/"+name)[1]==raw


def test_release_data_integrity():
    for line in (ASSETS/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split()
        assert sha256((ASSETS/name).read_bytes()).hexdigest()==digest
    b=asset("benchmarks.json")
    r=[x for x in b["timing"] if x["case"]=="large" and x["dtype"]=="float32" and x["scope"]=="backward"]
    assert {x["backend"]:round(float(x["median_us"])/1000,2) for x in r if x["backend"] in ("a7","a8")}=={"a7":34.32,"a8":30.21}
    assert [round(float(v["traced_mib"]),2) for v in b["allocation"]]==[23.75,9.25]
    assert all(len(v)>2 and v[-1][0]==1000 for v in b["traces"].values())
    study=asset("optimizers.json")["runs"]
    assert len(study)==4 and all(len(r["history"])==21 for r in study)

def test_widest_configuration_and_bounded_preview():
    c=Config.parse(DEFAULT|dict(layers=3,width=64,batch=8,epochs=200,seed=2**32-1))
    s=Experiment(c).initial()
    assert s["parameters"]==(2+1)*64+2*(64+1)*64+(64+1)*2
    assert len(s["boundary"])==4096 and len(s["history"])==1
    assert Experiment(Config(layers=0)).initial()["parameters"]==6


def test_shutdown_while_paused():
    lab=Lab({})
    lab.configure(Config(epochs=200,batch=8),True)
    lab.control("pause")
    with lab.cv:
        assert lab.cv.wait_for(lambda:lab.state["status"]=="paused",timeout=4)
    lab.close()
    assert not lab.thread.is_alive() and lab.snapshot()["status"]=="stopped"
