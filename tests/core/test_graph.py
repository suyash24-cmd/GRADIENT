from dataclasses import replace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from gradient import Parameter, Tensor, graph, no_grad

NS = {"s": "http://www.w3.org/2000/svg"}


def groups(root, cls):
    return root.findall(f"s:g[@class='{cls}']", NS)


def test_shared_nodes_slots_and_no_mutation():
    x = Parameter(3)
    a = x*x
    out = a*a + a
    out.backward(retain_graph=True)
    record = a._record
    svg = graph.to_svg(out)
    root = ET.fromstring(svg)
    assert svg == graph.to_svg(out)
    assert len(groups(root, "node")) == 4
    edges = groups(root, "edge")
    assert len(edges) == 6
    assert [(e.get("data-source"), e.get("data-slot")) for e in edges[:2]] == [("n0", "0"), ("n0", "1")]
    assert sum(n.get("data-output") == "true" for n in groups(root, "node")) == 1
    assert "grad 114" in svg and "value 90" in svg and "float32" in svg
    assert a._record is record and x.grad.item() == 114
    out.backward()
    assert x.grad.item() == 228
    with pytest.raises(RuntimeError, match="released"):
        graph.to_svg(out)


def test_constants_untracked_stale_and_escaped_text():
    x = Parameter(3)
    with no_grad():
        c = x*x
    assert groups(ET.fromstring(graph.to_svg(c)), "node")[0].get("data-kind") == "constant"
    out = x + c
    out._record = replace(out._record, name="sum <x&y>")
    root = ET.fromstring(graph.to_svg(out))
    assert "sum <x&y> · output" in list(root.itertext())
    assert {n.get("data-kind") for n in groups(root,"node")} == {"operation","constant","parameter"}
    x._replace_data(np.array(4, np.float32))
    with pytest.raises(RuntimeError, match="stale"):
        graph.to_svg(out)
    with pytest.raises(TypeError):
        graph.to_svg(3)


def test_iterative_10000_operation_svg():
    x = Tensor(1., requires_grad=True)
    y = x
    for _ in range(10_000):
        y = -y
    root = ET.fromstring(graph.to_svg(y))
    assert len(groups(root, "node")) == 10_001 and len(groups(root, "edge")) == 10_000
    assert groups(root,"node")[0].get("data-kind") == "tracked leaf"
    y.backward()
    assert x.grad.item() == 1
