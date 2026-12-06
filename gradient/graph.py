"""Render an immutable view of an eager computation as standalone SVG."""

from xml.etree import ElementTree as ET

from . import autograd
from .tensor import Parameter, Tensor

__all__ = ["to_svg"]


def _text(parent, x, y, value):
    # XML 1.0 excludes control characters even inside escaped text.
    s = str(value)
    text = ET.SubElement(parent, "text", {"x": str(x), "y": str(y)})
    text.text = "".join(c if c in "\t\n\r" or 32 <= ord(c) <= 0xd7ff or 0xe000 <= ord(c) <= 0xfffd
                        or 0x10000 <= ord(c) <= 0x10ffff else "�" for c in s)


def _label(node):
    if node._record is not None:
        role, name = "operation", node._record.name
    elif isinstance(node, Parameter):
        role = name = "parameter"
    elif node.requires_grad:
        role = name = "tracked leaf"
    else:
        role = name = "constant"
    lines = [name, f"{node.shape}  {node.dtype}"]
    if node.ndim == 0:
        lines.append(f"value {node.item():.6g}")
    if node.is_leaf and node._grad is not None:
        g = node._grad
        preview = ", ".join(f"{v:.5g}" for v in g.flat[:3])
        lines.append("grad " + (preview if g.ndim == 0 else "[" + preview + (", …" if g.size > 3 else "") + "]"))
    return role, lines


def to_svg(output):
    """Render all live operand slots. Released and stale histories raise as in backward."""
    if not isinstance(output, Tensor):
        raise TypeError("to_svg expects a Tensor")
    nodes = autograd._postorder(output, include_constants=True)
    indexes = {id(node): i for i, node in enumerate(nodes)}
    operands = [[indexes[id(p)] for p in node._record.parents] if node._record is not None else []
                for node in nodes]
    levels = [0] * len(nodes)
    for i in reversed(range(len(nodes))):
        for parent in operands[i]:
            levels[parent] = max(levels[parent], levels[i] + 1)
    depth = max(levels)
    rows, positions = {}, []
    labels = [_label(n) for n in nodes]
    width = max(150, 8 * max(len(line) + (9 if nodes[i] is output and j == 0 else 0)
                           for i, (_, lines) in enumerate(labels) for j, line in enumerate(lines)) + 22)
    height, gap = 82, 76
    for level in levels:
        col = depth - level
        row = rows.get(col, 0)
        positions.append((14 + col*(width+gap), 14 + row*(height+28)))
        rows[col] = row + 1
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                     viewBox=f"0 0 {28+(depth+1)*width+depth*gap} {28+max(rows.values())*(height+28)-28}",
                     attrib={"font-family": "monospace", "font-size": "12", "role": "img"})
    ET.SubElement(svg, "title").text = "GRADIENT computation graph"
    marker = ET.SubElement(ET.SubElement(svg, "defs"), "marker", id="arrow", markerWidth="8",
                           markerHeight="8", refX="7", refY="4", orient="auto")
    ET.SubElement(marker, "path", d="M0,1 L7,4 L0,7", fill="#476076")
    for i, parents in enumerate(operands):
        x, y = positions[i]
        for slot, parent in enumerate(parents):
            px, py = positions[parent]
            sx, sy = px + width, py + height/2
            ey = y + (slot+1)*height/(len(parents)+1)
            edge = ET.SubElement(svg, "g", {"class": "edge", "data-source": f"n{parent}",
                                            "data-target": f"n{i}", "data-slot": str(slot)})
            ET.SubElement(edge, "path", d=f"M{sx},{sy} C{sx+32},{sy} {x-32},{ey} {x},{ey}",
                          fill="none", stroke="#476076", attrib={"marker-end": "url(#arrow)"})
            _text(edge, x-24, ey-3, slot)
    colors = {"constant": "#eef1f3", "parameter": "#ffecd6", "tracked leaf": "#e1f2e8", "operation": "#e1effb"}
    for i, node in enumerate(nodes):
        x, y = positions[i]
        role, lines = labels[i]
        group = ET.SubElement(svg, "g", {"id": f"n{i}", "class": "node", "data-kind": role,
                                         "data-output": str(node is output).lower()})
        ET.SubElement(group, "rect", x=str(x), y=str(y), width=str(width), height=str(height), rx="6",
                      fill=colors[role], stroke="#23405a", attrib={"stroke-width": "3" if node is output else "1"})
        for j, line in enumerate(lines):
            _text(group, x+9, y+17+j*17, line + (" · output" if j == 0 and node is output else ""))
    return ET.tostring(svg, encoding="unicode")
