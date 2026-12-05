"""Validate comparability and render measured histories and predictions as SVG."""

import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

COLORS = ["#185e8c", "#c05118", "#28764b", "#8f4985"]


def read_json(path):
    return json.loads(path.read_text())


def write_svg(path, title, width, height, elements):
    header = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">'
              f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>'
              '<g font-family="sans-serif" fill="#203042">')
    path.write_text(header + "\n".join(elements) + "</g></svg>\n")


def label(x, y, s, size=13, align="start"):
    return f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}">{escape(str(s))}</text>'


def curves(path, title, series, metrics):
    items = [label(36, 30, title, 21)]
    for n, (name, _) in enumerate(series):
        x = 80 + 170*n
        items.extend([f'<rect x="{x}" y="49" width="20" height="3" fill="{COLORS[n]}"/>', label(x+25, 55, name)])
    for k, (heading, fields, fraction) in enumerate(metrics):
        left, top, width, height = 68 + 426*k, 97, 341, 188
        items.append(label(left, 85, heading, 15))
        vals = [[float(row[field]) for row in rows] for (_, rows), field in zip(series, fields, strict=True)]
        ceiling = 1 if fraction else max(max(v) for v in vals) * 1.04
        last = len(vals[0]) - 1
        for scale in (0, .25, .5, .75, 1):
            y = top + height*(1-scale)
            items.append(f'<path d="M{left} {y}h{width}" stroke="#d7dce0"/>')
            tick = f"{scale:.0%}" if fraction else f"{scale*ceiling:.2f}"
            items.append(label(left-7, y+4, tick, 12, "end"))
        for t in (0, last//2, last):
            items.append(label(left+width*t/last, top+height+18, t, 12, "middle"))
        items.append(label(left+width/2, top+height+39, "Epoch", 12, "middle"))
        for n, v in enumerate(vals):
            points = " ".join(f"{left+width*j/last:.2f},{top+height*(1-a/ceiling):.2f}" for j,a in enumerate(v))
            items.append(f'<polyline points="{points}" stroke="{COLORS[n]}" stroke-width="2.5" fill="none"/>')
    write_svg(path, title, 890, 335, items)


def boundary(path, raw):
    with np.load(raw) as z:
        gx, gy, pred, x, labels = (z[k] for k in ("gx", "gy", "predicted_class", "points", "labels"))
    # One horizontal run per contiguous region in a sampled grid row.
    l, t, w, h = 64, 69, 600, 352
    items = [label(l, 27, "Two moons · trained decision regions", 21),
             label(l, 50, "Background = predicted class. Circles = held-out labels (blue 0, orange 1).")]
    for j, row in enumerate(pred):
        starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1, len(row)]
        for a, b in zip(starts, starts[1:]):
            color = ["#dcecf6", "#ffe5cc"][row[a]]
            items.append(f'<rect x="{l+a*w/len(row):.3f}" y="{t+(len(gy)-1-j)*h/len(gy):.3f}" '
                         f'width="{(b-a)*w/len(row)+.05:.3f}" height="{h/len(gy)+.05:.3f}" fill="{color}"/>')
    def position(value, grid):
        return ((value-grid[0])/(grid[-1]-grid[0])*(len(grid)-1) + .5)/len(grid)
    for (a, b), cls in zip(x, labels):
        items.append(f'<circle cx="{l+w*position(a,gx):.2f}" cy="{t+h*(1-position(b,gy)):.2f}" '
                     f'r="3.3" fill="{COLORS[cls]}" stroke="white" stroke-width=".7"/>')
    for tick in (-1,0,1,2):
        items.append(label(l+w*position(tick,gx), t+h+20, tick, 12, "middle"))
    for tick in (0, .5, 1):
        items.append(label(l-8, t+h*(1-position(tick,gy))+4, tick, 12, "end"))
    items.extend([label(l+w/2,t+h+43,"Feature 1",13,"middle"), label(5,t-5,"Feature 2",12)])
    write_svg(path, "Two moons decision regions", 700, 480, items)


def load_history(directory):
    with (directory / "history.csv").open() as f:
        return list(csv.DictReader(f))


def check_control(paths):
    configs = [read_json(p / "config.json") for p in paths]
    for key in ("initial_weights_sha256", "data_sha256", "batch_size", "widths", "dtype", "epochs"):
        assert all(c[key] == configs[0][key] for c in configs)
    orders = [[r["order_sha256"] for r in load_history(p)] for p in paths]
    assert all(seq == orders[0] for seq in orders)
    for p in paths[1:]:
        with np.load(paths[0] / "split.npz") as a, np.load(p / "split.npz") as b:
            for key in a:
                np.testing.assert_array_equal(a[key], b[key], strict=True)


def summarize(root):
    study = ["sgd", "momentum", "adam", "adamw"]
    pair = [root/"pair-gradient", root/"pair-torch"]
    check_control([root/("study-" + name) for name in study])
    check_control(pair)
    assert read_json(pair[0]/"config.json")["optimizer"] == read_json(pair[1]/"config.json")["optimizer"]
    errors = {}
    with np.load(pair[0]/"trace.npz") as a, np.load(pair[1]/"trace.npz") as b:
        assert set(a) == set(b)
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=1e-8)
            errors[key] = float(np.max(np.abs(a[key]-b[key])))
    (root/"paired-errors.json").write_text(json.dumps(errors, indent=2)+"\n")
    fields = ["job","steps","train_loss","train_accuracy","val_loss","val_accuracy","test_loss",
              "test_accuracy","training_seconds","epochs_with_evaluation_seconds","process_peak_rss_mib"]
    with (root/"comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for path in sorted(root.glob("*/results.json")):
            r = read_json(path)
            c = read_json(path.with_name("config.json"))
            row = {k: r[k] for k in fields if k in r}
            row["job"] = c["job"]
            for key, prefix in (("final_train","train"), ("final_validation","val"), ("test","test")):
                if key in r:
                    for metric in ("accuracy", "loss"):
                        row[prefix+"_"+metric] = r[key][metric]
            writer.writerow(row)
            if row["job"] in ("digits-mlp","digits-linear","moons"):
                assert row["train_loss"] < r["initial_train"]["loss"] and row["val_accuracy"] > c["baseline_val"]
                history = load_history(path.parent)
                curves(root/(row["job"]+".svg"), c["job"]+" · learning curves",
                       [("Training", history), ("Validation", history)],
                       [("Cross-entropy", ["train_loss","val_loss"], False),
                        ("Accuracy", ["train_accuracy","val_accuracy"], True)])
    curves(root/"optimizer-study.svg", "Optimizer study · two moons",
           [(k, load_history(root/("study-"+k))) for k in study],
           [("Validation cross-entropy", ["val_loss"]*4, False), ("Validation accuracy", ["val_accuracy"]*4, True)])
    boundary(root/"decision-boundary.svg", root/"moons/boundary.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    summarize(parser.parse_args().results)
