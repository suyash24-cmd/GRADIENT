"""A single bounded training worker. Only immutable JSON-ready snapshots leave it."""
from dataclasses import asdict, dataclass
import math
from threading import Condition, Thread
from time import perf_counter

import numpy as np
from gradient import Tensor, data, nn, no_grad, optim


@dataclass(frozen=True)
class Config:
    dataset: str = "moons"
    layers: int = 2
    width: int = 16
    lr: float = .01
    batch: int = 32
    epochs: int = 50
    optimizer: str = "Adam"
    seed: int = 3500
    noise: float = .15

    @classmethod
    def parse(cls, raw):
        if type(raw) is not dict or set(raw) != set(asdict(cls())):
            raise ValueError("Supply exactly the training configuration fields.")
        c = cls(**raw)
        if c.dataset not in ("moons", "xor", "linear") or c.optimizer not in ("SGD", "Momentum", "Adam", "AdamW"):
            raise ValueError("Unknown dataset or optimizer.")
        for key, low, high in (("layers", 0, 3), ("width", 2, 64), ("batch", 8, 128),
                               ("epochs", 1, 200), ("seed", 0, 2**32-1)):
            value = raw[key]
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}].")
        for key, low, high in (("lr", .00001, .5), ("noise", 0, .5)):
            value = raw[key]
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"{key} must be in [{low}, {high}].")
        return c


def network(widths, rng):
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        hidden = i < len(widths) - 2
        layers.append(nn.Linear(a, b, rng=rng, init="he" if hidden else "xavier"))
        if hidden:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def dataset(config, rng, split):
    count = 480
    if config.dataset == "moons":
        t = np.linspace(0, np.pi, count//2)
        x = np.vstack((np.column_stack((np.cos(t), np.sin(t))),
                       np.column_stack((1-np.cos(t), .5-np.sin(t)))))
        y = np.repeat([0, 1], count//2)
    else:
        x = rng.uniform(-1.5, 1.5, (count, 2))
        y = (x[:, 0]*x[:, 1] > 0 if config.dataset == "xor" else x[:, 1] > .65*x[:, 0]).astype(int)
    x = (x + rng.normal(0, config.noise, x.shape)).astype(np.float32)
    ids = split.permutation(count)
    return x[ids], y[ids].astype(np.int64)


class Experiment:
    def __init__(self, c):
        self.c = c
        gen, split, init, self.order = [np.random.default_rng(s) for s in np.random.SeedSequence(c.seed).spawn(4)]
        self.x, self.y = dataset(c, gen, split)
        self.model = network([2]+[c.width]*c.layers+[2], init)
        optimizer_class, extra = {"Momentum": (optim.SGD, {"momentum": .9}), "SGD": (optim.SGD, {}),
                                  "Adam": (optim.Adam, {}), "AdamW": (optim.AdamW, {})}[c.optimizer]
        self.opt = optimizer_class(self.model.parameters(), lr=c.lr, **extra)
        low, high = self.x.min(0)-.18, self.x.max(0)+.18
        self.bounds = [float(low[0]), float(high[0]), float(low[1]), float(high[1])]
        self.resolution = 64
        self.grid = np.stack(np.meshgrid(*[np.linspace(l, h, self.resolution) for l,h in zip(low,high)]),
                             axis=-1).reshape(-1,2).astype(np.float32)

    def evaluate(self, epoch):
        with no_grad():
            logits = self.model(Tensor(self.x)).numpy()
            def scores(s):
                loss = nn.functional.cross_entropy(Tensor(logits[s]), self.y[s]).item()
                return loss, float((logits[s].argmax(1) == self.y[s]).mean())
            loss, acc = scores(slice(0, 384))
            val, val_acc = scores(slice(384, None))
        return dict(epoch=epoch, loss=loss, accuracy=acc, val_loss=val, val_accuracy=val_acc)

    def boundary(self):
        with no_grad():
            z = self.model(Tensor(self.grid)).numpy().astype(np.float64)
        z -= z.max(1, keepdims=True)
        ex = np.exp(z)
        p = ex[:, 1]/ex.sum(1)
        return np.rint(p*255).astype(np.uint8).tolist()

    def train_batch(self, x, y):
        self.opt.zero_grad()
        loss = nn.functional.cross_entropy(self.model(Tensor(x)), y)
        loss.backward()
        self.opt.step()

    def initial(self):
        return dict(config=asdict(self.c), epoch=0, batch=0, batches=math.ceil(384/self.c.batch),
                    parameters=sum(math.prod(p.shape) for p in self.model.parameters()), seconds=0.,
                    history=[self.evaluate(0)], boundary=self.boundary(), bounds=self.bounds,
                    resolution=self.resolution, boundary_epoch=0, points=self.x.tolist(), labels=self.y.tolist(),
                    train_count=384, validation_count=96)


class Conflict(Exception):
    """The requested action is incompatible with the current job state."""


class Lab:
    def __init__(self, reference):
        self.cv = Condition()
        self.reference = reference
        self.state = dict(reference, status="recorded")
        self.thread = None

    def snapshot(self):
        with self.cv:
            return dict(self.state)

    def configure(self, config, start):
        with self.cv:
            if self.thread and self.thread.is_alive():
                raise Conflict("Stop the current run before changing its configuration.")
            exp = Experiment(config)
            self.state = dict(exp.initial(), status="running" if start else "ready")
            if start:
                self.thread = Thread(target=self._run, args=(exp,), name="gradient-training")
                self.thread.start()
            return dict(self.state)

    def control(self, action):
        with self.cv:
            status = self.state["status"]
            if action == "pause" and status == "running":
                self.state["status"] = "pausing"
            elif action == "resume" and status == "paused":
                self.state["status"] = "running"
            elif action == "stop" and status in ("running", "paused", "pausing"):
                self.state["status"] = "stopping"
            elif action in ("reset", "reference"):
                self._stop_locked()
                if action == "reference":
                    self.state = dict(self.reference, status="recorded")
                else:
                    experiment = Experiment(Config.parse(self.state["config"]))
                    self.state = dict(experiment.initial(), status="ready")
            else:
                raise Conflict(f"Cannot {action} a {status} run.")
            self.cv.notify_all()
            return dict(self.state)

    def _stop_locked(self):
        if self.thread and self.thread.is_alive():
            self.state["status"] = "stopping"
            self.cv.notify_all()
            self.cv.wait_for(lambda: self.state["status"] in ("stopped", "complete", "error"))

    def close(self):
        with self.cv:
            self._stop_locked()
        if self.thread:
            self.thread.join()

    def _run(self, exp):
        active = 0.
        last_grid = float("-inf")
        status = "complete"
        try:
            for epoch in range(1, exp.c.epochs+1):
                stream = data.batches(exp.x[:384], exp.y[:384], batch_size=exp.c.batch, shuffle=True, rng=exp.order)
                for batch, (x,y) in enumerate(stream, 1):
                    with self.cv:
                        if self.state["status"] == "pausing":
                            self.state["status"] = "paused"
                            self.cv.notify_all()
                        self.cv.wait_for(lambda: self.state["status"] != "paused")
                        if self.state["status"] == "stopping":
                            status = "stopped"
                            return
                    tick = perf_counter()
                    exp.train_batch(x,y)
                    active += perf_counter()-tick
                    with self.cv:
                        self.state.update(epoch=epoch, batch=batch, seconds=active)
                metrics = exp.evaluate(epoch)
                # Record every epoch, but compute the display grid at most four times/s.
                now = perf_counter()
                refresh = epoch == 1 or epoch == exp.c.epochs or now-last_grid >= .25
                grid = exp.boundary() if refresh else None
                if refresh:
                    last_grid = now
                with self.cv:
                    self.state["history"] = [*self.state["history"], metrics]
                    if grid is not None:
                        self.state.update(boundary=grid, boundary_epoch=epoch)
        except Exception as exc:
            status = "error"
            with self.cv:
                self.state["message"] = f"Training failed ({type(exc).__name__})."
        finally:
            with self.cv:
                self.state["status"] = status
                self.cv.notify_all()
