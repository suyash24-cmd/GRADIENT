"""Save at the end of epoch one, then resume with a fresh classifier and optimizer."""

from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from gradient import Tensor, checkpoint, nn, optim


def classifier(seed):
    model = nn.Linear(2, 2, rng=np.random.default_rng(seed))
    return model, optim.Adam(model.parameters(), lr=.01)


def epoch(model, optimizer, order):
    x = np.array([[1, 2], [-2, -1], [-1, -1], [2, 1]], np.float32)
    y = np.array([1, 0, 0, 1])
    for ids in np.array_split(order.permutation(len(x)), 2):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(Tensor(x[ids])), y[ids])
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()


if __name__ == "__main__":
    model, optimizer = classifier(31)
    order = np.random.default_rng(19)
    epoch(model, optimizer, order)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "epoch1.npz"
        checkpoint.save(path, model, optimizer=optimizer, run_state={
            "next_epoch": 2, "data_fingerprint": "four-points-v1", "split_id": "all",
            "config_id": "linear-adam-001", "rng_states": {"order": order.bit_generator.state}})
        resumed, new_optimizer = classifier(0)
        state = checkpoint.load(path, resumed, optimizer=new_optimizer)
    new_order = np.random.default_rng(0)
    new_order.bit_generator.state = state["rng_states"]["order"]
    epoch(resumed, new_optimizer, new_order)
    epoch(model, optimizer, order)
    for name, value in resumed.state_dict().items():
        np.testing.assert_array_equal(value, model.state_dict()[name], strict=True)
    print(f"Epoch {state['next_epoch']} reproduced exactly.")
