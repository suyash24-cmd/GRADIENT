"""CPU comparison backend used exclusively by the paired research experiment."""

import numpy as np
import torch


class TorchRun:
    def __init__(self, initial_model, widths, config, dtype):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        td = torch.float64 if dtype == np.float64 else torch.float32
        layers = []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            layers.append(torch.nn.Linear(a, b, dtype=td, device="cpu"))
            if i < len(widths) - 2:
                layers.append(torch.nn.ReLU())
        self.model = torch.nn.Sequential(*layers)
        self.model.load_state_dict({k: torch.from_numpy(v) for k, v in initial_model.state_dict().items()})
        self.optimizer = torch.optim.Adam(self.model.parameters(), foreach=False, fused=False, **config)

    def train_batch(self, a, b, capture):
        self.optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(self.model(torch.from_numpy(a)), torch.from_numpy(b))
        loss.backward()
        grad = np.concatenate([p.grad.numpy().ravel() for p in self.model.parameters()]) if capture else None
        self.optimizer.step()
        return loss.item(), grad

    def weights(self):
        return np.concatenate([p.detach().numpy().ravel() for p in self.model.parameters()])

    @torch.no_grad()
    def predict(self, a, b=None):
        logits = self.model(torch.from_numpy(a))
        loss = None if b is None else torch.nn.functional.cross_entropy(logits, torch.from_numpy(b)).item()
        return logits.numpy(), loss
