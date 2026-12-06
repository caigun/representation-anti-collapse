"""Exercise the 128-channel objective through queue warmup and optimizer steps.

Run with: python -m team.p3_core.test_bf16
This CPU check complements the real-data CUDA smoke jobs.
"""

import torch

from team.p3_core.clip_core import ClipObjective
from team.p3_core.test_core import fake_base


def check(term):
    torch.manual_seed(42)
    model = torch.nn.Conv2d(4, 128, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    objective = ClipObjective(fake_base, term, 10, 512)
    active = 0
    for index in range(70):
        x = torch.randn(8, 4, 14, 14)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = objective(
                model(x).unsqueeze(2),
                model(x + 0.1 * torch.randn_like(x)).unsqueeze(2),
            )
        (out["loss"] / 32).backward()
        assert torch.isfinite(out["loss"])
        assert torch.isfinite(model.weight.grad).all()
        assert not objective.queue.pred.requires_grad
        assert not objective.queue.true.requires_grad
        assert len(objective.queue) <= 512
        active += float(out["clip_loss"]) != 0
        if (index + 1) % 32 == 0:
            optimizer.step()
            optimizer.zero_grad()
    assert active == (67 if term == "var" else 39)
    assert len(objective.queue) == 512
    print(f"ok {term}: BF16 gradients, {active} active batches, detached queue capped at 512")


if __name__ == "__main__":
    for term in ("var", "whiten"):
        check(term)
