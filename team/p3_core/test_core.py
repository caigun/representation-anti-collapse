"""Toy tests for the clip-level core (owner: P3). Runs on CPU in a few seconds.

    python -m team.p3_core.test_core

Uses the same 4 x 3 tables as the plan doc:
    S_y     the real codes of 4 pairs; number 1 squashed, number 3 = half of number 2
    S_good  a healthy batch whose covariance is the identity
"""

import torch

from team.p3_core.clip_core import (
    ClipObjective, ClipQueue, pool, vicreg_parts, var_term, whiten, whiten_term,
)

S_y = torch.tensor([[0.5, -1.0, -0.5], [0.5, 1.0, 0.5], [0.5, -1.0, -0.5], [0.5, 1.0, 0.5]])
S_good = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, -1.0]])


def close(a, b, tol=1e-3):
    assert abs(float(a) - float(b)) < tol, f"{float(a):.5f} != {float(b):.5f}"


def test_vicreg_parts_match_the_worked_example():
    spread, copying = vicreg_parts(S_y, eps=0.0)
    close(spread, 0.5)            # (1 + 0 + 0.5) / 3
    close(copying, 0.5 / 3)       # (0.5^2 + 0.5^2) / 3
    spread, copying = vicreg_parts(S_good, eps=0.0)
    close(spread, 0.0)
    close(copying, 0.0)


def test_pool_and_queue():
    codes = torch.arange(2 * 3 * 1 * 2 * 2, dtype=torch.float32).view(2, 3, 1, 2, 2)
    assert pool(codes).shape == (2, 3)
    close(pool(codes)[0, 0], 1.5)  # mean of 0, 1, 2, 3
    q = ClipQueue(5)
    for _ in range(4):
        q.push(torch.ones(2, 3), torch.ones(2, 3))
    assert len(q) == 5             # never longer than its size
    empty = ClipQueue(0)
    empty.push(torch.ones(2, 3), torch.ones(2, 3))
    assert len(empty) == 0         # queue 0 = the no-queue ablation


def test_whitening_gives_identity_covariance():
    torch.manual_seed(0)
    S = torch.randn(400, 8) @ torch.randn(8, 8)  # correlated columns
    z = whiten(S, eps=1e-9)
    cov = z.T @ z / (len(z) - 1)
    assert torch.allclose(cov, torch.eye(8, dtype=cov.dtype), atol=1e-4)
    # Identical predicted and real codes cost nothing.
    close(whiten_term(S, S), 0.0)


def test_whitening_survives_a_flat_direction():
    flat = torch.cat([torch.randn(300, 2), torch.zeros(300, 1)], dim=1)
    assert torch.isfinite(whiten(flat)).all()


def fake_base(prediction, target):
    return {"loss": (prediction - target).square().mean(), "repr_loss": (prediction - target).square().mean()}


def run_objective(term, rows=40, queue=64):
    torch.manual_seed(1)
    objective = ClipObjective(fake_base, term, beta=10.0, queue_size=queue)
    encoder = torch.nn.Conv2d(4, 16, 1)  # stands in for the encoder: gradients must reach it
    out = None
    for _ in range(rows // 8):
        x = torch.randn(8, 4, 3, 3)
        prediction = encoder(x).unsqueeze(2)
        target = encoder(x + 0.1 * torch.randn_like(x)).unsqueeze(2)
        out = objective(prediction, target)
        out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert encoder.weight.grad is not None and torch.isfinite(encoder.weight.grad).all()
    return out


def test_objective_runs_for_p3_terms():
    for term in ("var", "whiten"):
        out = run_objective(term, rows=320, queue=512)
        assert out["clip_rows"] >= 256, term


def test_objective_runs_for_p4_terms_if_present():
    try:
        import team.p4_variants.variants  # noqa: F401
    except ImportError:
        print("skip: team/p4_variants not committed yet")
        return
    for term in ("barlow", "logdet"):
        run_objective(term)


def test_no_queue_still_runs():
    out = run_objective("var", rows=16, queue=0)
    assert out["clip_rows"] == 8


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All P3 core tests passed.")
