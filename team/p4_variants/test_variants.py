"""Toy tests for V1 Barlow Twins and V3 log-det (owner: P4). Runs on CPU in a few seconds.

    python -m team.p4_variants.test_variants

The expected numbers are the ones worked out by hand in the plan doc:
    Barlow on our predicted vs real codes  = 1 + 4 mu
    log-det volume (a = 1): our S_y = 1/2 ln 2.25 = 0.405,  S_good = 1/2 ln 8 = 1.040
"""

import math

import torch

from team.p4_variants.variants import barlow_raw, barlow_term, correlation_table, logdet_term, logdet_volume

S_y = torch.tensor([[0.5, -1.0, -0.5], [0.5, 1.0, 0.5], [0.5, -1.0, -0.5], [0.5, 1.0, 0.5]])
S_pred = torch.tensor([[0.45, -0.95, -0.55], [0.55, 1.05, 0.45], [0.45, -0.95, -0.55], [0.55, 1.05, 0.45]])
S_good = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, -1.0]])


def close(a, b, tol=1e-3):
    assert abs(float(a) - float(b)) < tol, f"{float(a):.5f} != {float(b):.5f}"


def test_correlation_table_matches_the_plan():
    K = correlation_table(S_pred.double(), S_y.double(), eps=1e-12)
    expected = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=K.dtype)
    assert torch.allclose(K, expected, atol=1e-3), K


def test_barlow_equals_one_plus_four_mu():
    for mu in (0.005, 0.5):
        close(barlow_raw(S_pred, S_y, mu=mu, eps=1e-12), 1 + 4 * mu)


def test_barlow_is_zero_on_a_healthy_batch():
    close(barlow_raw(S_good, S_good, mu=0.005, eps=1e-12), 0.0)
    close(barlow_term(S_good, S_good, eps=1e-12), 0.0)


def test_logdet_volume_matches_the_plan():
    close(logdet_volume(S_y, a=1.0), 0.5 * math.log(2.25))   # 0.405
    close(logdet_volume(S_good, a=1.0), 0.5 * math.log(8.0))  # 1.040
    line = torch.tensor([[-math.sqrt(3), 0, 0], [math.sqrt(3), 0, 0]] * 2)  # spread 3 on one line
    close(logdet_volume(line, a=1.0), 0.5 * math.log(4.0))    # 0.693


def test_logdet_term_prefers_more_directions():
    assert logdet_term(S_good, S_good) < logdet_term(S_y, S_y)


def test_gradients_are_finite_on_a_collapsed_batch():
    collapsed = torch.full((16, 3), 0.5, requires_grad=True)
    for term in (barlow_term, logdet_term):
        value = term(collapsed, collapsed)
        value.backward()
        assert torch.isfinite(value) and torch.isfinite(collapsed.grad).all(), term.__name__
        collapsed.grad = None


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("All P4 variant tests passed.")
