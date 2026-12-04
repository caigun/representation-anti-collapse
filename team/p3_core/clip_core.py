"""Clip-level anti-collapse terms for the JEPA (owner: P3).

The baseline VICReg term looks at patch codes. The terms here look at one
pooled code per clip, stacked with a queue of pooled codes from earlier
micro-batches, so the statistics see many clips instead of 8.

Shapes used throughout:
    prediction, target   (B, C, 1, H, W) as passed by train_fall26.batch_loss
    pooled codes c, c~   (B, C)          mean over the 1 x H x W patches
    P, T                 (N, C)          current pooled codes on top of the queue;
                                         the first B rows carry gradients, the rest are frozen

Terms owned here:
    var     control: VICReg's spread and copying penalties applied to pooled codes (family #1)
    whiten  V2: W-MSE style whitening, then MSE between whitened predicted and real codes (family #4)
Terms owned by P4 (team.p4_variants.variants), imported only when asked for:
    barlow  V1: Barlow Twins correlation table between predicted and real codes (family #3)
    logdet  V3: log-det volume of the code cloud (family #5)

This file depends only on torch, so the tests run on a laptop.
"""

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Pooling and the queue
# ----------------------------------------------------------------------------

def pool(codes):
    """(B, C, ...) patch codes -> (B, C) clip codes, the mean over all patches."""
    return codes.flatten(2).mean(dim=2)


class ClipQueue:
    """Frozen pooled codes from earlier micro-batches, newest first.

    Inside one optimizer update (32 micro-batches of 8 in the baseline config)
    the encoder does not change, so the newest 248 rows match the current
    encoder exactly; older rows come from slightly older weights, as in MoCo.
    The queue is empty again after a restart from a checkpoint and refills
    within one update.
    """

    def __init__(self, size):
        self.size = int(size)
        self.pred = None
        self.true = None

    def __len__(self):
        return 0 if self.true is None else len(self.true)

    def rows(self):
        return self.pred, self.true

    def push(self, pred, true):
        if self.size <= 0:
            return
        pred, true = pred.detach(), true.detach()
        if self.true is None:
            self.pred, self.true = pred, true
        else:
            self.pred = torch.cat([pred, self.pred])
            self.true = torch.cat([true, self.true])
        self.pred, self.true = self.pred[: self.size], self.true[: self.size]


def stack(current, queued):
    return current if queued is None else torch.cat([current, queued.to(current.dtype)])


# ----------------------------------------------------------------------------
# Control: family #1 at clip level
# ----------------------------------------------------------------------------

def off_diagonal(m):
    n = m.shape[0]
    return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_parts(S, eps=1e-4):
    """Spread part and copying part of VICReg for one (N, C) table.

    spread  = mean_j max(0, 1 - sqrt(var_j + eps))
    copying = sum_{j != k} cov_jk^2 / C
    Variances and covariances divide by N, as in the worked example of the plan.
    """
    S = S.double()
    centered = S - S.mean(dim=0)
    var = centered.square().mean(dim=0)
    spread = F.relu(1.0 - torch.sqrt(var + eps)).mean()
    cov = centered.T @ centered / S.shape[0]
    copying = off_diagonal(cov).square().sum() / S.shape[1]
    return spread, copying


def var_term(P, T, cov_weight=0.05, eps=1e-4):
    """Control term: spread + cov_weight * copying, averaged over predicted and real codes.

    cov_weight 0.05 keeps the baseline's ratio of cov_coeff / std_coeff = 2 / 40.
    """
    total = 0.0
    for S in (P, T):
        spread, copying = vicreg_parts(S, eps)
        total = total + spread + cov_weight * copying
    return (total / 2).to(P.dtype)


# ----------------------------------------------------------------------------
# V2: hard whitening (W-MSE, Ermolov et al. 2020)
# ----------------------------------------------------------------------------

def whiten(S, eps=1e-3):
    """Whiten an (N, C) table so its covariance is the identity.

    Uses a Cholesky factor, as W-MSE does, because its gradient stays finite when
    two eigenvalues are equal (an eigendecomposition's gradient does not).
    Computed in float64 for stability. Needs N > C for a full-rank covariance;
    eps keeps the factorisation defined when the cloud is flat in some direction.
    """
    S = S.double()
    centered = S - S.mean(dim=0)
    cov = centered.T @ centered / max(1, S.shape[0] - 1)
    cov = cov + eps * torch.eye(S.shape[1], dtype=S.dtype, device=S.device)
    L = torch.linalg.cholesky(cov)
    # Solve L z^T = x^T, so z = x L^{-T} and cov(z) = I.
    return torch.linalg.solve_triangular(L, centered.T, upper=False).T


def whiten_term(P, T, eps=1e-3):
    """V2: mean squared distance between whitened predicted and real codes, per dimension."""
    zP, zT = whiten(P, eps), whiten(T, eps)
    return (zP - zT).square().sum(dim=1).mean().div(P.shape[1]).to(P.dtype)


# ----------------------------------------------------------------------------
# Registry and the objective used by training
# ----------------------------------------------------------------------------

def get_term(name):
    """Return the term function for a --clip name. P4's terms are imported on demand."""
    if name == "var":
        return var_term
    if name == "whiten":
        return whiten_term
    if name in ("barlow", "logdet"):
        from team.p4_variants import variants  # owned by P4
        return variants.barlow_term if name == "barlow" else variants.logdet_term
    raise ValueError(f"Unknown clip term {name!r}; choose var, whiten, barlow or logdet")


DEFAULT_MIN_ROWS = {"var": 32, "whiten": 256, "barlow": 32, "logdet": 32}


class ClipObjective:
    """Base loss (patch VICReg, or prediction only) + beta * clip-level term.

    Called by train_fall26.batch_loss as objective(prediction, target) and must
    return a dict of scalar tensors that includes "loss".
    """

    def __init__(self, base, term, beta, queue_size, min_rows=None, **term_kwargs):
        self.base = base
        self.term_name = term
        self.term = get_term(term)
        self.beta = float(beta)
        self.queue = ClipQueue(queue_size)
        if min_rows is None:
            min_rows = DEFAULT_MIN_ROWS[term] if queue_size > 0 else 2
        self.min_rows = int(min_rows)
        self.term_kwargs = {k: v for k, v in term_kwargs.items() if v is not None}

    def __call__(self, prediction, target):
        out = dict(self.base(prediction, target))
        c_pred, c_true = pool(prediction), pool(target)
        q_pred, q_true = self.queue.rows()
        P, T = stack(c_pred, q_pred), stack(c_true, q_true)
        if len(T) >= self.min_rows:
            value = self.term(P, T, **self.term_kwargs)
        else:  # not enough rows yet: no clip term for this micro-batch
            value = prediction.new_zeros(())
        out["loss"] = out["loss"] + self.beta * value
        out["clip_loss"] = value.detach()
        out["clip_rows"] = torch.tensor(float(len(T)))
        self.queue.push(c_pred, c_true)
        return out
