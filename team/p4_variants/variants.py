"""V1 Barlow Twins and V3 log-det clip-level terms (owner: P4).

Both take the stacked pooled codes from team.p3_core.clip_core.ClipObjective:
    P  (N, C)  predicted clip codes (first B rows carry gradients, the rest are the queue)
    T  (N, C)  real clip codes, same rows
and return one scalar tensor that training minimises (after multiplying by beta).

Papers:
    Barlow Twins: Zbontar et al. 2021, https://arxiv.org/abs/2103.03230
    Coding rate (MCR^2): Yu et al. 2020, https://arxiv.org/abs/2006.08558
    Log-det regulariser in self-supervised learning (CorInfoMax): Ozsoy et al. 2022,
        https://arxiv.org/abs/2209.07999
"""

import torch


# ----------------------------------------------------------------------------
# V1: Barlow Twins (family #3)
# ----------------------------------------------------------------------------

def standardize_columns(S, eps=1e-5):
    """z-score each column over the N rows (population variance, as in the worked example).

    A constant column becomes all zeros, so its correlation with anything is 0.
    """
    centered = S - S.mean(dim=0)
    return centered / torch.sqrt(centered.square().mean(dim=0) + eps)


def correlation_table(P, T, eps=1e-5):
    """K[j, k] = correlation of predicted number j with real number k, over the N rows."""
    return standardize_columns(P, eps).T @ standardize_columns(T, eps) / P.shape[0]


def barlow_raw(P, T, mu=0.005, eps=1e-5):
    """The paper's loss: sum_j (1 - K_jj)^2 + mu * sum_{j != k} K_jk^2."""
    K = correlation_table(P.double(), T.double(), eps)
    on_diagonal = (1.0 - torch.diagonal(K)).square().sum()
    off_diagonal = K.square().sum() - torch.diagonal(K).square().sum()
    return on_diagonal + mu * off_diagonal


def barlow_term(P, T, mu=0.005, eps=1e-5):
    """V1 as used in training: barlow_raw divided by C, so beta has the same scale for every C.

    mu = 0.005 is the off-diagonal weight used in the Barlow Twins paper.
    """
    return (barlow_raw(P, T, mu, eps) / P.shape[1]).to(P.dtype)


# ----------------------------------------------------------------------------
# V3: log-det volume (family #5)
# ----------------------------------------------------------------------------

def covariance(S):
    """Population covariance (divide by N) of an (N, C) table."""
    centered = S - S.mean(dim=0)
    return centered.T @ centered / S.shape[0]


def logdet_volume(S, a=1.0):
    """Volume of the code cloud: 1/2 log det(I + a Cov(S)) = 1/2 sum_k log(1 + a lambda_k).

    Computed from a Cholesky factor (log det = 2 sum log diag L), which is stable
    because I + a Cov is always positive definite.
    """
    S = S.double()
    M = torch.eye(S.shape[1], dtype=S.dtype, device=S.device) + a * covariance(S)
    L = torch.linalg.cholesky(M)
    return torch.log(torch.diagonal(L)).sum()  # = 1/2 log det M


def logdet_term(P, T, a=1.0):
    """V3 as used in training: minus the volume, averaged over predicted and real codes, divided by C.

    Minimising it makes both clouds fill more directions; the log gives diminishing
    returns, so it does not force every direction to the same size.
    """
    volume = (logdet_volume(P, a) + logdet_volume(T, a)) / 2
    return (-volume / P.shape[1]).to(P.dtype)
